"""
Improved Data Loading Module
With preprocessing, frequency features, and augmentation.
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import StratifiedKFold

from .preprocessing import preprocess_eeg
from .frequency_features import add_frequency_channels
from .augmentation import EEGAugmentor


class ImprovedEEGDataset(Dataset):
    """
    Enhanced EEG Dataset with preprocessing and augmentation.
    """
    
    def __init__(
        self,
        data_dir: str,
        preprocess: bool = True,
        add_frequency: bool = True,
        augment: bool = False,
        n_augmentations: int = 5,
        top_k_channels: Optional[int] = None,
        top_channel_indices: Optional[List[int]] = None,
        fs: float = 250.0,
        max_length: Optional[int] = None
    ):
        """
        Initialize improved EEG dataset.
        
        Args:
            data_dir: Directory containing CSV files
            preprocess: Apply bandpass filtering
            add_frequency: Add frequency band features
            augment: Apply data augmentation
            n_augmentations: Number of augmented samples per subject
            top_k_channels: Use only top k channels by importance
            top_channel_indices: Specific channel indices to use
            fs: Sampling frequency (Hz)
            max_length: Maximum sequence length
        """
        self.data_dir = data_dir
        self.preprocess = preprocess
        self.add_frequency = add_frequency
        self.augment = augment
        self.n_augmentations = n_augmentations
        self.top_k_channels = top_k_channels
        self.top_channel_indices = top_channel_indices
        self.fs = fs
        self.max_length = max_length
        
        self.augmentor = EEGAugmentor() if augment else None
        
        # Load all subjects
        self.subjects: List[Dict] = []
        self.labels: List[int] = []
        self.subject_ids: List[str] = []
        
        self._load_all_subjects()
        
        # Apply augmentation if enabled
        if self.augment:
            self._apply_augmentation()
        
        # Determine max length
        if self.max_length is None:
            self.max_length = max(s['data'].shape[0] for s in self.subjects)
        
        # Pad all subjects
        self._pad_subjects()
        
        # Store number of features (channels + optional freq features)
        self.n_features = self.subjects[0]['data'].shape[1] if self.subjects else 256
        
    def _load_all_subjects(self):
        """Load and preprocess all CSV files."""
        csv_files = glob.glob(os.path.join(self.data_dir, "*.csv"))
        
        if len(csv_files) == 0:
            raise ValueError(f"No CSV files found in {self.data_dir}")
        
        print(f"Loading {len(csv_files)} subjects with enhanced preprocessing...")
        
        for csv_path in sorted(csv_files):
            filename = os.path.basename(csv_path)
            subject_id = filename.replace(".csv", "")
            
            # Determine label
            if filename.startswith("AU"):
                label = 1  # ASD
            elif filename.startswith("HC"):
                label = 0  # Healthy Control
            else:
                continue
            
            try:
                df = pd.read_csv(csv_path)
                
                # Extract EEG channels
                channel_cols = [f"E{i}" for i in range(1, 257)]
                available_cols = [c for c in channel_cols if c in df.columns]
                eeg_data = df[available_cols].values.astype(np.float32)
                
                # Handle NaN values
                eeg_data = np.nan_to_num(eeg_data, nan=0.0)
                
                # Select top channels ONLY if explicitly specified
                # By default, use ALL 256 channels (no data reduction)
                if self.top_channel_indices is not None:
                    indices = [i for i in self.top_channel_indices if i < eeg_data.shape[1]]
                    eeg_data = eeg_data[:, indices]
                    print(f"    Using {len(indices)} selected channels")
                elif self.top_k_channels is not None and self.top_k_channels < eeg_data.shape[1]:
                    eeg_data = eeg_data[:, :self.top_k_channels]
                    print(f"    Using top {self.top_k_channels} channels")
                # else: use ALL 256 channels (default - no reduction)
                
                # Apply preprocessing
                if self.preprocess:
                    eeg_data = preprocess_eeg(
                        eeg_data,
                        fs=self.fs,
                        lowcut=1.0,
                        highcut=45.0,
                        notch_freq=50.0,
                        normalize=True
                    )
                
                # Add frequency features
                if self.add_frequency:
                    eeg_data = add_frequency_channels(eeg_data, fs=self.fs)
                
                self.subjects.append({
                    'data': eeg_data,
                    'original_length': eeg_data.shape[0],
                    'is_augmented': False
                })
                self.labels.append(label)
                self.subject_ids.append(subject_id)
                
                print(f"  Loaded {subject_id}: shape={eeg_data.shape}")
                
            except Exception as e:
                print(f"  Error loading {filename}: {e}")
                continue
        
        print(f"\nLoaded {len(self.subjects)} subjects")
        print(f"  ASD: {sum(self.labels)}, HC: {len(self.labels) - sum(self.labels)}")
        print(f"  Features per timepoint: {self.subjects[0]['data'].shape[1] if self.subjects else 0}")
    
    def _apply_augmentation(self):
        """Apply data augmentation to increase training samples."""
        print(f"\nApplying augmentation ({self.n_augmentations}x per subject)...")
        
        original_subjects = self.subjects.copy()
        original_labels = self.labels.copy()
        original_ids = self.subject_ids.copy()
        
        for i, (subject, label, sid) in enumerate(zip(original_subjects, original_labels, original_ids)):
            data = subject['data']
            
            # Generate augmented samples
            aug_samples = self.augmentor.augment(
                data, 
                n_augmentations=self.n_augmentations
            )
            
            for j, aug_data in enumerate(aug_samples):
                self.subjects.append({
                    'data': aug_data,
                    'original_length': aug_data.shape[0],
                    'is_augmented': True
                })
                self.labels.append(label)
                self.subject_ids.append(f"{sid}_aug{j}")
        
        print(f"  Total samples after augmentation: {len(self.subjects)}")
    
    def _pad_subjects(self):
        """Pad all subjects to max_length."""
        for subject in self.subjects:
            data = subject['data']
            current_len = data.shape[0]
            n_features = data.shape[1]
            
            if current_len < self.max_length:
                padding = np.zeros((self.max_length - current_len, n_features), dtype=np.float32)
                subject['data'] = np.concatenate([data, padding], axis=0)
            elif current_len > self.max_length:
                subject['data'] = data[:self.max_length]
            
            # Create attention mask
            subject['mask'] = np.zeros(self.max_length, dtype=np.float32)
            subject['mask'][:min(current_len, self.max_length)] = 1.0
    
    def __len__(self) -> int:
        return len(self.subjects)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        subject = self.subjects[idx]
        data = torch.from_numpy(subject['data'])
        mask = torch.from_numpy(subject['mask'])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return data, mask, label, self.subject_ids[idx]
    
    def get_original_indices(self) -> List[int]:
        """Get indices of non-augmented subjects."""
        return [i for i, s in enumerate(self.subjects) if not s['is_augmented']]


def create_improved_cv_splits(
    dataset: ImprovedEEGDataset,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[List[int], List[int]]]:
    """
    Create cross-validation splits using only original (non-augmented) subjects.
    Augmented samples are added to training sets only.
    """
    # Get original subject indices
    original_indices = dataset.get_original_indices()
    original_labels = [dataset.labels[i] for i in original_indices]
    
    # Create mapping from original index to all related indices (including augmented)
    subject_to_indices = {}
    for orig_idx in original_indices:
        orig_id = dataset.subject_ids[orig_idx].split('_aug')[0]
        subject_to_indices[orig_idx] = [
            i for i, sid in enumerate(dataset.subject_ids)
            if sid.startswith(orig_id)
        ]
    
    # Create stratified splits on original subjects
    if n_splits >= len(original_indices):
        # Leave-one-out
        splits = []
        for i, test_idx in enumerate(original_indices):
            train_idx = [idx for idx in original_indices if idx != test_idx]
            splits.append((train_idx, [test_idx]))
    else:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(skf.split(original_indices, original_labels))
        splits = [
            ([original_indices[i] for i in train], [original_indices[i] for i in test])
            for train, test in splits
        ]
    
    # Expand training indices to include augmented samples
    expanded_splits = []
    for train_orig, test_orig in splits:
        # Training: include all augmented versions
        train_expanded = []
        for orig_idx in train_orig:
            train_expanded.extend(subject_to_indices[orig_idx])
        
        # Testing: original only
        test_expanded = test_orig
        
        expanded_splits.append((train_expanded, test_expanded))
    
    # Print split info
    for i, (train_idx, test_idx) in enumerate(expanded_splits):
        train_labels = [dataset.labels[i] for i in train_idx]
        test_labels = [dataset.labels[i] for i in test_idx]
        print(f"Fold {i+1}: Train={len(train_idx)} (ASD:{sum(train_labels)}), "
              f"Test={len(test_idx)} (ASD:{sum(test_labels)})")
    
    return expanded_splits


# Top channel indices based on typical importance (from your previous run)
DEFAULT_TOP_CHANNELS = [
    181, 89, 81, 159, 153, 178, 154, 13, 165, 202,
    111, 37, 172, 103, 143, 33, 101, 129, 132, 162
]  # 0-indexed versions of E182, E90, etc.

