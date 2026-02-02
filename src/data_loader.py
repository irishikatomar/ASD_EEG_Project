"""
Data Loading Module
Handles loading and preprocessing of raw EEG CSV files for ASD classification.
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import LeaveOneOut, StratifiedKFold


class EEGDataset(Dataset):
    """
    PyTorch Dataset for raw EEG signals.
    
    Loads CSV files where:
    - AU* files are ASD subjects (label=1)
    - HC* files are healthy controls (label=0)
    - Columns: time, E1 to E256
    """
    
    def __init__(
        self, 
        data_dir: str,
        normalize: bool = True,
        max_length: Optional[int] = None
    ):
        """
        Initialize EEG dataset.
        
        Args:
            data_dir: Directory containing CSV files
            normalize: Whether to z-score normalize each subject's data
            max_length: Maximum sequence length (pad/truncate if set)
        """
        self.data_dir = data_dir
        self.normalize = normalize
        self.max_length = max_length
        
        # Load all subjects
        self.subjects: List[Dict] = []
        self.labels: List[int] = []
        self.subject_ids: List[str] = []
        
        self._load_all_subjects()
        
        # Determine max length if not specified
        if self.max_length is None:
            self.max_length = max(s['data'].shape[0] for s in self.subjects)
        
        # Pad all subjects to max length
        self._pad_subjects()
        
    def _load_all_subjects(self):
        """Load all CSV files from data directory."""
        csv_files = glob.glob(os.path.join(self.data_dir, "*.csv"))
        
        if len(csv_files) == 0:
            raise ValueError(f"No CSV files found in {self.data_dir}")
        
        print(f"Found {len(csv_files)} CSV files")
        
        for csv_path in sorted(csv_files):
            filename = os.path.basename(csv_path)
            subject_id = filename.replace(".csv", "")
            
            # Determine label based on filename prefix
            if filename.startswith("AU"):
                label = 1  # ASD
            elif filename.startswith("HC"):
                label = 0  # Healthy Control
            else:
                print(f"Warning: Skipping file with unknown prefix: {filename}")
                continue
            
            # Load CSV data
            try:
                df = pd.read_csv(csv_path)
                
                # Extract EEG channels (E1 to E256)
                channel_cols = [f"E{i}" for i in range(1, 257)]
                
                # Check if all channels exist
                missing_cols = [c for c in channel_cols if c not in df.columns]
                if missing_cols:
                    print(f"Warning: {filename} missing channels: {missing_cols[:5]}...")
                    # Use available channels
                    channel_cols = [c for c in channel_cols if c in df.columns]
                
                eeg_data = df[channel_cols].values.astype(np.float32)
                
                # Handle NaN values
                if np.isnan(eeg_data).any():
                    print(f"Warning: NaN values in {filename}, replacing with 0")
                    eeg_data = np.nan_to_num(eeg_data, nan=0.0)
                
                # Normalize if requested
                if self.normalize:
                    mean = eeg_data.mean(axis=0, keepdims=True)
                    std = eeg_data.std(axis=0, keepdims=True) + 1e-8
                    eeg_data = (eeg_data - mean) / std
                
                self.subjects.append({
                    'data': eeg_data,
                    'original_length': eeg_data.shape[0]
                })
                self.labels.append(label)
                self.subject_ids.append(subject_id)
                
                print(f"Loaded {subject_id}: shape={eeg_data.shape}, label={'ASD' if label==1 else 'HC'}")
                
            except Exception as e:
                print(f"Error loading {filename}: {e}")
                continue
        
        print(f"\nTotal subjects loaded: {len(self.subjects)}")
        print(f"ASD subjects: {sum(self.labels)}")
        print(f"HC subjects: {len(self.labels) - sum(self.labels)}")
    
    def _pad_subjects(self):
        """Pad all subjects to max_length with zeros."""
        for subject in self.subjects:
            data = subject['data']
            current_len = data.shape[0]
            
            if current_len < self.max_length:
                # Pad with zeros
                padding = np.zeros((self.max_length - current_len, data.shape[1]), dtype=np.float32)
                subject['data'] = np.concatenate([data, padding], axis=0)
            elif current_len > self.max_length:
                # Truncate
                subject['data'] = data[:self.max_length]
            
            # Create attention mask (1 for real data, 0 for padding)
            subject['mask'] = np.zeros(self.max_length, dtype=np.float32)
            subject['mask'][:min(current_len, self.max_length)] = 1.0
    
    def __len__(self) -> int:
        return len(self.subjects)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        """
        Get a single subject's data.
        
        Returns:
            data: EEG tensor of shape (time, 256)
            mask: Attention mask of shape (time,)
            label: Classification label (0 or 1)
            subject_id: Subject identifier string
        """
        subject = self.subjects[idx]
        data = torch.from_numpy(subject['data'])
        mask = torch.from_numpy(subject['mask'])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return data, mask, label, self.subject_ids[idx]
    
    def get_all_data(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get all data as stacked tensors.
        
        Returns:
            data: Shape (num_subjects, time, 256)
            masks: Shape (num_subjects, time)
            labels: Shape (num_subjects,)
        """
        all_data = torch.stack([torch.from_numpy(s['data']) for s in self.subjects])
        all_masks = torch.stack([torch.from_numpy(s['mask']) for s in self.subjects])
        all_labels = torch.tensor(self.labels, dtype=torch.long)
        
        return all_data, all_masks, all_labels
    
    def get_subject_info(self) -> pd.DataFrame:
        """Get summary information about loaded subjects."""
        info = []
        for i, (subject, label, sid) in enumerate(zip(self.subjects, self.labels, self.subject_ids)):
            info.append({
                'index': i,
                'subject_id': sid,
                'label': 'ASD' if label == 1 else 'HC',
                'original_length': subject['original_length'],
                'padded_length': subject['data'].shape[0]
            })
        return pd.DataFrame(info)


def create_subject_cv_splits(
    dataset: EEGDataset, 
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[List[int], List[int]]]:
    """
    Create subject-wise cross-validation splits.
    Ensures no data leakage between train and test sets.
    
    Args:
        dataset: EEGDataset instance
        n_splits: Number of CV folds
        random_state: Random seed for reproducibility
        
    Returns:
        List of (train_indices, test_indices) tuples
    """
    labels = np.array(dataset.labels)
    indices = np.arange(len(dataset))
    
    if n_splits >= len(dataset):
        # Use Leave-One-Out if not enough subjects
        print("Using Leave-One-Out cross-validation")
        loo = LeaveOneOut()
        splits = [(train_idx.tolist(), test_idx.tolist()) 
                  for train_idx, test_idx in loo.split(indices)]
    else:
        # Use Stratified K-Fold to maintain class balance
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = [(train_idx.tolist(), test_idx.tolist()) 
                  for train_idx, test_idx in skf.split(indices, labels)]
    
    # Print split information
    for i, (train_idx, test_idx) in enumerate(splits):
        train_labels = labels[train_idx]
        test_labels = labels[test_idx]
        print(f"Fold {i+1}: Train={len(train_idx)} (ASD:{sum(train_labels)}, HC:{len(train_labels)-sum(train_labels)}), "
              f"Test={len(test_idx)} (ASD:{sum(test_labels)}, HC:{len(test_labels)-sum(test_labels)})")
    
    return splits


def create_dataloaders(
    dataset: EEGDataset,
    train_indices: List[int],
    test_indices: List[int],
    batch_size: int = 4,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test DataLoaders for a CV fold.
    
    Args:
        dataset: Full EEGDataset
        train_indices: Indices for training set
        test_indices: Indices for test set
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        
    Returns:
        train_loader, test_loader
    """
    train_subset = torch.utils.data.Subset(dataset, train_indices)
    test_subset = torch.utils.data.Subset(dataset, test_indices)
    
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    return train_loader, test_loader


def collate_fn(batch):
    """Custom collate function for variable-length sequences."""
    data, masks, labels, subject_ids = zip(*batch)
    
    data = torch.stack(data, dim=0)
    masks = torch.stack(masks, dim=0)
    labels = torch.stack(labels, dim=0)
    
    return data, masks, labels, list(subject_ids)

