"""
Data Augmentation Module
Create additional training samples through signal transformations.
"""

import numpy as np
from typing import Tuple, List, Optional
import random


class EEGAugmentor:
    """
    Data augmentation for EEG signals.
    Creates multiple variations of each subject's data.
    """
    
    def __init__(
        self,
        noise_std: float = 0.05,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        time_shift_ratio: float = 0.05,
        channel_dropout_prob: float = 0.1,
        time_mask_ratio: float = 0.05,
        mixup_alpha: float = 0.2
    ):
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.time_shift_ratio = time_shift_ratio
        self.channel_dropout_prob = channel_dropout_prob
        self.time_mask_ratio = time_mask_ratio
        self.mixup_alpha = mixup_alpha
    
    def add_gaussian_noise(self, data: np.ndarray) -> np.ndarray:
        """Add Gaussian noise to the signal."""
        noise = np.random.randn(*data.shape) * self.noise_std
        return (data + noise).astype(np.float32)
    
    def random_scaling(self, data: np.ndarray) -> np.ndarray:
        """Apply random amplitude scaling."""
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        return (data * scale).astype(np.float32)
    
    def time_shift(self, data: np.ndarray) -> np.ndarray:
        """Shift signal in time."""
        n_samples = data.shape[0]
        max_shift = int(n_samples * self.time_shift_ratio)
        
        if max_shift == 0:
            return data
        
        shift = np.random.randint(-max_shift, max_shift + 1)
        
        shifted = np.zeros_like(data)
        if shift > 0:
            shifted[shift:] = data[:-shift]
        elif shift < 0:
            shifted[:shift] = data[-shift:]
        else:
            shifted = data.copy()
        
        return shifted.astype(np.float32)
    
    def channel_dropout(self, data: np.ndarray) -> np.ndarray:
        """Randomly zero out some channels."""
        augmented = data.copy()
        n_channels = data.shape[1]
        
        for ch in range(n_channels):
            if np.random.random() < self.channel_dropout_prob:
                augmented[:, ch] = 0
        
        return augmented.astype(np.float32)
    
    def time_masking(self, data: np.ndarray) -> np.ndarray:
        """Randomly mask time segments."""
        augmented = data.copy()
        n_samples = data.shape[0]
        mask_length = max(1, int(n_samples * self.time_mask_ratio))
        
        start = np.random.randint(0, n_samples - mask_length)
        augmented[start:start + mask_length] = 0
        
        return augmented.astype(np.float32)
    
    def time_warping(self, data: np.ndarray) -> np.ndarray:
        """Apply slight time warping."""
        from scipy.interpolate import interp1d
        
        n_samples, n_channels = data.shape
        
        # Create warped time indices
        orig_time = np.arange(n_samples)
        
        # Add small random perturbations
        n_control_points = 5
        control_indices = np.linspace(0, n_samples - 1, n_control_points).astype(int)
        perturbations = np.random.uniform(-0.1, 0.1, n_control_points)
        perturbations[0] = perturbations[-1] = 0  # Keep endpoints fixed
        
        warped_control = control_indices + control_indices * perturbations
        warped_control = np.clip(warped_control, 0, n_samples - 1)
        
        # Interpolate to get full warped time axis
        warp_func = interp1d(control_indices, warped_control, kind='linear')
        warped_time = warp_func(orig_time)
        warped_time = np.clip(warped_time, 0, n_samples - 1)
        
        # Resample data
        warped_data = np.zeros_like(data)
        for ch in range(n_channels):
            interp_func = interp1d(orig_time, data[:, ch], kind='linear')
            warped_data[:, ch] = interp_func(np.clip(warped_time, 0, n_samples - 1))
        
        return warped_data.astype(np.float32)
    
    def augment(
        self,
        data: np.ndarray,
        n_augmentations: int = 5,
        apply_all: bool = False
    ) -> List[np.ndarray]:
        """
        Generate multiple augmented versions of the data.
        
        Args:
            data: Original EEG data of shape (time, channels)
            n_augmentations: Number of augmented samples to create
            apply_all: If True, apply all augmentations. If False, random subset.
            
        Returns:
            List of augmented data arrays
        """
        augmented_samples = []
        
        for _ in range(n_augmentations):
            aug_data = data.copy()
            
            if apply_all:
                # Apply all augmentations
                aug_data = self.add_gaussian_noise(aug_data)
                aug_data = self.random_scaling(aug_data)
                if np.random.random() > 0.5:
                    aug_data = self.time_shift(aug_data)
                if np.random.random() > 0.5:
                    aug_data = self.channel_dropout(aug_data)
            else:
                # Randomly select augmentations
                augmentations = [
                    self.add_gaussian_noise,
                    self.random_scaling,
                    self.time_shift,
                    self.channel_dropout,
                    self.time_masking
                ]
                
                # Apply 2-3 random augmentations
                n_apply = np.random.randint(2, 4)
                selected = random.sample(augmentations, n_apply)
                
                for aug_fn in selected:
                    aug_data = aug_fn(aug_data)
            
            augmented_samples.append(aug_data)
        
        return augmented_samples


def augment_dataset(
    data_list: List[np.ndarray],
    labels: List[int],
    n_augmentations: int = 5
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Augment entire dataset.
    
    Args:
        data_list: List of EEG arrays
        labels: Corresponding labels
        n_augmentations: Number of augmented samples per original sample
        
    Returns:
        Augmented data list and labels
    """
    augmentor = EEGAugmentor()
    
    augmented_data = []
    augmented_labels = []
    
    for data, label in zip(data_list, labels):
        # Keep original
        augmented_data.append(data)
        augmented_labels.append(label)
        
        # Add augmented versions
        aug_samples = augmentor.augment(data, n_augmentations)
        augmented_data.extend(aug_samples)
        augmented_labels.extend([label] * n_augmentations)
    
    return augmented_data, augmented_labels


def mixup(
    data1: np.ndarray,
    data2: np.ndarray,
    label1: int,
    label2: int,
    alpha: float = 0.2
) -> Tuple[np.ndarray, float]:
    """
    Apply mixup augmentation between two samples.
    
    Args:
        data1, data2: Two EEG samples
        label1, label2: Corresponding labels
        alpha: Mixup interpolation strength
        
    Returns:
        Mixed sample and mixed label
    """
    lam = np.random.beta(alpha, alpha)
    
    # Ensure same length
    min_len = min(data1.shape[0], data2.shape[0])
    data1 = data1[:min_len]
    data2 = data2[:min_len]
    
    mixed_data = lam * data1 + (1 - lam) * data2
    mixed_label = lam * label1 + (1 - lam) * label2
    
    return mixed_data.astype(np.float32), mixed_label

