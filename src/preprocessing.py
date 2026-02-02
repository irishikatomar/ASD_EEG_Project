"""
Signal Preprocessing Module
Bandpass filtering and artifact removal for EEG signals.
"""

import numpy as np
from scipy import signal
from typing import Tuple, Optional
import warnings


def bandpass_filter(
    data: np.ndarray,
    lowcut: float = 1.0,
    highcut: float = 45.0,
    fs: float = 250.0,
    order: int = 4
) -> np.ndarray:
    """
    Apply bandpass filter to EEG data.
    
    Args:
        data: EEG data of shape (time, channels) or (batch, time, channels)
        lowcut: Low frequency cutoff (Hz)
        highcut: High frequency cutoff (Hz)
        fs: Sampling frequency (Hz)
        order: Filter order
        
    Returns:
        Filtered data with same shape
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # Ensure frequencies are valid
    low = max(0.001, min(low, 0.99))
    high = max(low + 0.01, min(high, 0.99))
    
    try:
        b, a = signal.butter(order, [low, high], btype='band')
        
        if data.ndim == 2:
            # (time, channels)
            filtered = signal.filtfilt(b, a, data, axis=0)
        elif data.ndim == 3:
            # (batch, time, channels)
            filtered = np.zeros_like(data)
            for i in range(data.shape[0]):
                filtered[i] = signal.filtfilt(b, a, data[i], axis=0)
        else:
            raise ValueError(f"Expected 2D or 3D array, got {data.ndim}D")
            
        return filtered.astype(np.float32)
        
    except Exception as e:
        warnings.warn(f"Filtering failed: {e}. Returning original data.")
        return data


def notch_filter(
    data: np.ndarray,
    freq: float = 50.0,
    fs: float = 250.0,
    quality: float = 30.0
) -> np.ndarray:
    """
    Apply notch filter to remove power line noise.
    
    Args:
        data: EEG data
        freq: Frequency to remove (50 or 60 Hz)
        fs: Sampling frequency
        quality: Quality factor
        
    Returns:
        Filtered data
    """
    try:
        b, a = signal.iirnotch(freq, quality, fs)
        
        if data.ndim == 2:
            filtered = signal.filtfilt(b, a, data, axis=0)
        elif data.ndim == 3:
            filtered = np.zeros_like(data)
            for i in range(data.shape[0]):
                filtered[i] = signal.filtfilt(b, a, data[i], axis=0)
        else:
            filtered = data
            
        return filtered.astype(np.float32)
        
    except Exception as e:
        warnings.warn(f"Notch filter failed: {e}. Returning original data.")
        return data


def remove_bad_channels(
    data: np.ndarray,
    threshold: float = 5.0
) -> Tuple[np.ndarray, list]:
    """
    Identify and interpolate bad channels based on standard deviation.
    
    Args:
        data: EEG data of shape (time, channels)
        threshold: Z-score threshold for bad channel detection
        
    Returns:
        Cleaned data and list of bad channel indices
    """
    # Compute channel statistics
    channel_std = np.std(data, axis=0)
    median_std = np.median(channel_std)
    mad = np.median(np.abs(channel_std - median_std))
    
    # Identify bad channels
    z_scores = (channel_std - median_std) / (mad + 1e-8)
    bad_channels = np.where(np.abs(z_scores) > threshold)[0].tolist()
    
    # Interpolate bad channels with neighbors
    cleaned = data.copy()
    for ch in bad_channels:
        # Use average of neighboring channels
        neighbors = []
        if ch > 0:
            neighbors.append(ch - 1)
        if ch < data.shape[1] - 1:
            neighbors.append(ch + 1)
        
        if neighbors:
            cleaned[:, ch] = np.mean(data[:, neighbors], axis=1)
    
    return cleaned.astype(np.float32), bad_channels


def normalize_signal(
    data: np.ndarray,
    method: str = 'zscore'
) -> np.ndarray:
    """
    Normalize EEG signal.
    
    Args:
        data: EEG data
        method: 'zscore', 'minmax', or 'robust'
        
    Returns:
        Normalized data
    """
    if method == 'zscore':
        mean = np.mean(data, axis=0, keepdims=True)
        std = np.std(data, axis=0, keepdims=True) + 1e-8
        normalized = (data - mean) / std
        
    elif method == 'minmax':
        min_val = np.min(data, axis=0, keepdims=True)
        max_val = np.max(data, axis=0, keepdims=True)
        normalized = (data - min_val) / (max_val - min_val + 1e-8)
        
    elif method == 'robust':
        median = np.median(data, axis=0, keepdims=True)
        q75 = np.percentile(data, 75, axis=0, keepdims=True)
        q25 = np.percentile(data, 25, axis=0, keepdims=True)
        iqr = q75 - q25 + 1e-8
        normalized = (data - median) / iqr
        
    else:
        normalized = data
        
    return normalized.astype(np.float32)


def preprocess_eeg(
    data: np.ndarray,
    fs: float = 250.0,
    lowcut: float = 1.0,
    highcut: float = 45.0,
    notch_freq: Optional[float] = 50.0,
    normalize: bool = True
) -> np.ndarray:
    """
    Complete preprocessing pipeline for EEG data.
    
    Args:
        data: Raw EEG data of shape (time, channels)
        fs: Sampling frequency (Hz)
        lowcut: Low frequency cutoff
        highcut: High frequency cutoff
        notch_freq: Power line frequency (None to skip)
        normalize: Whether to z-score normalize
        
    Returns:
        Preprocessed data
    """
    # Step 1: Bandpass filter
    processed = bandpass_filter(data, lowcut, highcut, fs)
    
    # Step 2: Notch filter (remove power line noise)
    if notch_freq is not None:
        processed = notch_filter(processed, notch_freq, fs)
    
    # Step 3: Remove/interpolate bad channels
    processed, _ = remove_bad_channels(processed)
    
    # Step 4: Normalize
    if normalize:
        processed = normalize_signal(processed, method='zscore')
    
    return processed

