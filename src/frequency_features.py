"""
Frequency Features Module
Extract power spectral features from EEG signals.
"""

import numpy as np
from scipy import signal
from typing import Dict, Tuple, List
import warnings


# Standard EEG frequency bands
FREQUENCY_BANDS = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45)
}


def compute_psd(
    data: np.ndarray,
    fs: float = 250.0,
    nperseg: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Power Spectral Density using Welch's method.
    
    Args:
        data: EEG data of shape (time, channels)
        fs: Sampling frequency
        nperseg: Length of each segment for Welch's method
        
    Returns:
        frequencies: Array of frequencies
        psd: Power spectral density of shape (frequencies, channels)
    """
    nperseg = min(nperseg, data.shape[0] // 2)
    nperseg = max(nperseg, 16)  # Minimum segment size
    
    try:
        freqs, psd = signal.welch(data, fs=fs, nperseg=nperseg, axis=0)
        return freqs, psd
    except Exception as e:
        warnings.warn(f"PSD computation failed: {e}")
        return np.array([0]), np.zeros((1, data.shape[1]))


def compute_band_power(
    data: np.ndarray,
    fs: float = 250.0,
    bands: Dict[str, Tuple[float, float]] = None
) -> Dict[str, np.ndarray]:
    """
    Compute power in each frequency band for each channel.
    
    Args:
        data: EEG data of shape (time, channels)
        fs: Sampling frequency
        bands: Dictionary of band names to (low, high) frequencies
        
    Returns:
        Dictionary mapping band names to power arrays of shape (channels,)
    """
    if bands is None:
        bands = FREQUENCY_BANDS
    
    freqs, psd = compute_psd(data, fs)
    
    band_powers = {}
    for band_name, (low, high) in bands.items():
        # Find frequency indices
        idx = np.logical_and(freqs >= low, freqs <= high)
        
        if idx.any():
            # Compute average power in band
            band_powers[band_name] = np.mean(psd[idx], axis=0)
        else:
            band_powers[band_name] = np.zeros(data.shape[1])
    
    return band_powers


def compute_relative_band_power(
    data: np.ndarray,
    fs: float = 250.0
) -> Dict[str, np.ndarray]:
    """
    Compute relative power in each frequency band.
    
    Returns:
        Dictionary with relative power (percentage of total power)
    """
    band_powers = compute_band_power(data, fs)
    
    # Total power
    total_power = sum(band_powers.values())
    total_power = np.maximum(total_power, 1e-10)  # Avoid division by zero
    
    relative_powers = {}
    for band_name, power in band_powers.items():
        relative_powers[band_name] = power / total_power
    
    return relative_powers


def compute_band_power_ratio(
    data: np.ndarray,
    fs: float = 250.0
) -> Dict[str, np.ndarray]:
    """
    Compute clinically relevant band power ratios.
    
    Returns:
        Dictionary with ratio features
    """
    band_powers = compute_band_power(data, fs)
    
    ratios = {}
    
    # Theta/Beta ratio (relevant for attention disorders)
    beta = band_powers.get('beta', np.ones(data.shape[1]))
    theta = band_powers.get('theta', np.zeros(data.shape[1]))
    ratios['theta_beta'] = theta / (beta + 1e-10)
    
    # Alpha/Theta ratio
    alpha = band_powers.get('alpha', np.ones(data.shape[1]))
    ratios['alpha_theta'] = alpha / (theta + 1e-10)
    
    # Delta/Alpha ratio
    delta = band_powers.get('delta', np.zeros(data.shape[1]))
    ratios['delta_alpha'] = delta / (alpha + 1e-10)
    
    # (Theta + Alpha) / Beta
    ratios['slow_fast'] = (theta + alpha) / (beta + 1e-10)
    
    return ratios


def extract_frequency_features(
    data: np.ndarray,
    fs: float = 250.0
) -> np.ndarray:
    """
    Extract comprehensive frequency features for each channel.
    
    Args:
        data: EEG data of shape (time, channels)
        fs: Sampling frequency
        
    Returns:
        Feature array of shape (channels, num_features)
        Features: [delta, theta, alpha, beta, gamma, 
                   rel_delta, rel_theta, rel_alpha, rel_beta, rel_gamma,
                   theta_beta, alpha_theta, delta_alpha, slow_fast]
    """
    n_channels = data.shape[1]
    
    # Absolute band powers
    band_powers = compute_band_power(data, fs)
    
    # Relative band powers
    rel_powers = compute_relative_band_power(data, fs)
    
    # Band ratios
    ratios = compute_band_power_ratio(data, fs)
    
    # Stack features
    features = np.column_stack([
        # Absolute powers (log-transformed for stability)
        np.log1p(band_powers['delta']),
        np.log1p(band_powers['theta']),
        np.log1p(band_powers['alpha']),
        np.log1p(band_powers['beta']),
        np.log1p(band_powers['gamma']),
        # Relative powers
        rel_powers['delta'],
        rel_powers['theta'],
        rel_powers['alpha'],
        rel_powers['beta'],
        rel_powers['gamma'],
        # Ratios
        np.log1p(ratios['theta_beta']),
        np.log1p(ratios['alpha_theta']),
        np.log1p(ratios['delta_alpha']),
        np.log1p(ratios['slow_fast'])
    ])
    
    return features.astype(np.float32)


def compute_temporal_frequency_features(
    data: np.ndarray,
    fs: float = 250.0,
    window_size: int = 500,
    step_size: int = 250
) -> np.ndarray:
    """
    Compute frequency features over sliding windows.
    
    Args:
        data: EEG data of shape (time, channels)
        fs: Sampling frequency
        window_size: Window size in samples
        step_size: Step size in samples
        
    Returns:
        Feature array of shape (num_windows, channels, num_features)
    """
    n_samples, n_channels = data.shape
    
    # Adjust window size if needed
    window_size = min(window_size, n_samples)
    step_size = min(step_size, window_size)
    
    # Compute number of windows
    n_windows = max(1, (n_samples - window_size) // step_size + 1)
    
    # Extract features for each window
    all_features = []
    
    for i in range(n_windows):
        start = i * step_size
        end = min(start + window_size, n_samples)
        
        window_data = data[start:end]
        features = extract_frequency_features(window_data, fs)
        all_features.append(features)
    
    return np.array(all_features)


def add_frequency_channels(
    data: np.ndarray,
    fs: float = 250.0
) -> np.ndarray:
    """
    Add frequency-domain features as additional channels to raw data.
    
    Args:
        data: EEG data of shape (time, channels)
        fs: Sampling frequency
        
    Returns:
        Extended data of shape (time, channels + freq_features)
    """
    n_samples, n_channels = data.shape
    
    # Compute features per window
    window_size = min(500, n_samples // 4)
    window_size = max(window_size, 64)
    step_size = window_size // 2
    
    # Get temporal frequency features
    freq_features = compute_temporal_frequency_features(
        data, fs, window_size, step_size
    )  # (n_windows, channels, features)
    
    # Aggregate across channels to get global features
    global_features = np.mean(freq_features, axis=1)  # (n_windows, features)
    
    # Interpolate to match original time dimension
    from scipy.interpolate import interp1d
    
    n_windows = global_features.shape[0]
    n_features = global_features.shape[1]
    
    # Create time indices
    window_times = np.linspace(0, n_samples - 1, n_windows)
    all_times = np.arange(n_samples)
    
    # Interpolate each feature
    interpolated_features = np.zeros((n_samples, n_features), dtype=np.float32)
    
    for f in range(n_features):
        if n_windows > 1:
            interp_func = interp1d(
                window_times, global_features[:, f],
                kind='linear', fill_value='extrapolate'
            )
            interpolated_features[:, f] = interp_func(all_times)
        else:
            interpolated_features[:, f] = global_features[0, f]
    
    # Concatenate with original data
    extended_data = np.concatenate([data, interpolated_features], axis=1)
    
    return extended_data.astype(np.float32)

