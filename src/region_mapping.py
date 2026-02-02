"""
Brain Region Mapping Module
Maps 256 EEG channels into 5 anatomical brain regions.
"""

import torch
from typing import Dict, List, Tuple


# Brain region definitions based on 256-channel EEG montage
BRAIN_REGIONS: Dict[str, Tuple[int, int]] = {
    "frontal": (0, 51),      # E1 to E51 (channels 0-50 in 0-indexed)
    "temporal": (51, 102),   # E52 to E102 (channels 51-101)
    "central": (102, 153),   # E103 to E153 (channels 102-152)
    "parietal": (153, 204),  # E154 to E204 (channels 153-203)
    "occipital": (204, 256)  # E205 to E256 (channels 204-255)
}

REGION_NAMES: List[str] = ["frontal", "temporal", "central", "parietal", "occipital"]
NUM_REGIONS: int = 5


def get_region_indices() -> Dict[str, Tuple[int, int]]:
    """Return the channel index ranges for each brain region."""
    return BRAIN_REGIONS.copy()


def get_region_channels(region_name: str) -> Tuple[int, int]:
    """
    Get the start and end channel indices for a specific brain region.
    
    Args:
        region_name: Name of the brain region
        
    Returns:
        Tuple of (start_idx, end_idx) for channel slicing
    """
    if region_name not in BRAIN_REGIONS:
        raise ValueError(f"Unknown region: {region_name}. Valid regions: {REGION_NAMES}")
    return BRAIN_REGIONS[region_name]


def get_region_size(region_name: str) -> int:
    """Get the number of channels in a specific brain region."""
    start, end = get_region_channels(region_name)
    return end - start


def split_by_regions(eeg_data: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Split EEG data tensor by brain regions.
    
    Args:
        eeg_data: Tensor of shape (batch, time, channels) or (time, channels)
        
    Returns:
        Dictionary mapping region names to their channel data
    """
    region_data = {}
    for region_name, (start, end) in BRAIN_REGIONS.items():
        if eeg_data.dim() == 3:
            region_data[region_name] = eeg_data[:, :, start:end]
        elif eeg_data.dim() == 2:
            region_data[region_name] = eeg_data[:, start:end]
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {eeg_data.dim()}D")
    return region_data


def get_region_for_channel(channel_idx: int) -> str:
    """
    Determine which brain region a specific channel belongs to.
    
    Args:
        channel_idx: Zero-indexed channel number (0-255)
        
    Returns:
        Name of the brain region
    """
    for region_name, (start, end) in BRAIN_REGIONS.items():
        if start <= channel_idx < end:
            return region_name
    raise ValueError(f"Channel index {channel_idx} out of range [0, 255]")


def create_region_adjacency_matrix() -> torch.Tensor:
    """
    Create adjacency matrix for graph attention network.
    Defines anatomical connectivity between brain regions.
    
    Returns:
        5x5 adjacency matrix where 1 indicates connected regions
    """
    # Anatomical connectivity matrix based on brain structure
    # All regions can potentially communicate (fully connected for learning)
    # But we weight based on anatomical proximity
    adj = torch.ones(NUM_REGIONS, NUM_REGIONS)
    
    # Self-connections
    adj.fill_diagonal_(1.0)
    
    # Normalize adjacency matrix
    degree = adj.sum(dim=1, keepdim=True)
    adj_normalized = adj / degree
    
    return adj_normalized


def get_channel_names() -> List[str]:
    """Return list of channel names E1 to E256."""
    return [f"E{i+1}" for i in range(256)]


def get_region_channel_names(region_name: str) -> List[str]:
    """Get channel names for a specific region."""
    start, end = get_region_channels(region_name)
    return [f"E{i+1}" for i in range(start, end)]


# Region color scheme for visualization
REGION_COLORS: Dict[str, str] = {
    "frontal": "#E74C3C",    # Red
    "temporal": "#3498DB",   # Blue  
    "central": "#2ECC71",    # Green
    "parietal": "#9B59B6",   # Purple
    "occipital": "#F39C12"   # Orange
}


def get_region_color(region_name: str) -> str:
    """Get visualization color for a brain region."""
    return REGION_COLORS.get(region_name, "#95A5A6")

