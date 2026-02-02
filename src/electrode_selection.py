"""
Electrode Selection Module
Find minimum number of electrodes for accurate ASD detection.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from typing import List, Dict, Tuple, Optional
import json
import os

from .region_mapping import BRAIN_REGIONS, get_channel_names


# Top electrodes based on importance analysis
# These are 0-indexed (E1 = index 0, E182 = index 181)
TOP_ELECTRODES_BY_IMPORTANCE = [
    181,  # E182 - Parietal (most important)
    89,   # E90 - Temporal
    81,   # E82 - Temporal
    159,  # E160 - Parietal
    153,  # E154 - Parietal
    178,  # E179 - Parietal
    154,  # E155 - Parietal
    13,   # E14 - Frontal
    165,  # E166 - Parietal
    202,  # E203 - Parietal
    111,  # E112 - Central
    37,   # E38 - Frontal
    172,  # E173 - Parietal
    103,  # E104 - Central
    143,  # E144 - Central
    33,   # E34 - Frontal
    101,  # E102 - Temporal
    129,  # E130 - Central
    132,  # E133 - Central
    162,  # E163 - Parietal
]


def get_electrode_name(index: int) -> str:
    """Convert 0-indexed electrode index to name (E1, E2, ...)."""
    return f"E{index + 1}"


def get_electrode_region(index: int) -> str:
    """Get brain region for electrode index."""
    for region_name, (start, end) in BRAIN_REGIONS.items():
        if start <= index < end:
            return region_name
    return "unknown"


def get_top_electrodes(k: int) -> List[int]:
    """Get top k electrode indices."""
    return TOP_ELECTRODES_BY_IMPORTANCE[:k]


def get_electrode_info(indices: List[int]) -> List[Dict]:
    """Get detailed info for electrode indices."""
    info = []
    for idx in indices:
        info.append({
            'index': idx,
            'name': get_electrode_name(idx),
            'region': get_electrode_region(idx)
        })
    return info


def print_electrode_set(indices: List[int], title: str = "Electrode Set"):
    """Pretty print electrode set information."""
    print(f"\n{title}")
    print("=" * 50)
    
    # Group by region
    regions = {}
    for idx in indices:
        region = get_electrode_region(idx)
        if region not in regions:
            regions[region] = []
        regions[region].append(get_electrode_name(idx))
    
    for region, electrodes in regions.items():
        print(f"  {region.capitalize()}: {', '.join(electrodes)}")
    
    print(f"\nTotal: {len(indices)} electrodes")
    print("=" * 50)


class MinimalElectrodeDataset:
    """
    Dataset wrapper that uses only selected electrodes.
    """
    
    def __init__(
        self,
        full_dataset,
        electrode_indices: List[int]
    ):
        self.full_dataset = full_dataset
        self.electrode_indices = electrode_indices
        
    def __len__(self):
        return len(self.full_dataset)
    
    def __getitem__(self, idx):
        data, mask, label, subject_id = self.full_dataset[idx]
        
        # Select only specified electrodes
        # data shape: (time, channels)
        selected_data = data[:, self.electrode_indices]
        
        return selected_data, mask, label, subject_id


def run_electrode_ablation(
    model_class,
    model_kwargs: Dict,
    dataset,
    cv_splits: List[Tuple[List[int], List[int]]],
    device: torch.device,
    electrode_counts: List[int] = [5, 10, 20, 50, 100, 256],
    epochs: int = 100,
    batch_size: int = 8,
    learning_rate: float = 5e-4,
    patience: int = 15
) -> Dict:
    """
    Run ablation study with different numbers of electrodes.
    
    Args:
        model_class: Model class to use
        model_kwargs: Model configuration
        dataset: Full EEG dataset
        cv_splits: Cross-validation splits
        device: Torch device
        electrode_counts: List of electrode counts to test
        epochs: Training epochs per fold
        batch_size: Batch size
        learning_rate: Learning rate
        patience: Early stopping patience
        
    Returns:
        Dictionary with results for each electrode count
    """
    from .train import Trainer
    from sklearn.metrics import accuracy_score, f1_score
    import copy
    
    results = {}
    
    for n_electrodes in electrode_counts:
        print(f"\n{'='*60}")
        print(f"TESTING WITH {n_electrodes} ELECTRODES")
        print(f"{'='*60}")
        
        # Get electrode indices
        if n_electrodes >= 256:
            electrode_indices = list(range(256))
        else:
            electrode_indices = get_top_electrodes(n_electrodes)
        
        print_electrode_set(electrode_indices, f"Using {n_electrodes} electrodes")
        
        # Update model kwargs for different input size
        modified_kwargs = model_kwargs.copy()
        # Note: Model needs to handle variable input channels
        
        fold_accuracies = []
        fold_f1_scores = []
        
        for fold_idx, (train_indices, test_indices) in enumerate(cv_splits):
            print(f"\n--- Fold {fold_idx + 1}/{len(cv_splits)} ---")
            
            # Create data loaders with selected electrodes
            train_subset = Subset(dataset, train_indices)
            test_subset = Subset(dataset, test_indices)
            
            # Wrap with electrode selection
            train_data = MinimalElectrodeDataset(train_subset, electrode_indices)
            test_data = MinimalElectrodeDataset(test_subset, electrode_indices)
            
            train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
            test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
            
            # Create model
            model = model_class(**modified_kwargs)
            
            # Calculate class weights
            train_labels = [dataset.labels[i] for i in train_indices]
            class_counts = np.bincount(train_labels)
            class_weights = torch.tensor(
                len(train_labels) / (len(class_counts) * class_counts),
                dtype=torch.float32
            )
            
            # Train
            trainer = Trainer(
                model=model,
                device=device,
                learning_rate=learning_rate,
                class_weights=class_weights
            )
            
            history = trainer.train(
                train_loader,
                test_loader,
                num_epochs=epochs,
                patience=patience,
                verbose=False
            )
            
            # Evaluate
            metrics = trainer.evaluate(test_loader, return_predictions=True)
            
            fold_accuracies.append(metrics['accuracy'])
            fold_f1_scores.append(metrics['f1'])
            
            print(f"  Fold {fold_idx + 1}: Accuracy={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}")
        
        # Store results
        results[n_electrodes] = {
            'electrodes': [get_electrode_name(i) for i in electrode_indices],
            'electrode_indices': electrode_indices,
            'regions': {r: sum(1 for i in electrode_indices if get_electrode_region(i) == r) 
                       for r in ['frontal', 'temporal', 'central', 'parietal', 'occipital']},
            'accuracy_mean': np.mean(fold_accuracies),
            'accuracy_std': np.std(fold_accuracies),
            'f1_mean': np.mean(fold_f1_scores),
            'f1_std': np.std(fold_f1_scores),
            'fold_accuracies': fold_accuracies,
            'fold_f1_scores': fold_f1_scores
        }
        
        print(f"\n{n_electrodes} Electrodes: Accuracy={results[n_electrodes]['accuracy_mean']:.4f} ± {results[n_electrodes]['accuracy_std']:.4f}")
    
    return results


def find_optimal_electrodes(
    ablation_results: Dict,
    accuracy_threshold: float = 0.75,
    min_electrodes: int = 5
) -> Dict:
    """
    Find minimum number of electrodes that achieve threshold accuracy.
    
    Args:
        ablation_results: Results from run_electrode_ablation
        accuracy_threshold: Minimum acceptable accuracy
        min_electrodes: Minimum number of electrodes to consider
        
    Returns:
        Optimal configuration
    """
    sorted_counts = sorted(ablation_results.keys())
    
    for n in sorted_counts:
        if n >= min_electrodes:
            result = ablation_results[n]
            if result['accuracy_mean'] >= accuracy_threshold:
                return {
                    'optimal_count': n,
                    'electrodes': result['electrodes'],
                    'accuracy': result['accuracy_mean'],
                    'accuracy_std': result['accuracy_std'],
                    'regions': result['regions']
                }
    
    # If threshold not met, return best result
    best_n = max(sorted_counts, key=lambda n: ablation_results[n]['accuracy_mean'])
    result = ablation_results[best_n]
    
    return {
        'optimal_count': best_n,
        'electrodes': result['electrodes'],
        'accuracy': result['accuracy_mean'],
        'accuracy_std': result['accuracy_std'],
        'regions': result['regions'],
        'note': f'Threshold {accuracy_threshold} not achieved'
    }


def save_electrode_results(results: Dict, filepath: str):
    """Save ablation results to JSON."""
    # Convert numpy types to Python types
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    results_converted = convert(results)
    
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(results_converted, f, indent=2)
    print(f"Saved results to {filepath}")

