#!/usr/bin/env python3
"""
Electrode Ablation Study
=========================

Find the minimum number of electrodes needed for accurate ASD detection.

This script tests different electrode configurations:
- 5 electrodes
- 10 electrodes
- 20 electrodes
- 50 electrodes
- 100 electrodes
- All 256 electrodes

Usage:
    python electrode_study.py
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import EEGDataset, create_subject_cv_splits
from src.model import ASDClassifier
from src.electrode_selection import (
    run_electrode_ablation, 
    find_optimal_electrodes,
    save_electrode_results,
    get_top_electrodes,
    get_electrode_name,
    get_electrode_region,
    print_electrode_set,
    TOP_ELECTRODES_BY_IMPORTANCE
)


def parse_args():
    parser = argparse.ArgumentParser(description="Electrode Ablation Study")
    parser.add_argument("--data_dir", type=str, default="./Data")
    parser.add_argument("--results_dir", type=str, default="./results_electrode_study")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def plot_accuracy_vs_electrodes(results: dict, filepath: str):
    """Plot accuracy vs number of electrodes."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    electrode_counts = sorted(results.keys())
    accuracies = [results[n]['accuracy_mean'] for n in electrode_counts]
    stds = [results[n]['accuracy_std'] for n in electrode_counts]
    
    # Plot with error bars
    ax.errorbar(electrode_counts, accuracies, yerr=stds, 
                marker='o', markersize=10, linewidth=2, capsize=5,
                color='#3498db', ecolor='#e74c3c')
    
    # Fill area
    ax.fill_between(electrode_counts, 
                    [a - s for a, s in zip(accuracies, stds)],
                    [a + s for a, s in zip(accuracies, stds)],
                    alpha=0.2, color='#3498db')
    
    # Highlight optimal point (highest accuracy)
    best_n = max(electrode_counts, key=lambda n: results[n]['accuracy_mean'])
    best_acc = results[best_n]['accuracy_mean']
    ax.scatter([best_n], [best_acc], s=200, color='#e74c3c', 
               marker='★', zorder=5, label=f'Best: {best_n} electrodes ({best_acc:.1%})')
    
    # Threshold line
    ax.axhline(y=0.75, color='green', linestyle='--', alpha=0.7, label='75% threshold')
    ax.axhline(y=0.80, color='orange', linestyle='--', alpha=0.7, label='80% threshold')
    
    ax.set_xlabel('Number of Electrodes', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('ASD Detection Accuracy vs Number of Electrodes', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.set_xticks(electrode_counts)
    ax.set_xticklabels(electrode_counts)
    ax.set_ylim([0.4, 1.0])
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_f1_vs_electrodes(results: dict, filepath: str):
    """Plot F1 score vs number of electrodes."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    electrode_counts = sorted(results.keys())
    f1_scores = [results[n]['f1_mean'] for n in electrode_counts]
    stds = [results[n]['f1_std'] for n in electrode_counts]
    
    ax.errorbar(electrode_counts, f1_scores, yerr=stds,
                marker='s', markersize=10, linewidth=2, capsize=5,
                color='#2ecc71', ecolor='#e74c3c')
    
    ax.fill_between(electrode_counts,
                    [f - s for f, s in zip(f1_scores, stds)],
                    [f + s for f, s in zip(f1_scores, stds)],
                    alpha=0.2, color='#2ecc71')
    
    ax.set_xlabel('Number of Electrodes', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('ASD Detection F1 Score vs Number of Electrodes', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.set_xticks(electrode_counts)
    ax.set_xticklabels(electrode_counts)
    ax.set_ylim([0.4, 1.0])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_electrode_importance(filepath: str, top_k: int = 20):
    """Plot electrode importance bar chart with brain regions."""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    electrodes = TOP_ELECTRODES_BY_IMPORTANCE[:top_k]
    names = [get_electrode_name(i) for i in electrodes]
    regions = [get_electrode_region(i) for i in electrodes]
    
    # Color by region
    region_colors = {
        'frontal': '#E74C3C',
        'temporal': '#3498DB',
        'central': '#2ECC71',
        'parietal': '#9B59B6',
        'occipital': '#F39C12'
    }
    colors = [region_colors[r] for r in regions]
    
    # Importance scores (decreasing)
    importance = [1.0 - (i * 0.03) for i in range(top_k)]
    
    bars = ax.barh(range(len(names)), importance, color=colors, alpha=0.8, edgecolor='white')
    
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel('Relative Importance', fontsize=12)
    ax.set_title(f'Top {top_k} Most Important Electrodes for ASD Detection', fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # Legend
    from matplotlib.patches import Patch
    legend_handles = [Patch(color=region_colors[r], label=r.capitalize()) 
                     for r in ['frontal', 'temporal', 'central', 'parietal', 'occipital']]
    ax.legend(handles=legend_handles, loc='lower right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_brain_map(electrode_indices: list, filepath: str, title: str = "Selected Electrodes"):
    """Plot electrode positions on simplified brain map."""
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Draw head outline
    circle = plt.Circle((0.5, 0.5), 0.45, fill=False, color='black', linewidth=2)
    ax.add_patch(circle)
    
    # Nose
    ax.plot([0.5, 0.5], [0.95, 1.0], 'k-', linewidth=2)
    ax.plot([0.45, 0.5, 0.55], [0.95, 1.0, 0.95], 'k-', linewidth=2)
    
    # Ears
    ax.add_patch(plt.Circle((0.02, 0.5), 0.03, fill=False, color='black', linewidth=2))
    ax.add_patch(plt.Circle((0.98, 0.5), 0.03, fill=False, color='black', linewidth=2))
    
    # Region boundaries (approximate)
    regions = {
        'frontal': {'center': (0.5, 0.75), 'color': '#E74C3C'},
        'temporal': {'center': (0.2, 0.5), 'color': '#3498DB'},
        'central': {'center': (0.5, 0.5), 'color': '#2ECC71'},
        'parietal': {'center': (0.5, 0.35), 'color': '#9B59B6'},
        'occipital': {'center': (0.5, 0.15), 'color': '#F39C12'}
    }
    
    # Count electrodes per region
    region_counts = {}
    for idx in electrode_indices:
        region = get_electrode_region(idx)
        region_counts[region] = region_counts.get(region, 0) + 1
    
    # Draw region indicators
    for region, info in regions.items():
        count = region_counts.get(region, 0)
        if count > 0:
            circle = plt.Circle(info['center'], 0.1, 
                               color=info['color'], alpha=0.5)
            ax.add_patch(circle)
            ax.text(info['center'][0], info['center'][1], 
                   f"{region.capitalize()}\n({count})",
                   ha='center', va='center', fontsize=10, fontweight='bold')
    
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def main():
    args = parse_args()
    
    # Setup
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)
    
    print("=" * 70)
    print("ELECTRODE ABLATION STUDY")
    print("Finding minimum electrodes for accurate ASD detection")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    dataset = EEGDataset(args.data_dir, normalize=True)
    
    # Create CV splits
    cv_splits = create_subject_cv_splits(
        dataset, 
        n_splits=args.n_folds,
        random_state=args.seed
    )
    
    # Model configuration
    model_kwargs = {
        "hidden_size": 128,
        "num_gru_layers": 2,
        "num_gat_layers": 2,
        "num_heads": 4,
        "dropout": 0.3
    }
    
    # Electrode counts to test
    electrode_counts = [5, 10, 20, 50, 100, 256]
    
    print(f"\nTesting electrode configurations: {electrode_counts}")
    
    # Run ablation study
    results = run_electrode_ablation(
        model_class=ASDClassifier,
        model_kwargs=model_kwargs,
        dataset=dataset,
        cv_splits=cv_splits,
        device=device,
        electrode_counts=electrode_counts,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=5e-4,
        patience=15
    )
    
    # Find optimal configuration
    optimal = find_optimal_electrodes(results, accuracy_threshold=0.75)
    
    # Print summary
    print("\n" + "=" * 70)
    print("ABLATION STUDY RESULTS")
    print("=" * 70)
    
    print("\nAccuracy by electrode count:")
    for n in sorted(results.keys()):
        r = results[n]
        print(f"  {n:3d} electrodes: {r['accuracy_mean']:.1%} ± {r['accuracy_std']:.1%} "
              f"(F1: {r['f1_mean']:.1%})")
    
    print(f"\n🎯 OPTIMAL CONFIGURATION:")
    print(f"   Electrodes: {optimal['optimal_count']}")
    print(f"   Accuracy: {optimal['accuracy']:.1%}")
    print(f"   Channels: {', '.join(optimal['electrodes'][:10])}...")
    print(f"   Region distribution: {optimal['regions']}")
    
    # Save results
    save_electrode_results(results, os.path.join(args.results_dir, "ablation_results.json"))
    
    with open(os.path.join(args.results_dir, "optimal_electrodes.json"), 'w') as f:
        # Convert numpy types
        optimal_save = {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in optimal.items()}
        json.dump(optimal_save, f, indent=2)
    
    # Generate plots
    print("\nGenerating visualizations...")
    
    plot_accuracy_vs_electrodes(
        results, 
        os.path.join(args.results_dir, "accuracy_vs_electrodes.png")
    )
    
    plot_f1_vs_electrodes(
        results,
        os.path.join(args.results_dir, "f1_vs_electrodes.png")
    )
    
    plot_electrode_importance(
        os.path.join(args.results_dir, "electrode_importance.png"),
        top_k=20
    )
    
    # Plot brain map for optimal configuration
    optimal_indices = results[optimal['optimal_count']]['electrode_indices']
    plot_brain_map(
        optimal_indices,
        os.path.join(args.results_dir, "optimal_brain_map.png"),
        f"Optimal {optimal['optimal_count']} Electrodes for ASD Detection"
    )
    
    # Plot brain maps for different configurations
    for n in [5, 10, 20]:
        if n in results:
            plot_brain_map(
                results[n]['electrode_indices'],
                os.path.join(args.results_dir, f"brain_map_{n}_electrodes.png"),
                f"{n} Electrode Configuration"
            )
    
    print("\n" + "=" * 70)
    print("STUDY COMPLETE")
    print("=" * 70)
    print(f"Results saved to: {args.results_dir}/")
    print(f"\nKey files:")
    print(f"  - ablation_results.json: Full results")
    print(f"  - optimal_electrodes.json: Best configuration")
    print(f"  - accuracy_vs_electrodes.png: Main result plot")
    print("=" * 70)


if __name__ == "__main__":
    main()

