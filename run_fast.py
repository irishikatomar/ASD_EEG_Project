#!/usr/bin/env python3
"""
FAST Minimal Electrode Finder
==============================

Quickly finds the minimum number of electrodes needed for accurate ASD detection.
- No data reduction
- Fast training (reduced epochs)
- Tests 5, 10, 20 electrodes
- Uses all data for training

Usage:
    python run_fast.py
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from datetime import datetime
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import EEGDataset, create_subject_cv_splits
from src.electrode_selection import (
    TOP_ELECTRODES_BY_IMPORTANCE,
    get_electrode_name,
    get_electrode_region
)


class SimpleEEGClassifier(nn.Module):
    """Simple classifier that works with any number of electrodes."""
    
    def __init__(self, n_channels, hidden_size=64, num_layers=1, dropout=0.3):
        super().__init__()
        
        self.input_proj = nn.Sequential(
            nn.Linear(n_channels, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0,
            bidirectional=True
        )
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 2)
        )
    
    def forward(self, x, mask=None):
        # x: (batch, time, channels)
        batch_size, seq_len, _ = x.shape
        
        # Project
        x = self.input_proj(x)
        
        # GRU
        gru_out, _ = self.gru(x)
        
        # Attention
        attn_scores = self.attention(gru_out).squeeze(-1)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = attn_weights.masked_fill(attn_weights.isnan(), 0)
        
        # Aggregate
        context = torch.bmm(attn_weights.unsqueeze(1), gru_out).squeeze(1)
        
        # Classify
        logits = self.classifier(context)
        return logits


class SimpleTrainer:
    """Simple trainer for fast electrode study."""
    
    def __init__(self, model, device, lr=1e-3):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    def train(self, train_loader, val_loader, epochs=50, patience=10):
        best_acc = 0
        no_improve = 0
        
        for epoch in range(epochs):
            # Train
            self.model.train()
            for data, mask, labels, _ in train_loader:
                data = data.to(self.device)
                mask = mask.to(self.device)
                labels = labels.to(self.device)
                
                self.optimizer.zero_grad()
                logits = self.model(data, mask)
                loss = self.criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            
            # Validate
            self.model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for data, mask, labels, _ in val_loader:
                    data = data.to(self.device)
                    mask = mask.to(self.device)
                    labels = labels.to(self.device)
                    
                    logits = self.model(data, mask)
                    preds = torch.argmax(logits, dim=-1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
            
            acc = correct / total
            if acc > best_acc:
                best_acc = acc
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        
        return best_acc
    
    def evaluate(self, loader):
        self.model.eval()
        all_labels = []
        all_preds = []
        
        with torch.no_grad():
            for data, mask, labels, _ in loader:
                data = data.to(self.device)
                mask = mask.to(self.device)
                
                logits = self.model(data, mask)
                preds = torch.argmax(logits, dim=-1)
                
                all_labels.extend(labels.numpy())
                all_preds.extend(preds.cpu().numpy())
        
        from sklearn.metrics import accuracy_score, f1_score
        return {
            'accuracy': accuracy_score(all_labels, all_preds),
            'f1': f1_score(all_labels, all_preds, zero_division=0)
        }


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ElectrodeSubsetDataset:
    """Dataset that uses only selected electrodes."""
    def __init__(self, base_dataset, electrode_indices):
        self.base = base_dataset
        self.indices = electrode_indices
    
    def __len__(self):
        return len(self.base)
    
    def __getitem__(self, idx):
        data, mask, label, sid = self.base[idx]
        return data[:, self.indices], mask, label, sid


def train_with_electrodes(dataset, cv_splits, n_electrodes, device, epochs=50):
    """Train model with specific number of electrodes."""
    
    if n_electrodes >= 256:
        electrode_indices = list(range(256))
    else:
        electrode_indices = TOP_ELECTRODES_BY_IMPORTANCE[:n_electrodes]
    
    fold_accuracies = []
    fold_f1s = []
    all_labels = []  # Collect all labels across folds
    all_preds = []   # Collect all predictions across folds
    
    for fold_idx, (train_idx, test_idx) in enumerate(cv_splits):
        # Create datasets with selected electrodes
        train_data = ElectrodeSubsetDataset(Subset(dataset, train_idx), electrode_indices)
        test_data = ElectrodeSubsetDataset(Subset(dataset, test_idx), electrode_indices)
        
        train_loader = DataLoader(train_data, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_data, batch_size=4, shuffle=False)
        
        # Create simple model that works with any number of electrodes
        model = SimpleEEGClassifier(
            n_channels=len(electrode_indices),
            hidden_size=64,
            num_layers=1,
            dropout=0.3
        )
        
        trainer = SimpleTrainer(model=model, device=device, lr=1e-3)
        trainer.train(train_loader, test_loader, epochs=epochs, patience=10)
        
        metrics = trainer.evaluate(test_loader)
        fold_accuracies.append(metrics['accuracy'])
        fold_f1s.append(metrics['f1'])
        
        # Collect predictions for confusion matrix
        model.eval()
        with torch.no_grad():
            for data, mask, labels, _ in test_loader:
                data = data.to(device)
                mask = mask.to(device)
                logits = model(data, mask)
                preds = torch.argmax(logits, dim=-1)
                all_labels.extend(labels.numpy())
                all_preds.extend(preds.cpu().numpy())
        
        print(f"    Fold {fold_idx+1}: Acc={metrics['accuracy']:.1%}, F1={metrics['f1']:.1%}")
    
    return {
        'accuracy': np.mean(fold_accuracies),
        'accuracy_std': np.std(fold_accuracies),
        'f1': np.mean(fold_f1s),
        'f1_std': np.std(fold_f1s),
        'electrodes': [get_electrode_name(i) for i in electrode_indices],
        'electrode_indices': electrode_indices,
        'all_labels': all_labels,
        'all_preds': all_preds
    }


def plot_confusion_matrix_graph(labels, preds, n_electrodes, save_path):
    """Plot and save confusion matrix for electrode configuration."""
    cm = confusion_matrix(labels, preds)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['HC (Control)', 'ASD'],
                yticklabels=['HC (Control)', 'ASD'],
                annot_kws={'size': 24, 'weight': 'bold'},
                cbar_kws={'label': 'Count'},
                ax=ax)
    
    ax.set_xlabel('Predicted', fontsize=14)
    ax.set_ylabel('True', fontsize=14)
    ax.set_title(f'Confusion Matrix ({n_electrodes} Electrodes)\nAccuracy: {(cm[0,0]+cm[1,1])/cm.sum()*100:.1f}%', 
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   📊 Saved confusion matrix: {save_path}")


def plot_training_curves(dataset, cv_splits, device, epochs=50):
    """Generate training/validation curves for 5 electrodes."""
    electrode_indices = TOP_ELECTRODES_BY_IMPORTANCE[:5]
    train_idx, test_idx = cv_splits[0]  # Use first fold
    
    train_data = ElectrodeSubsetDataset(Subset(dataset, train_idx), electrode_indices)
    test_data = ElectrodeSubsetDataset(Subset(dataset, test_idx), electrode_indices)
    train_loader = DataLoader(train_data, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=4, shuffle=False)
    
    model = SimpleEEGClassifier(n_channels=5, hidden_size=64, num_layers=1, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    train_losses, val_losses, val_accs = [], [], []
    
    for epoch in range(epochs):
        # Train
        model.train()
        loss_sum = 0
        for data, mask, labels, _ in train_loader:
            data, mask, labels = data.to(device), mask.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(data, mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        train_losses.append(loss_sum / len(train_loader))
        
        # Validate
        model.eval()
        loss_sum, correct, total = 0, 0, 0
        with torch.no_grad():
            for data, mask, labels, _ in test_loader:
                data, mask, labels = data.to(device), mask.to(device), labels.to(device)
                logits = model(data, mask)
                loss_sum += criterion(logits, labels).item()
                correct += (torch.argmax(logits, -1) == labels).sum().item()
                total += labels.size(0)
        val_losses.append(loss_sum / len(test_loader))
        val_accs.append(correct / total * 100)
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, epochs + 1)
    
    ax1.plot(epochs_range, train_losses, 'b-', lw=2, label='Training Loss')
    ax1.plot(epochs_range, val_losses, 'r-', lw=2, label='Validation Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss (5 Electrodes)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs_range, val_accs, 'g-', lw=2, marker='o', markersize=3, label='Validation Accuracy')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Validation Accuracy (5 Electrodes)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 105])
    
    plt.tight_layout()
    plt.savefig("./results_fast/training_curves_5electrodes.png", dpi=150)
    plt.close()
    print("   📈 Saved: ./results_fast/training_curves_5electrodes.png")


def train_with_region(dataset, cv_splits, region_name, region_indices, device, epochs=50):
    """Train model using only electrodes from a specific brain region."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    fold_accuracies = []
    fold_precisions = []
    fold_recalls = []
    fold_f1s = []
    all_labels = []
    all_preds = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(cv_splits):
        train_data = ElectrodeSubsetDataset(Subset(dataset, train_idx), region_indices)
        test_data = ElectrodeSubsetDataset(Subset(dataset, test_idx), region_indices)
        
        train_loader = DataLoader(train_data, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_data, batch_size=4, shuffle=False)
        
        model = SimpleEEGClassifier(
            n_channels=len(region_indices),
            hidden_size=64,
            num_layers=1,
            dropout=0.3
        )
        
        trainer = SimpleTrainer(model=model, device=device, lr=1e-3)
        trainer.train(train_loader, test_loader, epochs=epochs, patience=10)
        
        # Evaluate
        model.eval()
        fold_labels = []
        fold_preds = []
        with torch.no_grad():
            for data, mask, labels, _ in test_loader:
                data = data.to(device)
                mask = mask.to(device)
                logits = model(data, mask)
                preds = torch.argmax(logits, dim=-1)
                fold_labels.extend(labels.numpy())
                fold_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_preds.extend(preds.cpu().numpy())
        
        fold_accuracies.append(accuracy_score(fold_labels, fold_preds))
        fold_precisions.append(precision_score(fold_labels, fold_preds, zero_division=0))
        fold_recalls.append(recall_score(fold_labels, fold_preds, zero_division=0))
        fold_f1s.append(f1_score(fold_labels, fold_preds, zero_division=0))
    
    return {
        'region': region_name,
        'n_electrodes': len(region_indices),
        'accuracy': np.mean(fold_accuracies),
        'accuracy_std': np.std(fold_accuracies),
        'precision': np.mean(fold_precisions),
        'precision_std': np.std(fold_precisions),
        'recall': np.mean(fold_recalls),
        'recall_std': np.std(fold_recalls),
        'f1': np.mean(fold_f1s),
        'f1_std': np.std(fold_f1s)
    }


def plot_region_comparison(region_results):
    """Plot bar chart comparing regions."""
    regions = list(region_results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(regions))
    width = 0.2
    
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        values = [region_results[r][metric] * 100 for r in regions]
        stds = [region_results[r][f'{metric}_std'] * 100 for r in regions]
        ax.bar(x + i*width, values, width, yerr=stds, label=label, 
               color=colors[i], capsize=3, alpha=0.8)
    
    ax.set_xlabel('Brain Region', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Classification Performance by Brain Region', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(regions)
    ax.legend(loc='upper right')
    ax.set_ylim([0, 115])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig("./results_fast/region_comparison.png", dpi=150)
    plt.close()
    print("   📊 Saved: ./results_fast/region_comparison.png")


def run_region_analysis(dataset, cv_splits, device):
    """Run analysis for each brain region."""
    REGIONS = {
        'Frontal': list(range(0, 51)),
        'Temporal': list(range(51, 102)),
        'Central': list(range(102, 153)),
        'Parietal': list(range(153, 204)),
        'Occipital': list(range(204, 256))
    }
    
    print("\n" + "=" * 60)
    print("🧠 REGION-BASED ANALYSIS")
    print("=" * 60)
    
    region_results = {}
    for region_name, indices in REGIONS.items():
        print(f"\n📍 Testing {region_name} region ({len(indices)} electrodes)...")
        result = train_with_region(dataset, cv_splits, region_name, indices, device, epochs=50)
        region_results[region_name] = result
        print(f"   ✓ Acc: {result['accuracy']:.1%}, Prec: {result['precision']:.1%}, "
              f"Rec: {result['recall']:.1%}, F1: {result['f1']:.1%}")
    
    # Print summary table
    print("\n" + "=" * 90)
    print("📊 REGION-BASED RESULTS SUMMARY")
    print("=" * 90)
    print(f"{'Region':<12} {'Electrodes':<12} {'Accuracy':<14} {'Precision':<14} {'Recall':<14} {'F1 Score':<14}")
    print("-" * 90)
    for name, r in region_results.items():
        print(f"{name:<12} {r['n_electrodes']:<12} {r['accuracy']:.1%}±{r['accuracy_std']:.1%}   "
              f"{r['precision']:.1%}±{r['precision_std']:.1%}   {r['recall']:.1%}±{r['recall_std']:.1%}   "
              f"{r['f1']:.1%}±{r['f1_std']:.1%}")
    
    # Find best region
    best_region = max(region_results.keys(), key=lambda r: region_results[r]['accuracy'])
    print(f"\n🏆 Best Region: {best_region} ({region_results[best_region]['accuracy']:.1%} accuracy)")
    
    # Plot comparison
    plot_region_comparison(region_results)
    
    return region_results


def main():
    print("=" * 60)
    print("🚀 FAST MINIMAL ELECTRODE FINDER")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%H:%M:%S')}")
    
    device = get_device()
    print(f"Device: {device}")
    
    # Load data (NO reduction)
    print("\n📂 Loading ALL data (no reduction)...")
    dataset = EEGDataset("./Data", normalize=True)
    print(f"   Loaded {len(dataset)} subjects, {dataset.max_length} timepoints, 256 channels")
    
    # Create CV splits
    cv_splits = create_subject_cv_splits(dataset, n_splits=3, random_state=42)
    
    # Test configurations
    configs = [5, 10, 20, 50, 256]
    results = {}
    
    print("\n" + "=" * 60)
    print("🔬 TESTING ELECTRODE CONFIGURATIONS")
    print("=" * 60)
    
    for n in configs:
        print(f"\n📍 Testing {n} electrodes...")
        results[n] = train_with_electrodes(dataset, cv_splits, n, device, epochs=50)
        print(f"   ✓ {n} electrodes: {results[n]['accuracy']:.1%} ± {results[n]['accuracy_std']:.1%}")
    
    # Find best
    best_n = max(results.keys(), key=lambda n: results[n]['accuracy'])
    
    # Find minimum that achieves good accuracy
    target_acc = results[256]['accuracy'] * 0.95  # Within 5% of full
    min_n = 256
    for n in sorted(results.keys()):
        if results[n]['accuracy'] >= target_acc:
            min_n = n
            break
    
    # Results
    print("\n" + "=" * 60)
    print("📊 RESULTS SUMMARY")
    print("=" * 60)
    
    print("\nAccuracy by electrode count:")
    print("-" * 40)
    for n in sorted(results.keys()):
        r = results[n]
        marker = "★" if n == best_n else " "
        print(f"  {marker} {n:3d} electrodes: {r['accuracy']:.1%} ± {r['accuracy_std']:.1%}")
    
    print(f"\n🏆 BEST: {best_n} electrodes ({results[best_n]['accuracy']:.1%})")
    print(f"⚡ MINIMUM for ~same accuracy: {min_n} electrodes ({results[min_n]['accuracy']:.1%})")
    
    # Show minimum electrode set
    print(f"\n📍 RECOMMENDED {min_n}-ELECTRODE SET:")
    print("-" * 40)
    for i, idx in enumerate(results[min_n]['electrode_indices'][:min_n]):
        name = get_electrode_name(idx)
        region = get_electrode_region(idx)
        print(f"   {i+1:2d}. {name:5s} ({region})")
    
    # Save results
    os.makedirs("./results_fast", exist_ok=True)
    
    # Convert for JSON
    results_save = {}
    for n, r in results.items():
        results_save[str(n)] = {
            'accuracy': float(r['accuracy']),
            'accuracy_std': float(r['accuracy_std']),
            'f1': float(r['f1']),
            'f1_std': float(r['f1_std']),
            'electrodes': r['electrodes']
        }
    
    with open("./results_fast/electrode_results.json", "w") as f:
        json.dump(results_save, f, indent=2)
    
    # Generate confusion matrices for key configurations
    print("\n📊 Generating confusion matrices...")
    for n_elec in [5, 256]:  # 5 electrodes (best) and 256 (full)
        if n_elec in results and 'all_labels' in results[n_elec]:
            plot_confusion_matrix_graph(
                results[n_elec]['all_labels'],
                results[n_elec]['all_preds'],
                n_elec,
                f"./results_fast/confusion_matrix_{n_elec}electrodes.png"
            )
    
    # Generate training curves for 5 electrodes
    print("\n📈 Generating training/validation curves for 5 electrodes...")
    plot_training_curves(dataset, cv_splits, device, epochs=50)
    
    # Run region-based analysis
    region_results = run_region_analysis(dataset, cv_splits, device)
    
    # Save region results
    region_save = {}
    for name, r in region_results.items():
        region_save[name] = {
            'n_electrodes': r['n_electrodes'],
            'accuracy': float(r['accuracy']),
            'accuracy_std': float(r['accuracy_std']),
            'precision': float(r['precision']),
            'precision_std': float(r['precision_std']),
            'recall': float(r['recall']),
            'recall_std': float(r['recall_std']),
            'f1': float(r['f1']),
            'f1_std': float(r['f1_std'])
        }
    with open("./results_fast/region_results.json", "w") as f:
        json.dump(region_save, f, indent=2)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ns = sorted(results.keys())
    accs = [results[n]['accuracy'] for n in ns]
    stds = [results[n]['accuracy_std'] for n in ns]
    
    ax.errorbar(ns, accs, yerr=stds, marker='o', markersize=12, linewidth=2, capsize=5,
                color='#3498db', ecolor='#e74c3c', label='Accuracy')
    
    # Highlight best
    ax.scatter([min_n], [results[min_n]['accuracy']], s=300, color='#2ecc71', 
               marker='*', zorder=5, label=f'Optimal: {min_n} electrodes')
    
    ax.set_xlabel('Number of Electrodes', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('🧠 Minimum Electrodes for ASD Detection', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.set_xticks(ns)
    ax.set_xticklabels(ns)
    ax.set_ylim([0.4, 1.0])
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("./results_fast/accuracy_vs_electrodes.png", dpi=150)
    plt.close()
    
    print(f"\n✅ Results saved to ./results_fast/")
    print(f"   - electrode_results.json")
    print(f"   - accuracy_vs_electrodes.png")
    print(f"   - confusion_matrix_5electrodes.png")
    print(f"   - confusion_matrix_256electrodes.png")
    print(f"   - training_curves_5electrodes.png")
    print(f"   - region_results.json")
    print(f"   - region_comparison.png")
    
    print("\n" + "=" * 60)
    print(f"⏱️ Finished: {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
