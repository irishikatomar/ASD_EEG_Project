"""
Visualization Module
Comprehensive plotting for ASD EEG classification results.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np
import networkx as nx
from typing import Dict, List, Optional, Tuple
import os
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from .region_mapping import REGION_NAMES, REGION_COLORS, get_channel_names


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def save_figure(fig, filepath: str, dpi: int = 150):
    """Save figure to file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved: {filepath}")


def plot_loss_curve(
    losses: List[float],
    title: str,
    filepath: str,
    ylabel: str = "Loss"
):
    """Plot training loss curve."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(losses) + 1)
    ax.plot(epochs, losses, 'b-', linewidth=2, marker='o', markersize=3)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add smoothed trend line
    if len(losses) > 5:
        window = min(5, len(losses) // 3)
        smoothed = np.convolve(losses, np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(losses) + 1), smoothed, 'r--', linewidth=2, 
                alpha=0.7, label='Smoothed trend')
        ax.legend()
    
    save_figure(fig, filepath)


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_accuracies: List[float],
    filepath: str
):
    """Plot training and validation curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss curves
    axes[0].plot(epochs, train_losses, 'b-', linewidth=2, label='Train Loss')
    axes[0].plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curve
    axes[1].plot(epochs, val_accuracies, 'g-', linewidth=2, marker='o', markersize=3)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_ylim([0, 1.05])
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_figure(fig, filepath)


def plot_pca_embeddings(
    pca_coords: np.ndarray,
    labels: np.ndarray,
    subject_ids: List[str],
    filepath: str
):
    """Plot PCA projection of embeddings."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#2ecc71' if l == 0 else '#e74c3c' for l in labels]
    
    scatter = ax.scatter(
        pca_coords[:, 0], 
        pca_coords[:, 1],
        c=colors,
        s=150,
        alpha=0.7,
        edgecolors='white',
        linewidths=2
    )
    
    # Add labels
    for i, sid in enumerate(subject_ids):
        ax.annotate(
            sid, 
            (pca_coords[i, 0], pca_coords[i, 1]),
            fontsize=8,
            alpha=0.8,
            ha='center',
            va='bottom',
            xytext=(0, 5),
            textcoords='offset points'
        )
    
    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#2ecc71', label='HC (Control)', edgecolor='white'),
        mpatches.Patch(facecolor='#e74c3c', label='ASD', edgecolor='white')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=11)
    
    ax.set_xlabel('PC 1', fontsize=12)
    ax.set_ylabel('PC 2', fontsize=12)
    ax.set_title('PCA Projection of Subject Embeddings', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    save_figure(fig, filepath)


def plot_tsne_embeddings(
    tsne_coords: np.ndarray,
    labels: np.ndarray,
    subject_ids: List[str],
    filepath: str
):
    """Plot t-SNE projection of embeddings."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#2ecc71' if l == 0 else '#e74c3c' for l in labels]
    
    scatter = ax.scatter(
        tsne_coords[:, 0], 
        tsne_coords[:, 1],
        c=colors,
        s=150,
        alpha=0.7,
        edgecolors='white',
        linewidths=2
    )
    
    # Add labels
    for i, sid in enumerate(subject_ids):
        ax.annotate(
            sid, 
            (tsne_coords[i, 0], tsne_coords[i, 1]),
            fontsize=8,
            alpha=0.8,
            ha='center',
            va='bottom',
            xytext=(0, 5),
            textcoords='offset points'
        )
    
    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#2ecc71', label='HC (Control)', edgecolor='white'),
        mpatches.Patch(facecolor='#e74c3c', label='ASD', edgecolor='white')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=11)
    
    ax.set_xlabel('t-SNE 1', fontsize=12)
    ax.set_ylabel('t-SNE 2', fontsize=12)
    ax.set_title('t-SNE Projection of Subject Embeddings', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    save_figure(fig, filepath)


def plot_similarity_heatmap(
    similarity_matrix: np.ndarray,
    subject_ids: List[str],
    labels: np.ndarray,
    filepath: str
):
    """Plot subject similarity heatmap."""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Sort by label for better visualization
    sorted_idx = np.argsort(labels)
    sorted_matrix = similarity_matrix[sorted_idx][:, sorted_idx]
    sorted_ids = [subject_ids[i] for i in sorted_idx]
    sorted_labels = labels[sorted_idx]
    
    # Create heatmap
    im = ax.imshow(sorted_matrix, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Cosine Similarity', fontsize=11)
    
    # Add subject IDs
    ax.set_xticks(range(len(sorted_ids)))
    ax.set_yticks(range(len(sorted_ids)))
    ax.set_xticklabels(sorted_ids, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(sorted_ids, fontsize=9)
    
    # Color labels by group
    for i, (tick, label) in enumerate(zip(ax.get_yticklabels(), sorted_labels)):
        tick.set_color('#e74c3c' if label == 1 else '#2ecc71')
    for i, (tick, label) in enumerate(zip(ax.get_xticklabels(), sorted_labels)):
        tick.set_color('#e74c3c' if label == 1 else '#2ecc71')
    
    ax.set_title('Subject Embedding Similarity Matrix', fontsize=14, fontweight='bold')
    
    # Add group separator lines
    n_hc = sum(sorted_labels == 0)
    if 0 < n_hc < len(sorted_labels):
        ax.axhline(n_hc - 0.5, color='black', linewidth=2)
        ax.axvline(n_hc - 0.5, color='black', linewidth=2)
    
    save_figure(fig, filepath)


def plot_graph_attention(
    attention_matrix: np.ndarray,
    filepath: str,
    title: str = "Inter-Region Attention Weights"
):
    """Plot brain region attention heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    im = ax.imshow(attention_matrix, cmap='Reds', aspect='auto')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight', fontsize=11)
    
    # Add region labels
    ax.set_xticks(range(len(REGION_NAMES)))
    ax.set_yticks(range(len(REGION_NAMES)))
    ax.set_xticklabels([r.capitalize() for r in REGION_NAMES], rotation=45, ha='right', fontsize=11)
    ax.set_yticklabels([r.capitalize() for r in REGION_NAMES], fontsize=11)
    
    # Add value annotations
    for i in range(len(REGION_NAMES)):
        for j in range(len(REGION_NAMES)):
            text = ax.text(j, i, f'{attention_matrix[i, j]:.2f}',
                          ha='center', va='center', color='white' if attention_matrix[i, j] > 0.5 else 'black',
                          fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Target Region', fontsize=12)
    ax.set_ylabel('Source Region', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    save_figure(fig, filepath)


def plot_attention_graph(
    attention_matrix: np.ndarray,
    filepath: str,
    threshold: float = 0.1
):
    """Plot brain region connectivity as a graph."""
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create graph
    G = nx.DiGraph()
    
    # Add nodes
    for region in REGION_NAMES:
        G.add_node(region)
    
    # Add edges with weights
    for i, source in enumerate(REGION_NAMES):
        for j, target in enumerate(REGION_NAMES):
            if i != j and attention_matrix[i, j] > threshold:
                G.add_edge(source, target, weight=attention_matrix[i, j])
    
    # Layout
    pos = {
        'frontal': (0.5, 1.0),
        'temporal': (0.0, 0.6),
        'central': (0.5, 0.5),
        'parietal': (1.0, 0.6),
        'occipital': (0.5, 0.0)
    }
    
    # Draw nodes
    node_colors = [REGION_COLORS[r] for r in REGION_NAMES]
    nx.draw_networkx_nodes(
        G, pos, 
        node_color=node_colors,
        node_size=3000,
        alpha=0.9,
        ax=ax
    )
    
    # Draw labels
    nx.draw_networkx_labels(
        G, pos,
        labels={r: r.capitalize() for r in REGION_NAMES},
        font_size=11,
        font_weight='bold',
        ax=ax
    )
    
    # Draw edges with varying width
    edges = G.edges(data=True)
    if edges:
        weights = [e[2]['weight'] * 5 for e in edges]
        nx.draw_networkx_edges(
            G, pos,
            edgelist=[(e[0], e[1]) for e in edges],
            width=weights,
            alpha=0.6,
            edge_color='gray',
            arrows=True,
            arrowsize=20,
            connectionstyle='arc3,rad=0.1',
            ax=ax
        )
    
    ax.set_title('Brain Region Connectivity (Graph Attention)', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    save_figure(fig, filepath)


def plot_integrated_gradients_heatmap(
    ig_attribution: np.ndarray,
    filepath: str,
    max_time_points: int = 500
):
    """Plot integrated gradients attribution heatmap."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Subsample for visualization if too long
    if ig_attribution.shape[0] > max_time_points:
        step = ig_attribution.shape[0] // max_time_points
        ig_attribution = ig_attribution[::step]
    
    # Create heatmap
    vmax = np.percentile(np.abs(ig_attribution), 99)
    im = ax.imshow(
        ig_attribution.T, 
        cmap='RdBu_r', 
        aspect='auto',
        vmin=-vmax,
        vmax=vmax
    )
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attribution Score', fontsize=11)
    
    # Add region boundaries
    boundaries = [0, 51, 102, 153, 204, 256]
    for b in boundaries[1:-1]:
        ax.axhline(b - 0.5, color='white', linewidth=2, linestyle='--')
    
    # Add region labels
    region_centers = [(boundaries[i] + boundaries[i+1]) / 2 for i in range(5)]
    for center, name in zip(region_centers, REGION_NAMES):
        ax.text(-10, center, name.capitalize(), ha='right', va='center', 
                fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Channels', fontsize=12)
    ax.set_title('Integrated Gradients Attribution (Time × Channels)', fontsize=14, fontweight='bold')
    
    save_figure(fig, filepath)


def plot_region_saliency(
    temporal_attention: Dict[str, np.ndarray],
    filepath: str,
    max_time_points: int = 500
):
    """Plot region-wise temporal saliency."""
    fig, axes = plt.subplots(len(REGION_NAMES), 1, figsize=(14, 12), sharex=True)
    
    for ax, region_name in zip(axes, REGION_NAMES):
        attention = temporal_attention[region_name]
        
        # Subsample if needed
        if len(attention) > max_time_points:
            step = len(attention) // max_time_points
            attention = attention[::step]
        
        time = np.arange(len(attention))
        color = REGION_COLORS[region_name]
        
        ax.fill_between(time, attention, alpha=0.5, color=color)
        ax.plot(time, attention, color=color, linewidth=1.5)
        ax.set_ylabel(region_name.capitalize(), fontsize=11)
        ax.set_ylim([0, attention.max() * 1.2])
        ax.grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Time', fontsize=12)
    fig.suptitle('Region-wise Temporal Attention Saliency', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_figure(fig, filepath)


def plot_channel_importance(
    top_channels: List[Dict],
    filepath: str
):
    """Plot top channel importance bar chart."""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    channels = [c['channel'] for c in top_channels]
    importances = [c['importance'] for c in top_channels]
    regions = [c['region'] for c in top_channels]
    colors = [REGION_COLORS[r] for r in regions]
    
    bars = ax.barh(range(len(channels)), importances, color=colors, alpha=0.8, edgecolor='white')
    
    ax.set_yticks(range(len(channels)))
    ax.set_yticklabels(channels, fontsize=10)
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('Top 20 Most Important EEG Channels', fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # Legend for regions
    legend_handles = [mpatches.Patch(color=REGION_COLORS[r], label=r.capitalize()) 
                     for r in REGION_NAMES]
    ax.legend(handles=legend_handles, loc='lower right', fontsize=10)
    
    save_figure(fig, filepath)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    filepath: str
):
    """Plot confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    cm = confusion_matrix(y_true, y_pred)
    
    im = ax.imshow(cm, cmap='Blues')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    
    # Add labels
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['HC (Control)', 'ASD'], fontsize=11)
    ax.set_yticklabels(['HC (Control)', 'ASD'], fontsize=11)
    
    # Add values
    for i in range(2):
        for j in range(2):
            text = ax.text(j, i, str(cm[i, j]),
                          ha='center', va='center', 
                          color='white' if cm[i, j] > cm.max()/2 else 'black',
                          fontsize=16, fontweight='bold')
    
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    
    save_figure(fig, filepath)


def plot_roc_curves(
    fold_results: List[Dict],
    filepath: str
):
    """Plot ROC curves for all folds."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(fold_results)))
    
    mean_fpr = np.linspace(0, 1, 100)
    tprs = []
    aucs = []
    
    for i, result in enumerate(fold_results):
        if 'fpr' in result and 'tpr' in result:
            fpr = result['fpr']
            tpr = result['tpr']
            auc = result['roc_auc']
            
            ax.plot(fpr, tpr, color=colors[i], alpha=0.5, 
                   label=f'Fold {i+1} (AUC = {auc:.2f})')
            
            # Interpolate for mean calculation
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(auc)
    
    # Plot mean ROC
    if tprs:
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        
        ax.plot(mean_fpr, mean_tpr, color='blue', linewidth=3,
               label=f'Mean ROC (AUC = {mean_auc:.2f} ± {std_auc:.2f})')
        
        # Add confidence interval
        std_tpr = np.std(tprs, axis=0)
        ax.fill_between(mean_fpr, 
                       np.maximum(mean_tpr - std_tpr, 0),
                       np.minimum(mean_tpr + std_tpr, 1),
                       color='blue', alpha=0.2)
    
    # Diagonal line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves per Fold', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    save_figure(fig, filepath)


def plot_precision_recall_curves(
    fold_results: List[Dict],
    filepath: str
):
    """Plot precision-recall curves for all folds."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(fold_results)))
    
    for i, result in enumerate(fold_results):
        if 'precision_curve' in result and 'recall_curve' in result:
            precision = result['precision_curve']
            recall = result['recall_curve']
            ap = result.get('avg_precision', result['precision'])
            
            ax.plot(recall, precision, color=colors[i], alpha=0.7,
                   label=f'Fold {i+1} (AP = {ap:.2f})')
    
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves per Fold', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    save_figure(fig, filepath)


def plot_mean_waveforms(
    dataset,
    filepath: str,
    max_time_points: int = 1000
):
    """Plot mean EEG waveforms per region for ASD vs HC."""
    from .region_mapping import BRAIN_REGIONS
    
    fig, axes = plt.subplots(len(REGION_NAMES), 1, figsize=(14, 12), sharex=True)
    
    # Separate data by label
    asd_data = []
    hc_data = []
    
    for i in range(len(dataset)):
        data, mask, label, _ = dataset[i]
        if label.item() == 1:
            asd_data.append(data.numpy())
        else:
            hc_data.append(data.numpy())
    
    # Stack and compute means
    if asd_data:
        asd_data = np.stack(asd_data)
    if hc_data:
        hc_data = np.stack(hc_data)
    
    for ax, region_name in zip(axes, REGION_NAMES):
        start, end = BRAIN_REGIONS[region_name]
        
        # Compute mean waveform for region (average across channels)
        if len(asd_data) > 0:
            asd_region = asd_data[:, :, start:end].mean(axis=(0, 2))
            if len(asd_region) > max_time_points:
                step = len(asd_region) // max_time_points
                asd_region = asd_region[::step]
            time = np.arange(len(asd_region))
            ax.plot(time, asd_region, color='#e74c3c', linewidth=1.5, label='ASD', alpha=0.8)
        
        if len(hc_data) > 0:
            hc_region = hc_data[:, :, start:end].mean(axis=(0, 2))
            if len(hc_region) > max_time_points:
                step = len(hc_region) // max_time_points
                hc_region = hc_region[::step]
            time = np.arange(len(hc_region))
            ax.plot(time, hc_region, color='#2ecc71', linewidth=1.5, label='HC', alpha=0.8)
        
        ax.set_ylabel(region_name.capitalize(), fontsize=11)
        ax.grid(True, alpha=0.3)
        
        if region_name == REGION_NAMES[0]:
            ax.legend(loc='upper right')
    
    axes[-1].set_xlabel('Time', fontsize=12)
    fig.suptitle('Mean EEG Waveform per Region: ASD vs HC', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_figure(fig, filepath)


def generate_all_plots(
    results_dir: str,
    pretrain_losses: List[float],
    cv_results: Dict,
    explainability_results: Dict,
    dataset
):
    """Generate all required visualizations."""
    os.makedirs(results_dir, exist_ok=True)
    print(f"\nGenerating visualizations in {results_dir}...")
    
    # 1. Pretraining loss curve
    plot_loss_curve(
        pretrain_losses,
        "Contrastive Pretraining Loss",
        os.path.join(results_dir, "pretraining_loss.png")
    )
    
    # 2 & 3. Fine-tuning loss and validation accuracy curves
    if cv_results['fold_results']:
        # Use first fold for detailed curves
        first_fold = cv_results['fold_results'][0]
        plot_training_curves(
            first_fold['train_losses'],
            first_fold['val_losses'],
            first_fold['val_accuracies'],
            os.path.join(results_dir, "finetuning_curves.png")
        )
    
    # 4. PCA embeddings
    plot_pca_embeddings(
        explainability_results['pca_2d'],
        explainability_results['labels'],
        explainability_results['subject_ids'],
        os.path.join(results_dir, "pca_embeddings.png")
    )
    
    # 5. t-SNE embeddings
    plot_tsne_embeddings(
        explainability_results['tsne_2d'],
        explainability_results['labels'],
        explainability_results['subject_ids'],
        os.path.join(results_dir, "tsne_embeddings.png")
    )
    
    # 6. Subject similarity heatmap
    plot_similarity_heatmap(
        explainability_results['similarity_matrix'],
        explainability_results['subject_ids'],
        explainability_results['labels'],
        os.path.join(results_dir, "similarity_heatmap.png")
    )
    
    # 7. Inter-region attention heatmap
    plot_graph_attention(
        explainability_results['graph_attention'],
        os.path.join(results_dir, "graph_attention_heatmap.png")
    )
    
    # Also plot ASD vs HC attention comparison
    plot_graph_attention(
        explainability_results['graph_attention_asd'],
        os.path.join(results_dir, "graph_attention_heatmap_asd.png"),
        title="Inter-Region Attention (ASD Subjects)"
    )
    plot_graph_attention(
        explainability_results['graph_attention_hc'],
        os.path.join(results_dir, "graph_attention_heatmap_hc.png"),
        title="Inter-Region Attention (HC Subjects)"
    )
    
    # 8. Attention graph plot
    plot_attention_graph(
        explainability_results['graph_attention'],
        os.path.join(results_dir, "attention_graph.png")
    )
    
    # 9. Integrated Gradients heatmap (if available)
    if 'channel_importance_all' in explainability_results:
        # Create a simple IG visualization using channel importance
        channel_imp = explainability_results['channel_importance_all']
        # Reshape to time x channel format for visualization
        ig_viz = np.tile(channel_imp, (100, 1))  # Repeat for visualization
        plot_integrated_gradients_heatmap(
            ig_viz,
            os.path.join(results_dir, "integrated_gradients.png")
        )
    
    # 10. Region-wise saliency curves
    plot_region_saliency(
        explainability_results['temporal_attention'],
        os.path.join(results_dir, "region_saliency.png")
    )
    
    # 11. Top channel importance
    plot_channel_importance(
        explainability_results['top_channels'],
        os.path.join(results_dir, "channel_importance.png")
    )
    
    # 12. Confusion matrix
    plot_confusion_matrix(
        cv_results['all_labels'],
        cv_results['all_predictions'],
        os.path.join(results_dir, "confusion_matrix.png")
    )
    
    # 13. ROC curves per fold
    plot_roc_curves(
        cv_results['fold_results'],
        os.path.join(results_dir, "roc_curves.png")
    )
    
    # 14. Precision-Recall curves
    plot_precision_recall_curves(
        cv_results['fold_results'],
        os.path.join(results_dir, "precision_recall_curves.png")
    )
    
    # 15. ASD vs HC mean waveform per region
    plot_mean_waveforms(
        dataset,
        os.path.join(results_dir, "mean_waveforms.png")
    )
    
    print(f"\n✓ All visualizations saved to {results_dir}")

