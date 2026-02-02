"""
Explainability Module
Integrated Gradients, attention visualization, and feature importance analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from .region_mapping import BRAIN_REGIONS, REGION_NAMES, NUM_REGIONS, get_channel_names


class IntegratedGradients:
    """
    Integrated Gradients for model interpretability.
    Computes attribution scores for each input feature.
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()
        
    def compute_gradients(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        target_class: int = 1
    ) -> torch.Tensor:
        """Compute gradients of output with respect to input."""
        x = x.clone().detach().requires_grad_(True)
        
        logits = self.model(x, mask)
        
        # Get score for target class
        score = logits[:, target_class].sum()
        
        # Backward pass
        self.model.zero_grad()
        score.backward()
        
        return x.grad.detach()
    
    def compute_integrated_gradients(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        target_class: int = 1,
        n_steps: int = 50,
        baseline: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute integrated gradients attribution.
        
        Args:
            x: Input tensor of shape (batch, time, channels)
            mask: Attention mask of shape (batch, time)
            target_class: Class to explain (1 for ASD)
            n_steps: Number of interpolation steps
            baseline: Baseline input (default: zeros)
            
        Returns:
            Attribution scores of shape (batch, time, channels)
        """
        if baseline is None:
            baseline = torch.zeros_like(x)
        
        # Scale inputs from baseline to input
        scaled_inputs = []
        for step in range(n_steps + 1):
            alpha = step / n_steps
            scaled = baseline + alpha * (x - baseline)
            scaled_inputs.append(scaled)
        
        # Compute gradients for each scaled input
        gradients = []
        for scaled_input in scaled_inputs:
            grad = self.compute_gradients(scaled_input, mask, target_class)
            gradients.append(grad)
        
        # Average gradients
        avg_gradients = torch.stack(gradients).mean(dim=0)
        
        # Integrated gradients = (input - baseline) * average_gradients
        ig = (x - baseline) * avg_gradients
        
        return ig
    
    def get_channel_importance(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        target_class: int = 1,
        n_steps: int = 50
    ) -> Dict[str, np.ndarray]:
        """
        Compute channel-wise importance scores.
        
        Returns:
            Dictionary with:
            - 'channel_scores': Importance per channel (256,)
            - 'region_scores': Importance per region (5,)
            - 'temporal_scores': Importance over time (time,)
            - 'full_attribution': Full IG attribution (time, channels)
        """
        self.model.eval()
        
        x = x.to(self.device)
        mask = mask.to(self.device)
        
        # Compute integrated gradients
        ig = self.compute_integrated_gradients(x, mask, target_class, n_steps)
        
        # Move to numpy
        ig_np = ig.cpu().numpy().squeeze()  # (time, channels)
        
        # Aggregate attributions
        # Channel importance: sum absolute attribution over time
        channel_scores = np.abs(ig_np).sum(axis=0)
        
        # Temporal importance: sum absolute attribution over channels
        temporal_scores = np.abs(ig_np).sum(axis=1)
        
        # Region importance
        region_scores = {}
        for region_name, (start, end) in BRAIN_REGIONS.items():
            region_scores[region_name] = np.abs(ig_np[:, start:end]).sum()
        
        return {
            'channel_scores': channel_scores,
            'region_scores': region_scores,
            'temporal_scores': temporal_scores,
            'full_attribution': ig_np
        }


class AttentionAnalyzer:
    """
    Analyze attention patterns from the model.
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        
    @torch.no_grad()
    def get_attention_weights(
        self,
        x: torch.Tensor,
        mask: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        """
        Extract all attention weights from the model.
        
        Returns:
            Dictionary with:
            - 'temporal_attention': Per-region temporal attention (dict)
            - 'graph_attention': Inter-region attention (num_regions, num_regions)
        """
        self.model.eval()
        x = x.to(self.device)
        mask = mask.to(self.device)
        
        # Forward pass with embeddings
        _ = self.model(x, mask, return_embeddings=True)
        
        # Get temporal attention
        temporal_attention = {}
        for region_name, attn in self.model.get_temporal_attention().items():
            temporal_attention[region_name] = attn.cpu().numpy().squeeze()
        
        # Get graph attention
        gat_attention = self.model.get_gat_attention()
        if gat_attention:
            # Use the last layer's attention
            graph_attention = gat_attention[-1].cpu().numpy().squeeze()
        else:
            graph_attention = np.ones((NUM_REGIONS, NUM_REGIONS)) / NUM_REGIONS
        
        return {
            'temporal_attention': temporal_attention,
            'graph_attention': graph_attention
        }


class EmbeddingAnalyzer:
    """
    Analyze learned embeddings for visualization.
    """
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        
    @torch.no_grad()
    def extract_embeddings(
        self,
        dataloader,
        layer: str = 'subject'
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Extract embeddings for all subjects.
        
        Args:
            dataloader: Data loader
            layer: Which embeddings ('subject', 'region', 'gat')
            
        Returns:
            embeddings, labels, subject_ids
        """
        self.model.eval()
        
        all_embeddings = []
        all_labels = []
        all_subject_ids = []
        
        for batch in dataloader:
            data, mask, labels, subject_ids = batch
            data = data.to(self.device)
            mask = mask.to(self.device)
            
            # Forward pass with embeddings
            _ = self.model(data, mask, return_embeddings=True)
            
            if layer == 'subject':
                emb = self.model.subject_embedding
            elif layer == 'region':
                emb = self.model.region_embeddings.view(data.size(0), -1)
            elif layer == 'gat':
                emb = self.model.gat_embeddings.view(data.size(0), -1)
            else:
                raise ValueError(f"Unknown layer: {layer}")
            
            all_embeddings.append(emb.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_subject_ids.extend(subject_ids)
        
        return (
            np.vstack(all_embeddings),
            np.array(all_labels),
            all_subject_ids
        )
    
    @staticmethod
    def compute_pca(embeddings: np.ndarray, n_components: int = 2) -> np.ndarray:
        """Compute PCA projection."""
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_components)
        return pca.fit_transform(embeddings)
    
    @staticmethod
    def compute_tsne(
        embeddings: np.ndarray, 
        n_components: int = 2,
        perplexity: int = 5
    ) -> np.ndarray:
        """Compute t-SNE projection."""
        from sklearn.manifold import TSNE
        perplexity = min(perplexity, len(embeddings) - 1)
        tsne = TSNE(
            n_components=n_components, 
            perplexity=perplexity,
            random_state=42
        )
        return tsne.fit_transform(embeddings)
    
    @staticmethod
    def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
        """Compute pairwise cosine similarity."""
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        normalized = embeddings / norms
        
        # Compute similarity
        similarity = np.dot(normalized, normalized.T)
        
        return similarity


def analyze_all_subjects(
    model: nn.Module,
    dataloader,
    device: torch.device,
    n_steps: int = 30,
    verbose: bool = True
) -> Dict:
    """
    Perform comprehensive explainability analysis.
    
    Returns:
        Dictionary with all analysis results
    """
    model.eval()
    
    ig_analyzer = IntegratedGradients(model, device)
    attention_analyzer = AttentionAnalyzer(model, device)
    embedding_analyzer = EmbeddingAnalyzer(model, device)
    
    all_channel_importance = []
    all_region_importance = []
    all_temporal_importance = []
    all_graph_attention = []
    all_temporal_attention = {region: [] for region in REGION_NAMES}
    all_labels = []
    all_subject_ids = []
    
    iterator = tqdm(dataloader, desc="Analyzing") if verbose else dataloader
    
    for batch in iterator:
        data, mask, labels, subject_ids = batch
        
        for i in range(data.size(0)):
            single_data = data[i:i+1]
            single_mask = mask[i:i+1]
            label = labels[i].item()
            
            # Integrated Gradients
            ig_result = ig_analyzer.get_channel_importance(
                single_data, single_mask, 
                target_class=1, 
                n_steps=n_steps
            )
            
            all_channel_importance.append(ig_result['channel_scores'])
            all_region_importance.append(ig_result['region_scores'])
            all_temporal_importance.append(ig_result['temporal_scores'])
            
            # Attention weights
            attn_result = attention_analyzer.get_attention_weights(single_data, single_mask)
            all_graph_attention.append(attn_result['graph_attention'])
            
            for region_name in REGION_NAMES:
                all_temporal_attention[region_name].append(
                    attn_result['temporal_attention'][region_name]
                )
            
            all_labels.append(label)
            all_subject_ids.append(subject_ids[i])
    
    # Extract embeddings
    embeddings, labels, subject_ids = embedding_analyzer.extract_embeddings(dataloader)
    
    # Compute projections
    pca_2d = EmbeddingAnalyzer.compute_pca(embeddings, n_components=2)
    tsne_2d = EmbeddingAnalyzer.compute_tsne(embeddings, n_components=2)
    similarity_matrix = EmbeddingAnalyzer.compute_similarity_matrix(embeddings)
    
    # Aggregate importance by group
    all_channel_importance = np.array(all_channel_importance)
    all_labels = np.array(all_labels)
    
    asd_mask = all_labels == 1
    hc_mask = all_labels == 0
    
    asd_channel_importance = all_channel_importance[asd_mask].mean(axis=0) if asd_mask.any() else np.zeros(256)
    hc_channel_importance = all_channel_importance[hc_mask].mean(axis=0) if hc_mask.any() else np.zeros(256)
    
    # Region importance by group
    region_importance_asd = {region: np.mean([r[region] for r, l in zip(all_region_importance, all_labels) if l == 1])
                            for region in REGION_NAMES}
    region_importance_hc = {region: np.mean([r[region] for r, l in zip(all_region_importance, all_labels) if l == 0])
                           for region in REGION_NAMES}
    
    return {
        # Channel importance
        'channel_importance_all': all_channel_importance.mean(axis=0),
        'channel_importance_asd': asd_channel_importance,
        'channel_importance_hc': hc_channel_importance,
        'channel_importance_diff': asd_channel_importance - hc_channel_importance,
        
        # Region importance
        'region_importance_all': {r: np.mean([ri[r] for ri in all_region_importance]) for r in REGION_NAMES},
        'region_importance_asd': region_importance_asd,
        'region_importance_hc': region_importance_hc,
        
        # Graph attention (averaged)
        'graph_attention': np.mean(all_graph_attention, axis=0),
        'graph_attention_asd': np.mean([g for g, l in zip(all_graph_attention, all_labels) if l == 1], axis=0) if asd_mask.any() else np.zeros((NUM_REGIONS, NUM_REGIONS)),
        'graph_attention_hc': np.mean([g for g, l in zip(all_graph_attention, all_labels) if l == 0], axis=0) if hc_mask.any() else np.zeros((NUM_REGIONS, NUM_REGIONS)),
        
        # Temporal attention
        'temporal_attention': {r: np.mean(all_temporal_attention[r], axis=0) for r in REGION_NAMES},
        
        # Embeddings
        'embeddings': embeddings,
        'pca_2d': pca_2d,
        'tsne_2d': tsne_2d,
        'similarity_matrix': similarity_matrix,
        'labels': labels,
        'subject_ids': subject_ids,
        
        # Top channels
        'top_channels': get_top_channels(all_channel_importance.mean(axis=0), top_k=20)
    }


def get_top_channels(channel_importance: np.ndarray, top_k: int = 20) -> List[Dict]:
    """Get top k most important channels."""
    channel_names = get_channel_names()
    
    # Get sorted indices
    sorted_idx = np.argsort(channel_importance)[::-1][:top_k]
    
    top_channels = []
    for idx in sorted_idx:
        top_channels.append({
            'channel': channel_names[idx],
            'index': idx,
            'importance': channel_importance[idx],
            'region': get_region_for_channel_idx(idx)
        })
    
    return top_channels


def get_region_for_channel_idx(channel_idx: int) -> str:
    """Get region name for a channel index."""
    for region_name, (start, end) in BRAIN_REGIONS.items():
        if start <= channel_idx < end:
            return region_name
    return "unknown"

