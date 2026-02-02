"""
Deep Learning Model Module
Region-wise temporal encoders + Graph Attention Network for ASD classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import math

from .region_mapping import BRAIN_REGIONS, REGION_NAMES, NUM_REGIONS, get_region_size


class RegionalTemporalEncoder(nn.Module):
    """
    Temporal encoder for a single brain region using Bidirectional GRU.
    Processes time-series EEG data from a specific brain region.
    """
    
    def __init__(
        self,
        input_channels: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True
    ):
        super().__init__()
        
        self.input_channels = input_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_channels, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # GRU encoder
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU()
        )
        
        # Temporal attention for aggregation
        self.temporal_attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through regional encoder.
        
        Args:
            x: Input tensor of shape (batch, time, channels)
            mask: Attention mask of shape (batch, time)
            
        Returns:
            region_embedding: Aggregated region representation (batch, hidden)
            temporal_features: Full temporal sequence (batch, time, hidden)
            attention_weights: Temporal attention weights (batch, time)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project input
        x = self.input_proj(x)
        
        # GRU encoding
        gru_out, _ = self.gru(x)
        
        # Project to hidden size
        temporal_features = self.output_proj(gru_out)
        
        # Compute temporal attention
        attn_scores = self.temporal_attention(temporal_features).squeeze(-1)
        
        # Apply mask if provided
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        attention_weights = F.softmax(attn_scores, dim=-1)
        
        # Handle all-masked sequences
        attention_weights = attention_weights.masked_fill(
            attention_weights.isnan(), 0.0
        )
        
        # Aggregate with attention
        region_embedding = torch.bmm(
            attention_weights.unsqueeze(1), 
            temporal_features
        ).squeeze(1)
        
        return region_embedding, temporal_features, attention_weights


class GraphAttentionLayer(nn.Module):
    """
    Graph Attention Layer for inter-region connectivity learning.
    Learns attention weights between brain regions.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        dropout: float = 0.3,
        alpha: float = 0.2
    ):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.head_dim = out_features // num_heads
        
        # Multi-head attention projections
        self.W_q = nn.Linear(in_features, out_features, bias=False)
        self.W_k = nn.Linear(in_features, out_features, bias=False)
        self.W_v = nn.Linear(in_features, out_features, bias=False)
        
        # Output projection
        self.W_o = nn.Linear(out_features, out_features)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_features)
        
        # Store attention weights for visualization
        self.attention_weights = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through graph attention.
        
        Args:
            x: Node features of shape (batch, num_regions, features)
            
        Returns:
            Updated node features of shape (batch, num_regions, out_features)
        """
        batch_size, num_nodes, _ = x.shape
        
        # Project to Q, K, V
        Q = self.W_q(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        K = self.W_k(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        V = self.W_v(x).view(batch_size, num_nodes, self.num_heads, self.head_dim)
        
        # Transpose for attention: (batch, heads, nodes, dim)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # Compute attention scores
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        
        # Softmax attention
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Store for visualization (average over heads)
        self.attention_weights = attn_weights.mean(dim=1).detach()
        
        # Apply attention to values
        out = torch.matmul(attn_weights, V)
        
        # Reshape and project
        out = out.transpose(1, 2).contiguous().view(batch_size, num_nodes, -1)
        out = self.W_o(out)
        
        # Residual connection and layer norm
        out = self.layer_norm(out + x if x.size(-1) == out.size(-1) else out)
        
        return out
    
    def get_attention_weights(self) -> Optional[torch.Tensor]:
        """Return stored attention weights for visualization."""
        return self.attention_weights


class GraphAttentionNetwork(nn.Module):
    """
    Multi-layer Graph Attention Network for brain region connectivity.
    """
    
    def __init__(
        self,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.layers = nn.ModuleList([
            GraphAttentionLayer(
                in_features=hidden_size,
                out_features=hidden_size,
                num_heads=num_heads,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])
        
        self.final_layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GAT layers.
        
        Args:
            x: Region embeddings of shape (batch, num_regions, hidden)
            
        Returns:
            Updated embeddings of shape (batch, num_regions, hidden)
        """
        for layer in self.layers:
            x = layer(x)
        return self.final_layer_norm(x)
    
    def get_attention_weights(self) -> List[torch.Tensor]:
        """Get attention weights from all layers."""
        return [layer.get_attention_weights() for layer in self.layers 
                if layer.get_attention_weights() is not None]


class ASDClassifier(nn.Module):
    """
    Full model for ASD classification from raw EEG.
    Combines regional encoders, graph attention, and classification head.
    """
    
    def __init__(
        self,
        hidden_size: int = 128,
        num_gru_layers: int = 2,
        num_gat_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.3,
        num_classes: int = 2
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        
        # Regional temporal encoders (one per brain region)
        self.region_encoders = nn.ModuleDict()
        for region_name in REGION_NAMES:
            region_channels = get_region_size(region_name)
            self.region_encoders[region_name] = RegionalTemporalEncoder(
                input_channels=region_channels,
                hidden_size=hidden_size,
                num_layers=num_gru_layers,
                dropout=dropout
            )
        
        # Graph Attention Network for inter-region learning
        self.gat = GraphAttentionNetwork(
            hidden_size=hidden_size,
            num_layers=num_gat_layers,
            num_heads=num_heads,
            dropout=dropout
        )
        
        # Global pooling and classification
        self.global_pool = nn.Sequential(
            nn.Linear(hidden_size * NUM_REGIONS, hidden_size * 2),
            nn.LayerNorm(hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )
        
        # Store intermediate representations for explainability
        self.region_embeddings = None
        self.region_temporal_features = None
        self.region_attention_weights = None
        self.gat_embeddings = None
        self.subject_embedding = None
        
    def forward(
        self, 
        x: torch.Tensor, 
        mask: Optional[torch.Tensor] = None,
        return_embeddings: bool = False
    ) -> torch.Tensor:
        """
        Forward pass for ASD classification.
        
        Args:
            x: Raw EEG data of shape (batch, time, 256)
            mask: Attention mask of shape (batch, time)
            return_embeddings: Whether to store intermediate representations
            
        Returns:
            logits: Classification logits of shape (batch, num_classes)
        """
        batch_size = x.shape[0]
        
        # Process each brain region
        region_embeddings = []
        region_temporal = {}
        region_attention = {}
        
        for region_name, (start, end) in BRAIN_REGIONS.items():
            # Extract region channels
            region_data = x[:, :, start:end]
            
            # Encode region
            emb, temporal, attn = self.region_encoders[region_name](region_data, mask)
            
            region_embeddings.append(emb)
            region_temporal[region_name] = temporal
            region_attention[region_name] = attn
        
        # Stack region embeddings: (batch, num_regions, hidden)
        region_emb_stack = torch.stack(region_embeddings, dim=1)
        
        # Apply graph attention for inter-region learning
        gat_out = self.gat(region_emb_stack)
        
        # Flatten region embeddings
        flat_emb = gat_out.view(batch_size, -1)
        
        # Global pooling
        subject_emb = self.global_pool(flat_emb)
        
        # Classification
        logits = self.classifier(subject_emb)
        
        # Store for explainability
        if return_embeddings:
            self.region_embeddings = region_emb_stack.detach()
            self.region_temporal_features = region_temporal
            self.region_attention_weights = region_attention
            self.gat_embeddings = gat_out.detach()
            self.subject_embedding = subject_emb.detach()
        
        return logits
    
    def get_embedding(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get subject-level embeddings without classification.
        Used for contrastive learning and visualization.
        """
        batch_size = x.shape[0]
        
        region_embeddings = []
        for region_name, (start, end) in BRAIN_REGIONS.items():
            region_data = x[:, :, start:end]
            emb, _, _ = self.region_encoders[region_name](region_data, mask)
            region_embeddings.append(emb)
        
        region_emb_stack = torch.stack(region_embeddings, dim=1)
        gat_out = self.gat(region_emb_stack)
        flat_emb = gat_out.view(batch_size, -1)
        subject_emb = self.global_pool(flat_emb)
        
        return subject_emb
    
    def get_region_embeddings(self) -> Optional[torch.Tensor]:
        """Return stored region embeddings."""
        return self.region_embeddings
    
    def get_gat_attention(self) -> List[torch.Tensor]:
        """Return graph attention weights from GAT layers."""
        return self.gat.get_attention_weights()
    
    def get_temporal_attention(self) -> Optional[Dict[str, torch.Tensor]]:
        """Return temporal attention weights for each region."""
        return self.region_attention_weights


class ProjectionHead(nn.Module):
    """
    Projection head for contrastive learning.
    Maps embeddings to a lower-dimensional space for contrastive loss.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 64):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class ContrastiveModel(nn.Module):
    """
    Wrapper model for contrastive pretraining.
    Combines base encoder with projection head.
    """
    
    def __init__(self, base_model: ASDClassifier, projection_dim: int = 64):
        super().__init__()
        
        self.encoder = base_model
        self.projection_head = ProjectionHead(
            input_dim=base_model.hidden_size * 2,
            hidden_dim=base_model.hidden_size,
            output_dim=projection_dim
        )
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get projected embeddings for contrastive learning."""
        embedding = self.encoder.get_embedding(x, mask)
        projection = self.projection_head(embedding)
        return projection
    
    def get_embedding(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Get embeddings without projection (for downstream tasks)."""
        return self.encoder.get_embedding(x, mask)

