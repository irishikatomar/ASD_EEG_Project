"""
Contrastive Learning Module
Self-supervised pretraining for learning EEG representations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Tuple, List, Optional, Dict
import numpy as np
from tqdm import tqdm
import random


class EEGAugmentations:
    """
    Data augmentation strategies for EEG signals.
    Creates different views of the same subject for contrastive learning.
    """
    
    def __init__(
        self,
        noise_std: float = 0.1,
        time_mask_ratio: float = 0.1,
        channel_mask_ratio: float = 0.1,
        scale_range: Tuple[float, float] = (0.8, 1.2),
        time_shift_ratio: float = 0.1
    ):
        self.noise_std = noise_std
        self.time_mask_ratio = time_mask_ratio
        self.channel_mask_ratio = channel_mask_ratio
        self.scale_range = scale_range
        self.time_shift_ratio = time_shift_ratio
        
    def add_gaussian_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise to signal."""
        noise = torch.randn_like(x) * self.noise_std
        return x + noise
    
    def time_masking(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly mask time segments."""
        batch_size, seq_len, channels = x.shape
        x_aug = x.clone()
        mask_aug = mask.clone()
        
        for i in range(batch_size):
            valid_len = int(mask[i].sum().item())
            mask_len = max(1, int(valid_len * self.time_mask_ratio))
            
            if valid_len > mask_len:
                start = random.randint(0, valid_len - mask_len)
                x_aug[i, start:start+mask_len, :] = 0
                mask_aug[i, start:start+mask_len] = 0
                
        return x_aug, mask_aug
    
    def channel_masking(self, x: torch.Tensor) -> torch.Tensor:
        """Randomly mask channels."""
        batch_size, seq_len, channels = x.shape
        x_aug = x.clone()
        
        num_mask = max(1, int(channels * self.channel_mask_ratio))
        mask_channels = random.sample(range(channels), num_mask)
        x_aug[:, :, mask_channels] = 0
        
        return x_aug
    
    def random_scaling(self, x: torch.Tensor) -> torch.Tensor:
        """Apply random scaling."""
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        return x * scale
    
    def time_shift(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly shift signal in time."""
        batch_size, seq_len, channels = x.shape
        x_aug = x.clone()
        mask_aug = mask.clone()
        
        max_shift = int(seq_len * self.time_shift_ratio)
        shift = random.randint(-max_shift, max_shift)
        
        if shift > 0:
            x_aug[:, shift:, :] = x[:, :-shift, :]
            x_aug[:, :shift, :] = 0
            mask_aug[:, :shift] = 0
        elif shift < 0:
            x_aug[:, :shift, :] = x[:, -shift:, :]
            x_aug[:, shift:, :] = 0
            mask_aug[:, shift:] = 0
            
        return x_aug, mask_aug
    
    def augment(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply random augmentations to create a view.
        
        Args:
            x: Input tensor of shape (batch, time, channels)
            mask: Attention mask of shape (batch, time)
            
        Returns:
            Augmented tensor and mask
        """
        # Apply random combination of augmentations
        x_aug = x.clone()
        mask_aug = mask.clone()
        
        # Always add some noise
        x_aug = self.add_gaussian_noise(x_aug)
        
        # Randomly apply other augmentations
        if random.random() > 0.5:
            x_aug = self.random_scaling(x_aug)
        
        if random.random() > 0.5:
            x_aug, mask_aug = self.time_masking(x_aug, mask_aug)
            
        if random.random() > 0.5:
            x_aug = self.channel_masking(x_aug)
            
        if random.random() > 0.7:
            x_aug, mask_aug = self.time_shift(x_aug, mask_aug)
        
        return x_aug, mask_aug


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss.
    Implementation of SimCLR contrastive loss.
    """
    
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """
        Compute NT-Xent loss.
        
        Args:
            z_i: First view projections (batch, dim)
            z_j: Second view projections (batch, dim)
            
        Returns:
            Contrastive loss value
        """
        batch_size = z_i.shape[0]
        
        # Concatenate views
        z = torch.cat([z_i, z_j], dim=0)  # (2*batch, dim)
        
        # Compute similarity matrix
        sim = torch.mm(z, z.t()) / self.temperature  # (2*batch, 2*batch)
        
        # Create labels for positive pairs
        # For each sample i, its positive pair is at i + batch_size
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size),
            torch.arange(0, batch_size)
        ]).to(z.device)
        
        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, dtype=torch.bool).to(z.device)
        sim.masked_fill_(mask, float('-inf'))
        
        # Cross entropy loss
        loss = F.cross_entropy(sim, labels)
        
        return loss


class SubjectContrastiveLoss(nn.Module):
    """
    Subject-level contrastive loss.
    Ensures different augmentations of same subject are similar,
    while different subjects are dissimilar.
    """
    
    def __init__(self, temperature: float = 0.5, margin: float = 1.0):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.ntxent = NTXentLoss(temperature)
        
    def forward(
        self, 
        z_i: torch.Tensor, 
        z_j: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute contrastive loss with optional label supervision.
        
        Args:
            z_i: First view projections
            z_j: Second view projections
            labels: Optional class labels for supervised contrastive
            
        Returns:
            Loss value
        """
        # Basic NT-Xent loss for instance discrimination
        loss = self.ntxent(z_i, z_j)
        
        # If labels provided, add supervised contrastive component
        if labels is not None:
            batch_size = z_i.shape[0]
            z = torch.cat([z_i, z_j], dim=0)
            labels_extended = torch.cat([labels, labels], dim=0)
            
            # Similarity matrix
            sim = torch.mm(z, z.t()) / self.temperature
            
            # Create positive mask based on labels
            label_matrix = labels_extended.unsqueeze(0) == labels_extended.unsqueeze(1)
            
            # Exclude self-similarity
            self_mask = ~torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
            positive_mask = label_matrix & self_mask
            
            # Supervised contrastive loss
            exp_sim = torch.exp(sim) * self_mask.float()
            
            # Avoid division by zero
            positive_sim = (exp_sim * positive_mask.float()).sum(dim=1)
            all_sim = exp_sim.sum(dim=1) + 1e-8
            
            sup_loss = -torch.log(positive_sim / all_sim + 1e-8)
            sup_loss = sup_loss[positive_mask.sum(dim=1) > 0].mean()
            
            if not torch.isnan(sup_loss):
                loss = loss + 0.5 * sup_loss
        
        return loss


class ContrastivePretrainer:
    """
    Handles contrastive pretraining of EEG encoder.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        temperature: float = 0.5
    ):
        self.model = model.to(device)
        self.device = device
        self.augmentations = EEGAugmentations()
        self.criterion = SubjectContrastiveLoss(temperature=temperature)
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2
        )
        
        self.loss_history: List[float] = []
        
    def train_epoch(
        self, 
        dataloader: DataLoader,
        use_labels: bool = False
    ) -> float:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training data loader
            use_labels: Whether to use labels for supervised contrastive
            
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            data, mask, labels, _ = batch
            data = data.to(self.device)
            mask = mask.to(self.device)
            labels = labels.to(self.device) if use_labels else None
            
            # Create two augmented views
            view1, mask1 = self.augmentations.augment(data, mask)
            view2, mask2 = self.augmentations.augment(data, mask)
            
            # Get projections
            z1 = self.model(view1, mask1)
            z2 = self.model(view2, mask2)
            
            # Compute loss
            loss = self.criterion(z1, z2, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        self.scheduler.step()
        
        avg_loss = total_loss / max(num_batches, 1)
        self.loss_history.append(avg_loss)
        
        return avg_loss
    
    def pretrain(
        self,
        dataloader: DataLoader,
        num_epochs: int = 50,
        use_labels: bool = False,
        verbose: bool = True
    ) -> List[float]:
        """
        Full pretraining loop.
        
        Args:
            dataloader: Training data loader
            num_epochs: Number of pretraining epochs
            use_labels: Whether to use labels for supervised contrastive
            verbose: Whether to print progress
            
        Returns:
            Loss history
        """
        print(f"Starting contrastive pretraining for {num_epochs} epochs")
        print(f"Using {'supervised' if use_labels else 'self-supervised'} contrastive learning")
        
        iterator = tqdm(range(num_epochs), desc="Pretraining") if verbose else range(num_epochs)
        
        for epoch in iterator:
            loss = self.train_epoch(dataloader, use_labels)
            
            if verbose:
                if isinstance(iterator, tqdm):
                    iterator.set_postfix({'loss': f'{loss:.4f}'})
                elif (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {loss:.4f}")
        
        print(f"Pretraining complete. Final loss: {self.loss_history[-1]:.4f}")
        return self.loss_history
    
    def get_embeddings(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Extract embeddings for all subjects.
        
        Returns:
            embeddings: Array of shape (num_subjects, embedding_dim)
            labels: Array of labels
            subject_ids: List of subject identifiers
        """
        self.model.eval()
        
        all_embeddings = []
        all_labels = []
        all_ids = []
        
        with torch.no_grad():
            for batch in dataloader:
                data, mask, labels, subject_ids = batch
                data = data.to(self.device)
                mask = mask.to(self.device)
                
                embeddings = self.model.get_embedding(data, mask)
                
                all_embeddings.append(embeddings.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_ids.extend(subject_ids)
        
        return (
            np.vstack(all_embeddings),
            np.array(all_labels),
            all_ids
        )


def pretrain_model(
    model: nn.Module,
    dataset,
    device: torch.device,
    num_epochs: int = 50,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    use_labels: bool = False
) -> Tuple[nn.Module, List[float]]:
    """
    Convenience function to pretrain a model.
    
    Args:
        model: ContrastiveModel instance
        dataset: EEGDataset instance
        device: Torch device
        num_epochs: Number of pretraining epochs
        batch_size: Batch size
        learning_rate: Learning rate
        use_labels: Whether to use supervised contrastive
        
    Returns:
        Pretrained model and loss history
    """
    from torch.utils.data import DataLoader
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )
    
    pretrainer = ContrastivePretrainer(
        model=model,
        device=device,
        learning_rate=learning_rate
    )
    
    loss_history = pretrainer.pretrain(
        dataloader,
        num_epochs=num_epochs,
        use_labels=use_labels
    )
    
    return model, loss_history

