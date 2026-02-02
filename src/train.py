"""
Training Module
Subject-wise cross-validation training with logging and evaluation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score
)
import copy


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None
        
    def __call__(self, score: float, model: nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_model_state = copy.deepcopy(model.state_dict())
            return False
            
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
            
        if improved:
            self.best_score = score
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                
        return self.early_stop


class Trainer:
    """
    Training handler with comprehensive logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        class_weights: Optional[torch.Tensor] = None
    ):
        self.model = model.to(device)
        self.device = device
        
        # Class weights for imbalanced data
        if class_weights is not None:
            class_weights = class_weights.to(device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
        
        # Training logs
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.val_accuracies: List[float] = []
        self.learning_rates: List[float] = []
        
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in train_loader:
            data, mask, labels, _ = batch
            data = data.to(self.device)
            mask = mask.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            logits = self.model(data, mask)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
        return total_loss / max(num_batches, 1)
    
    @torch.no_grad()
    def evaluate(
        self, 
        val_loader: DataLoader, 
        return_predictions: bool = False
    ) -> Dict:
        """
        Evaluate model on validation set.
        
        Returns:
            Dictionary with metrics and optionally predictions
        """
        self.model.eval()
        
        all_labels = []
        all_preds = []
        all_probs = []
        all_subject_ids = []
        total_loss = 0.0
        num_batches = 0
        
        for batch in val_loader:
            data, mask, labels, subject_ids = batch
            data = data.to(self.device)
            mask = mask.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            logits = self.model(data, mask)
            loss = self.criterion(logits, labels)
            
            # Get predictions and probabilities
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of ASD
            all_subject_ids.extend(subject_ids)
            
            total_loss += loss.item()
            num_batches += 1
        
        # Calculate metrics
        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        
        metrics = {
            'loss': total_loss / max(num_batches, 1),
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'f1': f1_score(all_labels, all_preds, zero_division=0),
            'confusion_matrix': confusion_matrix(all_labels, all_preds),
        }
        
        # ROC AUC (only if both classes present)
        if len(np.unique(all_labels)) > 1:
            metrics['roc_auc'] = roc_auc_score(all_labels, all_probs)
            metrics['fpr'], metrics['tpr'], _ = roc_curve(all_labels, all_probs)
            metrics['precision_curve'], metrics['recall_curve'], _ = precision_recall_curve(all_labels, all_probs)
            metrics['avg_precision'] = average_precision_score(all_labels, all_probs)
        else:
            metrics['roc_auc'] = 0.5
            
        if return_predictions:
            metrics['labels'] = all_labels
            metrics['predictions'] = all_preds
            metrics['probabilities'] = all_probs
            metrics['subject_ids'] = all_subject_ids
            
        return metrics
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int = 100,
        patience: int = 15,
        verbose: bool = True
    ) -> Dict:
        """
        Full training loop with early stopping.
        
        Returns:
            Dictionary with training history and best metrics
        """
        early_stopping = EarlyStopping(patience=patience, mode='max')
        
        iterator = tqdm(range(num_epochs), desc="Training") if verbose else range(num_epochs)
        
        for epoch in iterator:
            # Training
            train_loss = self.train_epoch(train_loader)
            
            # Validation
            val_metrics = self.evaluate(val_loader)
            
            # Update scheduler
            self.scheduler.step(val_metrics['loss'])
            
            # Log metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_metrics['loss'])
            self.val_accuracies.append(val_metrics['accuracy'])
            self.learning_rates.append(self.optimizer.param_groups[0]['lr'])
            
            if verbose:
                if isinstance(iterator, tqdm):
                    iterator.set_postfix({
                        'train_loss': f"{train_loss:.4f}",
                        'val_loss': f"{val_metrics['loss']:.4f}",
                        'val_acc': f"{val_metrics['accuracy']:.4f}"
                    })
            
            # Early stopping check
            if early_stopping(val_metrics['accuracy'], self.model):
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break
        
        # Load best model
        if early_stopping.best_model_state is not None:
            self.model.load_state_dict(early_stopping.best_model_state)
        
        # Final evaluation
        final_metrics = self.evaluate(val_loader, return_predictions=True)
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates,
            'best_accuracy': early_stopping.best_score,
            'final_metrics': final_metrics
        }


def cross_validate(
    model_class,
    model_kwargs: Dict,
    dataset,
    cv_splits: List[Tuple[List[int], List[int]]],
    device: torch.device,
    pretrained_state: Optional[Dict] = None,
    num_epochs: int = 100,
    batch_size: int = 4,
    learning_rate: float = 1e-4,
    patience: int = 15,
    verbose: bool = True
) -> Dict:
    """
    Perform subject-wise cross-validation.
    
    Args:
        model_class: Model class to instantiate
        model_kwargs: Keyword arguments for model
        dataset: Full EEGDataset
        cv_splits: List of (train_idx, test_idx) tuples
        device: Torch device
        pretrained_state: Optional pretrained weights
        num_epochs: Max training epochs per fold
        batch_size: Training batch size
        learning_rate: Initial learning rate
        patience: Early stopping patience
        verbose: Print progress
        
    Returns:
        Dictionary with all fold results and aggregated metrics
    """
    print(f"\n{'='*60}")
    print(f"Starting {len(cv_splits)}-fold cross-validation")
    print(f"{'='*60}\n")
    
    fold_results = []
    all_labels = []
    all_predictions = []
    all_probabilities = []
    all_subject_ids = []
    
    for fold_idx, (train_indices, test_indices) in enumerate(cv_splits):
        print(f"\n--- Fold {fold_idx + 1}/{len(cv_splits)} ---")
        
        # Create data loaders
        train_subset = Subset(dataset, train_indices)
        test_subset = Subset(dataset, test_indices)
        
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False
        )
        
        test_loader = DataLoader(
            test_subset,
            batch_size=batch_size,
            shuffle=False
        )
        
        # Initialize fresh model for this fold
        model = model_class(**model_kwargs)
        
        # Load pretrained weights if available
        if pretrained_state is not None:
            # Only load encoder weights, not classifier
            model_state = model.state_dict()
            pretrained_keys = [k for k in pretrained_state.keys() 
                             if k in model_state and 'classifier' not in k]
            
            for key in pretrained_keys:
                if model_state[key].shape == pretrained_state[key].shape:
                    model_state[key] = pretrained_state[key]
            
            model.load_state_dict(model_state)
            print(f"Loaded {len(pretrained_keys)} pretrained parameters")
        
        # Calculate class weights for this fold
        train_labels = [dataset.labels[i] for i in train_indices]
        class_counts = np.bincount(train_labels)
        class_weights = torch.tensor(
            len(train_labels) / (len(class_counts) * class_counts),
            dtype=torch.float32
        )
        
        # Create trainer
        trainer = Trainer(
            model=model,
            device=device,
            learning_rate=learning_rate,
            class_weights=class_weights
        )
        
        # Train
        fold_history = trainer.train(
            train_loader,
            test_loader,
            num_epochs=num_epochs,
            patience=patience,
            verbose=verbose
        )
        
        # Store results
        metrics = fold_history['final_metrics']
        fold_results.append({
            'fold': fold_idx + 1,
            'train_losses': fold_history['train_losses'],
            'val_losses': fold_history['val_losses'],
            'val_accuracies': fold_history['val_accuracies'],
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
            'roc_auc': metrics.get('roc_auc', 0.5),
            'confusion_matrix': metrics['confusion_matrix'],
            'model_state': copy.deepcopy(model.state_dict())
        })
        
        # Store ROC curve data if available
        if 'fpr' in metrics:
            fold_results[-1]['fpr'] = metrics['fpr']
            fold_results[-1]['tpr'] = metrics['tpr']
            fold_results[-1]['precision_curve'] = metrics['precision_curve']
            fold_results[-1]['recall_curve'] = metrics['recall_curve']
        
        # Aggregate predictions
        all_labels.extend(metrics['labels'])
        all_predictions.extend(metrics['predictions'])
        all_probabilities.extend(metrics['probabilities'])
        all_subject_ids.extend(metrics['subject_ids'])
        
        print(f"Fold {fold_idx + 1} Results:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1 Score: {metrics['f1']:.4f}")
        print(f"  ROC AUC: {metrics.get('roc_auc', 'N/A')}")
    
    # Aggregate metrics across all folds
    aggregate_metrics = {
        'accuracy': np.mean([r['accuracy'] for r in fold_results]),
        'accuracy_std': np.std([r['accuracy'] for r in fold_results]),
        'precision': np.mean([r['precision'] for r in fold_results]),
        'precision_std': np.std([r['precision'] for r in fold_results]),
        'recall': np.mean([r['recall'] for r in fold_results]),
        'recall_std': np.std([r['recall'] for r in fold_results]),
        'f1': np.mean([r['f1'] for r in fold_results]),
        'f1_std': np.std([r['f1'] for r in fold_results]),
        'roc_auc': np.mean([r['roc_auc'] for r in fold_results]),
        'roc_auc_std': np.std([r['roc_auc'] for r in fold_results])
    }
    
    # Overall confusion matrix
    overall_cm = confusion_matrix(all_labels, all_predictions)
    
    print(f"\n{'='*60}")
    print("Cross-Validation Results (Mean ± Std)")
    print(f"{'='*60}")
    print(f"Accuracy:  {aggregate_metrics['accuracy']:.4f} ± {aggregate_metrics['accuracy_std']:.4f}")
    print(f"Precision: {aggregate_metrics['precision']:.4f} ± {aggregate_metrics['precision_std']:.4f}")
    print(f"Recall:    {aggregate_metrics['recall']:.4f} ± {aggregate_metrics['recall_std']:.4f}")
    print(f"F1 Score:  {aggregate_metrics['f1']:.4f} ± {aggregate_metrics['f1_std']:.4f}")
    print(f"ROC AUC:   {aggregate_metrics['roc_auc']:.4f} ± {aggregate_metrics['roc_auc_std']:.4f}")
    print(f"\nOverall Confusion Matrix:")
    print(overall_cm)
    
    return {
        'fold_results': fold_results,
        'aggregate_metrics': aggregate_metrics,
        'overall_confusion_matrix': overall_cm,
        'all_labels': np.array(all_labels),
        'all_predictions': np.array(all_predictions),
        'all_probabilities': np.array(all_probabilities),
        'all_subject_ids': all_subject_ids
    }


def train_final_model(
    model_class,
    model_kwargs: Dict,
    dataset,
    device: torch.device,
    pretrained_state: Optional[Dict] = None,
    num_epochs: int = 100,
    batch_size: int = 4,
    learning_rate: float = 1e-4
) -> Tuple[nn.Module, Dict]:
    """
    Train final model on all data (for deployment/analysis).
    
    Returns:
        Trained model and training history
    """
    print("\nTraining final model on all data...")
    
    # Create full data loader
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )
    
    # Initialize model
    model = model_class(**model_kwargs)
    
    if pretrained_state is not None:
        model_state = model.state_dict()
        for key in pretrained_state:
            if key in model_state and 'classifier' not in key:
                if model_state[key].shape == pretrained_state[key].shape:
                    model_state[key] = pretrained_state[key]
        model.load_state_dict(model_state)
    
    model = model.to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4
    )
    
    criterion = nn.CrossEntropyLoss()
    
    train_losses = []
    train_accuracies = []
    
    for epoch in tqdm(range(num_epochs), desc="Final Training"):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in train_loader:
            data, mask, labels, _ = batch
            data = data.to(device)
            mask = mask.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            logits = model(data, mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        train_losses.append(total_loss / len(train_loader))
        train_accuracies.append(correct / total)
    
    return model, {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies
    }

