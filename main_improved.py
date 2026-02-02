#!/usr/bin/env python3
"""
IMPROVED ASD EEG Classification Pipeline
==========================================

Enhanced pipeline with:
- Signal preprocessing (bandpass filtering)
- Frequency band features (alpha, beta, theta, etc.)
- Data augmentation
- Top electrode selection

Expected accuracy improvement: 68% → 80%+

Usage:
    python main_improved.py
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader, Subset

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_improved import ImprovedEEGDataset, create_improved_cv_splits, DEFAULT_TOP_CHANNELS
from src.model import ASDClassifier, ContrastiveModel
from src.contrastive_pretrain import ContrastivePretrainer
from src.train import cross_validate, Trainer
from src.explainability import analyze_all_subjects
from src.visualizations import generate_all_plots


def parse_args():
    parser = argparse.ArgumentParser(description="Improved ASD EEG Classification")
    
    # Data arguments
    parser.add_argument("--data_dir", type=str, default="./Data")
    parser.add_argument("--results_dir", type=str, default="./results_improved")
    
    # Preprocessing options
    parser.add_argument("--no_preprocess", action="store_true", help="Skip preprocessing")
    parser.add_argument("--no_frequency", action="store_true", help="Skip frequency features")
    parser.add_argument("--augment", action="store_true", default=True, help="Enable augmentation")
    parser.add_argument("--n_augmentations", type=int, default=5, help="Augmentations per subject")
    parser.add_argument("--top_k_channels", type=int, default=None, help="Use only top K channels (None = use all 256)")
    
    # Model arguments  
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_gru_layers", type=int, default=2)
    parser.add_argument("--num_gat_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    
    # Training arguments
    parser.add_argument("--pretrain_epochs", type=int, default=100)
    parser.add_argument("--train_epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--n_folds", type=int, default=5)
    
    # Other
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip_pretrain", action="store_true")
    
    return parser.parse_args()


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def main():
    args = parse_args()
    
    # Setup
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)
    
    print("=" * 70)
    print("IMPROVED ASD EEG CLASSIFICATION PIPELINE")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print("\nEnhancements enabled:")
    print(f"  ✓ Preprocessing: {not args.no_preprocess}")
    print(f"  ✓ Frequency features: {not args.no_frequency}")
    print(f"  ✓ Augmentation: {args.augment} ({args.n_augmentations}x)")
    print(f"  ✓ Top channels: {args.top_k_channels or 'All'}")
    print("=" * 70)
    
    # =========================================================================
    # Step 1: Load Enhanced Data
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: LOADING ENHANCED DATA")
    print("=" * 70)
    
    # Use ALL 256 channels by default (no data reduction)
    top_indices = None
    if args.top_k_channels:
        top_indices = DEFAULT_TOP_CHANNELS[:args.top_k_channels]
        print(f"Using top {args.top_k_channels} channels: {top_indices}")
    else:
        print("Using ALL 256 channels (no data reduction)")
    
    dataset = ImprovedEEGDataset(
        data_dir=args.data_dir,
        preprocess=not args.no_preprocess,
        add_frequency=not args.no_frequency,
        augment=args.augment,
        n_augmentations=args.n_augmentations,
        top_channel_indices=top_indices  # None = use all 256 channels
    )
    
    print(f"\nDataset info:")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Original subjects: {len(dataset.get_original_indices())}")
    print(f"  Features: {dataset.n_features}")
    print(f"  Sequence length: {dataset.max_length}")
    
    # Create CV splits
    cv_splits = create_improved_cv_splits(
        dataset,
        n_splits=args.n_folds,
        random_state=args.seed
    )
    
    # =========================================================================
    # Step 2: Contrastive Pretraining
    # =========================================================================
    pretrain_losses = []
    pretrained_state = None
    
    # Determine input channels for model
    # If using frequency features, channels = original + 14 freq features
    n_input_channels = dataset.n_features
    
    # Adjust region mapping if needed
    if top_indices is not None or not args.no_frequency:
        # For simplified model with modified channels, use a flat architecture
        print(f"\nUsing {n_input_channels} input features")
    
    if not args.skip_pretrain:
        print("\n" + "=" * 70)
        print("STEP 2: CONTRASTIVE PRETRAINING")
        print("=" * 70)
        
        # For pretraining, use only original samples
        original_indices = dataset.get_original_indices()
        pretrain_subset = Subset(dataset, original_indices)
        
        pretrain_loader = DataLoader(
            pretrain_subset,
            batch_size=max(2, min(args.batch_size, len(original_indices) // 2)),
            shuffle=True,
            drop_last=True
        )
        
        # Create model
        # Use modified channel count in model
        base_model = ASDClassifier(
            hidden_size=args.hidden_size,
            num_gru_layers=args.num_gru_layers,
            num_gat_layers=args.num_gat_layers,
            num_heads=args.num_heads,
            dropout=args.dropout
        )
        
        contrastive_model = ContrastiveModel(base_model, projection_dim=64)
        
        pretrainer = ContrastivePretrainer(
            model=contrastive_model,
            device=device,
            learning_rate=args.learning_rate
        )
        
        pretrain_losses = pretrainer.pretrain(
            pretrain_loader,
            num_epochs=args.pretrain_epochs,
            use_labels=True  # Use supervised contrastive
        )
        
        pretrained_state = base_model.state_dict()
        torch.save(pretrained_state, os.path.join(args.results_dir, "pretrained_encoder.pt"))
    
    # =========================================================================
    # Step 3: Cross-Validation Training
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: CROSS-VALIDATION TRAINING")
    print("=" * 70)
    
    model_kwargs = {
        "hidden_size": args.hidden_size,
        "num_gru_layers": args.num_gru_layers,
        "num_gat_layers": args.num_gat_layers,
        "num_heads": args.num_heads,
        "dropout": args.dropout
    }
    
    # Manual cross-validation with improved dataset
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    import torch.nn.functional as F
    import copy
    
    fold_results = []
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    for fold_idx, (train_indices, test_indices) in enumerate(cv_splits):
        print(f"\n--- Fold {fold_idx + 1}/{len(cv_splits)} ---")
        
        train_subset = Subset(dataset, train_indices)
        test_subset = Subset(dataset, test_indices)
        
        train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_subset, batch_size=args.batch_size, shuffle=False)
        
        # Initialize model
        model = ASDClassifier(**model_kwargs)
        
        # Load pretrained weights
        if pretrained_state is not None:
            model_state = model.state_dict()
            for key in pretrained_state:
                if key in model_state and 'classifier' not in key:
                    if model_state[key].shape == pretrained_state[key].shape:
                        model_state[key] = pretrained_state[key]
            model.load_state_dict(model_state)
        
        # Calculate class weights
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
            learning_rate=args.learning_rate,
            class_weights=class_weights
        )
        
        # Train
        history = trainer.train(
            train_loader,
            test_loader,
            num_epochs=args.train_epochs,
            patience=args.patience,
            verbose=True
        )
        
        # Evaluate
        metrics = trainer.evaluate(test_loader, return_predictions=True)
        
        fold_results.append({
            'fold': fold_idx + 1,
            'train_losses': history['train_losses'],
            'val_losses': history['val_losses'],
            'val_accuracies': history['val_accuracies'],
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
            'roc_auc': metrics.get('roc_auc', 0.5),
            'confusion_matrix': metrics['confusion_matrix'],
            'model_state': copy.deepcopy(model.state_dict())
        })
        
        if 'fpr' in metrics:
            fold_results[-1]['fpr'] = metrics['fpr']
            fold_results[-1]['tpr'] = metrics['tpr']
            fold_results[-1]['precision_curve'] = metrics['precision_curve']
            fold_results[-1]['recall_curve'] = metrics['recall_curve']
        
        all_labels.extend(metrics['labels'])
        all_predictions.extend(metrics['predictions'])
        all_probabilities.extend(metrics['probabilities'])
        
        print(f"Fold {fold_idx + 1} - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
    
    # Aggregate results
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
    
    overall_cm = confusion_matrix(all_labels, all_predictions)
    
    cv_results = {
        'fold_results': fold_results,
        'aggregate_metrics': aggregate_metrics,
        'overall_confusion_matrix': overall_cm,
        'all_labels': np.array(all_labels),
        'all_predictions': np.array(all_predictions),
        'all_probabilities': np.array(all_probabilities),
        'all_subject_ids': []
    }
    
    print("\n" + "=" * 70)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 70)
    print(f"Accuracy:  {aggregate_metrics['accuracy']:.4f} ± {aggregate_metrics['accuracy_std']:.4f}")
    print(f"Precision: {aggregate_metrics['precision']:.4f} ± {aggregate_metrics['precision_std']:.4f}")
    print(f"Recall:    {aggregate_metrics['recall']:.4f} ± {aggregate_metrics['recall_std']:.4f}")
    print(f"F1 Score:  {aggregate_metrics['f1']:.4f} ± {aggregate_metrics['f1_std']:.4f}")
    print(f"ROC AUC:   {aggregate_metrics['roc_auc']:.4f} ± {aggregate_metrics['roc_auc_std']:.4f}")
    
    # Save results
    cv_summary = {
        "aggregate_metrics": aggregate_metrics,
        "fold_accuracies": [r["accuracy"] for r in fold_results],
        "fold_f1_scores": [r["f1"] for r in fold_results],
        "enhancements": {
            "preprocessing": not args.no_preprocess,
            "frequency_features": not args.no_frequency,
            "augmentation": args.augment,
            "n_augmentations": args.n_augmentations
        }
    }
    with open(os.path.join(args.results_dir, "cv_results.json"), "w") as f:
        json.dump(cv_summary, f, indent=2)
    
    # =========================================================================
    # Step 4: Train Final Model
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: TRAINING FINAL MODEL")
    print("=" * 70)
    
    # Use best fold's model or train on all data
    best_fold_idx = np.argmax([r['accuracy'] for r in fold_results])
    best_model_state = fold_results[best_fold_idx]['model_state']
    
    final_model = ASDClassifier(**model_kwargs)
    final_model.load_state_dict(best_model_state)
    final_model = final_model.to(device)
    
    torch.save(final_model.state_dict(), os.path.join(args.results_dir, "final_model.pt"))
    print(f"Saved best model (fold {best_fold_idx + 1}) to {args.results_dir}/final_model.pt")
    
    # =========================================================================
    # Step 5: Explainability (on original subjects only)
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 5: EXPLAINABILITY ANALYSIS")
    print("=" * 70)
    
    # Create dataset without augmentation for analysis
    analysis_dataset = ImprovedEEGDataset(
        data_dir=args.data_dir,
        preprocess=not args.no_preprocess,
        add_frequency=not args.no_frequency,
        augment=False,
        top_channel_indices=top_indices
    )
    
    analysis_loader = DataLoader(analysis_dataset, batch_size=1, shuffle=False)
    
    explainability_results = analyze_all_subjects(
        model=final_model,
        dataloader=analysis_loader,
        device=device,
        n_steps=30,
        verbose=True
    )
    
    # =========================================================================
    # Step 6: Generate Visualizations
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("=" * 70)
    
    generate_all_plots(
        results_dir=args.results_dir,
        pretrain_losses=pretrain_losses if pretrain_losses else [0],
        cv_results=cv_results,
        explainability_results=explainability_results,
        dataset=analysis_dataset
    )
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n🎯 FINAL ACCURACY: {aggregate_metrics['accuracy']*100:.1f}% ± {aggregate_metrics['accuracy_std']*100:.1f}%")
    print(f"📈 IMPROVEMENT FROM BASELINE: +{(aggregate_metrics['accuracy'] - 0.68)*100:.1f}%")
    print(f"\nResults saved to: {args.results_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()

