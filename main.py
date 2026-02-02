#!/usr/bin/env python3
"""
ASD EEG Classification Pipeline
================================

Research-grade deep learning pipeline for Autism Spectrum Disorder screening
using raw EEG signals with explainability.

This script runs the complete pipeline:
1. Load and preprocess EEG data
2. Contrastive pretraining
3. Subject-wise cross-validation
4. Explainability analysis
5. Visualization generation

Usage:
    python main.py --data_dir ./Data --results_dir ./results
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from datetime import datetime
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import EEGDataset, create_subject_cv_splits
from src.model import ASDClassifier, ContrastiveModel
from src.contrastive_pretrain import pretrain_model, ContrastivePretrainer
from src.train import cross_validate, train_final_model
from src.explainability import analyze_all_subjects
from src.visualizations import generate_all_plots


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="ASD EEG Classification Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument(
        "--data_dir", type=str, default="./Data",
        help="Directory containing EEG CSV files"
    )
    parser.add_argument(
        "--results_dir", type=str, default="./results",
        help="Directory to save results and plots"
    )
    
    # Model arguments
    parser.add_argument(
        "--hidden_size", type=int, default=128,
        help="Hidden size for encoders"
    )
    parser.add_argument(
        "--num_gru_layers", type=int, default=2,
        help="Number of GRU layers per region encoder"
    )
    parser.add_argument(
        "--num_gat_layers", type=int, default=2,
        help="Number of graph attention layers"
    )
    parser.add_argument(
        "--num_heads", type=int, default=4,
        help="Number of attention heads in GAT"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.3,
        help="Dropout rate"
    )
    
    # Pretraining arguments
    parser.add_argument(
        "--pretrain_epochs", type=int, default=50,
        help="Number of contrastive pretraining epochs"
    )
    parser.add_argument(
        "--pretrain_lr", type=float, default=1e-3,
        help="Pretraining learning rate"
    )
    parser.add_argument(
        "--use_supervised_contrastive", action="store_true",
        help="Use labels in contrastive learning"
    )
    
    # Training arguments
    parser.add_argument(
        "--train_epochs", type=int, default=100,
        help="Maximum fine-tuning epochs per fold"
    )
    parser.add_argument(
        "--train_lr", type=float, default=1e-4,
        help="Fine-tuning learning rate"
    )
    parser.add_argument(
        "--batch_size", type=int, default=4,
        help="Batch size for training"
    )
    parser.add_argument(
        "--patience", type=int, default=15,
        help="Early stopping patience"
    )
    parser.add_argument(
        "--n_folds", type=int, default=5,
        help="Number of cross-validation folds"
    )
    
    # Other arguments
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--skip_pretrain", action="store_true",
        help="Skip contrastive pretraining"
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device to use (auto, cpu, cuda, mps)"
    )
    
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str) -> torch.device:
    """Get the appropriate device."""
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device_arg)


def main():
    """Main pipeline execution."""
    args = parse_args()
    
    # Setup
    set_seed(args.seed)
    device = get_device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)
    
    print("=" * 70)
    print("ASD EEG CLASSIFICATION PIPELINE")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Data directory: {args.data_dir}")
    print(f"Results directory: {args.results_dir}")
    print("=" * 70)
    
    # Save configuration
    config = vars(args)
    config['device'] = str(device)
    with open(os.path.join(args.results_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    # =========================================================================
    # Step 1: Load Data
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: LOADING DATA")
    print("=" * 70)
    
    dataset = EEGDataset(
        data_dir=args.data_dir,
        normalize=True
    )
    
    print(f"\nDataset summary:")
    print(dataset.get_subject_info().to_string())
    
    # Create cross-validation splits
    cv_splits = create_subject_cv_splits(
        dataset, 
        n_splits=args.n_folds,
        random_state=args.seed
    )
    
    # =========================================================================
    # Step 2: Contrastive Pretraining
    # =========================================================================
    pretrain_losses = []
    pretrained_state = None
    
    if not args.skip_pretrain:
        print("\n" + "=" * 70)
        print("STEP 2: CONTRASTIVE PRETRAINING")
        print("=" * 70)
        
        # Create base model for pretraining
        base_model = ASDClassifier(
            hidden_size=args.hidden_size,
            num_gru_layers=args.num_gru_layers,
            num_gat_layers=args.num_gat_layers,
            num_heads=args.num_heads,
            dropout=args.dropout
        )
        
        # Wrap with projection head
        contrastive_model = ContrastiveModel(
            base_model=base_model,
            projection_dim=64
        )
        
        # Create data loader for pretraining
        pretrain_loader = DataLoader(
            dataset,
            batch_size=max(2, args.batch_size),
            shuffle=True,
            drop_last=True
        )
        
        # Pretrain
        pretrainer = ContrastivePretrainer(
            model=contrastive_model,
            device=device,
            learning_rate=args.pretrain_lr
        )
        
        pretrain_losses = pretrainer.pretrain(
            pretrain_loader,
            num_epochs=args.pretrain_epochs,
            use_labels=args.use_supervised_contrastive
        )
        
        # Extract pretrained encoder weights
        pretrained_state = base_model.state_dict()
        
        # Save pretrained model
        torch.save(
            pretrained_state,
            os.path.join(args.results_dir, "pretrained_encoder.pt")
        )
        print(f"Saved pretrained encoder to {args.results_dir}/pretrained_encoder.pt")
    else:
        print("\n[Skipping contrastive pretraining]")
    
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
    
    cv_results = cross_validate(
        model_class=ASDClassifier,
        model_kwargs=model_kwargs,
        dataset=dataset,
        cv_splits=cv_splits,
        device=device,
        pretrained_state=pretrained_state,
        num_epochs=args.train_epochs,
        batch_size=args.batch_size,
        learning_rate=args.train_lr,
        patience=args.patience,
        verbose=True
    )
    
    # Save CV results
    cv_summary = {
        "aggregate_metrics": cv_results["aggregate_metrics"],
        "fold_accuracies": [r["accuracy"] for r in cv_results["fold_results"]],
        "fold_f1_scores": [r["f1"] for r in cv_results["fold_results"]],
        "fold_roc_aucs": [r["roc_auc"] for r in cv_results["fold_results"]]
    }
    with open(os.path.join(args.results_dir, "cv_results.json"), "w") as f:
        json.dump(cv_summary, f, indent=2)
    
    # =========================================================================
    # Step 4: Train Final Model for Explainability
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: TRAINING FINAL MODEL")
    print("=" * 70)
    
    final_model, final_history = train_final_model(
        model_class=ASDClassifier,
        model_kwargs=model_kwargs,
        dataset=dataset,
        device=device,
        pretrained_state=pretrained_state,
        num_epochs=args.train_epochs,
        batch_size=args.batch_size,
        learning_rate=args.train_lr
    )
    
    # Save final model
    torch.save(
        final_model.state_dict(),
        os.path.join(args.results_dir, "final_model.pt")
    )
    print(f"Saved final model to {args.results_dir}/final_model.pt")
    
    # =========================================================================
    # Step 5: Explainability Analysis
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 5: EXPLAINABILITY ANALYSIS")
    print("=" * 70)
    
    # Create dataloader for analysis
    analysis_loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False
    )
    
    explainability_results = analyze_all_subjects(
        model=final_model,
        dataloader=analysis_loader,
        device=device,
        n_steps=30,
        verbose=True
    )
    
    # Save top channels
    top_channels_info = [
        {"channel": c["channel"], "importance": float(c["importance"]), "region": c["region"]}
        for c in explainability_results["top_channels"]
    ]
    with open(os.path.join(args.results_dir, "top_channels.json"), "w") as f:
        json.dump(top_channels_info, f, indent=2)
    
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
        dataset=dataset
    )
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nFinal Results:")
    print(f"  Accuracy:  {cv_results['aggregate_metrics']['accuracy']:.4f} ± {cv_results['aggregate_metrics']['accuracy_std']:.4f}")
    print(f"  Precision: {cv_results['aggregate_metrics']['precision']:.4f} ± {cv_results['aggregate_metrics']['precision_std']:.4f}")
    print(f"  Recall:    {cv_results['aggregate_metrics']['recall']:.4f} ± {cv_results['aggregate_metrics']['recall_std']:.4f}")
    print(f"  F1 Score:  {cv_results['aggregate_metrics']['f1']:.4f} ± {cv_results['aggregate_metrics']['f1_std']:.4f}")
    print(f"  ROC AUC:   {cv_results['aggregate_metrics']['roc_auc']:.4f} ± {cv_results['aggregate_metrics']['roc_auc_std']:.4f}")
    print(f"\nAll results saved to: {args.results_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()

