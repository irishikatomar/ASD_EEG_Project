# ASD EEG Classification Pipeline

A research-grade deep learning pipeline for **Autism Spectrum Disorder (ASD) screening** using raw EEG signals with comprehensive explainability.

## 🧠 Overview

This project implements an end-to-end deep learning pipeline that:
- Processes **raw 256-channel EEG signals** without handcrafted features
- Uses **region-wise temporal encoders** (GRU) for each brain region
- Applies **Graph Attention Networks** to learn inter-region connectivity
- Employs **contrastive self-supervised pretraining** for robust representations
- Provides **multi-level explainability** (Integrated Gradients, attention visualization)

## 📁 Project Structure

```
ASD_EEG_Project/
├── Data/                          # EEG CSV files
│   ├── AU*.csv                    # ASD subjects
│   └── HC*.csv                    # Healthy controls
├── src/                           # Source code modules
│   ├── __init__.py
│   ├── data_loader.py             # Data loading and preprocessing
│   ├── region_mapping.py          # Brain region channel mapping
│   ├── model.py                   # Neural network architecture
│   ├── contrastive_pretrain.py    # Self-supervised pretraining
│   ├── train.py                   # Cross-validation training
│   ├── explainability.py          # Integrated Gradients & attention
│   └── visualizations.py          # All plotting functions
├── results/                       # Output directory (generated)
├── main.py                        # Main entry point
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🧬 Brain Region Mapping

The 256 EEG channels are mapped to 5 anatomical brain regions:

| Region | Channels | Description |
|--------|----------|-------------|
| **Frontal** | E1 - E51 | Executive function, decision making |
| **Temporal** | E52 - E102 | Language, memory processing |
| **Central** | E103 - E153 | Motor and sensory integration |
| **Parietal** | E154 - E204 | Spatial processing, attention |
| **Occipital** | E205 - E256 | Visual processing |

## 🏗️ Model Architecture

```
Raw EEG (time × 256 channels)
         │
         ▼
┌─────────────────────────────────────────────┐
│     Region-wise Temporal Encoders (GRU)      │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐        │
│  │ Frontal │ │Temporal │ │ Central │ ...    │
│  └────┬────┘ └────┬────┘ └────┬────┘        │
└───────┼──────────┼──────────┼───────────────┘
        │          │          │
        ▼          ▼          ▼
┌─────────────────────────────────────────────┐
│        Graph Attention Network (GAT)         │
│    Learn inter-region brain connectivity     │
└─────────────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────┐
│          Classification Head                 │
│            ASD vs HC                         │
└─────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd "/Users/alice/Major Project/ASD_EEG_Project"
pip install -r requirements.txt
```

### 2. Prepare Data

Place your EEG CSV files in the `Data/` directory:
- Files named `AU*.csv` → ASD subjects (label = 1)
- Files named `HC*.csv` → Healthy controls (label = 0)

Each CSV should have columns: `time, E1, E2, ..., E256`

### 3. Run the Full Pipeline

```bash
python main.py
```

This will automatically:
- Load all EEG subjects from `./Data/`
- Run contrastive pretraining (50 epochs)
- Perform 5-fold cross-validation
- Generate explainability analysis
- Save all results and plots to `./results/`

### 4. View Results

All outputs are saved to `./results/`:

| File | Description |
|------|-------------|
| `config.json` | Run configuration |
| `cv_results.json` | Cross-validation metrics |
| `top_channels.json` | Most important EEG channels |
| `pretrained_encoder.pt` | Pretrained model weights |
| `final_model.pt` | Final trained model |
| `*.png` | All visualization plots |

### 5. Quick Test Run (Optional)

For a quick test with minimal training:

```bash
python main.py --skip_pretrain --train_epochs 10 --n_folds 3
```

## ⚙️ Configuration Options

```bash
python main.py --help
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | `./Data` | Directory with EEG CSVs |
| `--results_dir` | `./results` | Output directory |
| `--hidden_size` | 128 | GRU/GAT hidden dimension |
| `--num_gru_layers` | 2 | GRU layers per region |
| `--num_gat_layers` | 2 | Graph attention layers |
| `--num_heads` | 4 | Attention heads |
| `--dropout` | 0.3 | Dropout rate |
| `--pretrain_epochs` | 50 | Contrastive pretraining epochs |
| `--train_epochs` | 100 | Max fine-tuning epochs |
| `--n_folds` | 5 | Cross-validation folds |
| `--batch_size` | 4 | Training batch size |
| `--skip_pretrain` | False | Skip contrastive pretraining |
| `--device` | auto | Device (auto/cpu/cuda/mps) |

## 📊 Generated Visualizations

The pipeline generates comprehensive visualizations:

1. **Pretraining loss curve** - Contrastive learning progress
2. **Fine-tuning curves** - Train/val loss and accuracy
3. **PCA embeddings** - Subject representations in 2D
4. **t-SNE embeddings** - Non-linear subject clustering
5. **Similarity heatmap** - Inter-subject similarity matrix
6. **Attention heatmap** - Brain region connectivity
7. **Attention graph** - Network visualization
8. **Integrated Gradients** - Input attribution heatmap
9. **Region saliency** - Temporal attention per region
10. **Channel importance** - Top 20 discriminative channels
11. **Confusion matrix** - Classification performance
12. **ROC curves** - Per-fold receiver operating curves
13. **Precision-Recall** - Per-fold PR curves
14. **Mean waveforms** - ASD vs HC by region

## 🔬 Explainability Features

### Integrated Gradients
Computes attribution scores for each time-point and channel, showing which parts of the EEG signal contribute most to the classification.

### Graph Attention Visualization
Shows learned connectivity patterns between brain regions, revealing which region interactions are important for ASD detection.

### Channel Importance Ranking
Identifies the most discriminative EEG channels, mapped back to brain regions.

### Temporal Attention
Shows which time segments are most relevant for each brain region.

## 📈 Example Results

After running the pipeline, you'll see output like:

```
============================================================
Cross-Validation Results (Mean ± Std)
============================================================
Accuracy:  0.8125 ± 0.0884
Precision: 0.8333 ± 0.1179
Recall:    0.7500 ± 0.1250
F1 Score:  0.7778 ± 0.0907
ROC AUC:   0.8438 ± 0.0735
```

## 🔬 Minimal Electrode Study

Find the **minimum number of electrodes** needed for accurate ASD detection:

```bash
python electrode_study.py
```

This will:
- Test with 5, 10, 20, 50, 100, 256 electrodes
- Find optimal minimal configuration
- Generate accuracy vs electrodes plot
- Create brain maps showing electrode locations

### Top Electrodes for ASD Detection

| Rank | Electrode | Brain Region |
|------|-----------|--------------|
| 1 | E182 | Parietal |
| 2 | E90 | Temporal |
| 3 | E82 | Temporal |
| 4 | E160 | Parietal |
| 5 | E154 | Parietal |

### Train with Minimal Electrodes

```bash
# Use only top 10 electrodes
python main_improved.py --top_k_channels 10

# Use only top 5 electrodes
python main_improved.py --top_k_channels 5
```

## 🔧 Advanced Usage

### Using a Pretrained Model

```python
from src.model import ASDClassifier
import torch

# Load model
model = ASDClassifier(hidden_size=128)
model.load_state_dict(torch.load("results/final_model.pt"))
model.eval()

# Run inference
# data shape: (batch, time, 256)
logits = model(data, mask=None)
predictions = torch.argmax(logits, dim=-1)
```

### Custom Analysis

```python
from src.explainability import IntegratedGradients

ig = IntegratedGradients(model, device)
attributions = ig.get_channel_importance(data, mask, target_class=1)

print("Top channels:", attributions['channel_scores'].argsort()[-10:][::-1])
```

## 📝 Data Format

Each CSV file should have:
- First column: `time` (timestamp)
- Columns 2-257: `E1` to `E256` (EEG channels)

Example:
```csv
time,E1,E2,E3,...,E256
0.0,0.123,-0.456,0.789,...,0.321
0.004,0.124,-0.455,0.790,...,0.320
...
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is for research purposes. Please cite appropriately if used in academic work.

## 📧 Contact

For questions or issues, please open a GitHub issue.

---

Built with ❤️ for neuroscience research

