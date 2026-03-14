# COM748 — Precision Cancer Image Classification
**Student:** Krishna Kumar Patel | **No:** 20079229 | **Supervisor:** Nouh Sabri

---

## Project Structure

```
cancer_classification/
│
├── main.py                        ← Entry point — runs full pipeline
│
├── config/
│   └── config.py                  ← All hyperparameters, paths, settings
│
├── data/
│   ├── preprocessing.py           ← General + dataset-specific preprocessing
│   └── dataset.py                 ← CancerDataset class + DataLoader builder
│
├── models/
│   └── cnn_models.py              ← ResNet50, DenseNet201, MobileNetV2 builder
│
├── training/
│   └── trainer.py                 ← Training loop, early stopping, checkpointing
│
├── evaluation/
│   └── metrics.py                 ← Accuracy, Precision, Recall, F1, CM
│
├── visualisation/
│   └── plots.py                   ← All 7 visualisation functions
│
├── utils/
│   ├── kaggle_downloader.py       ← Kaggle API auth + dataset download
│   ├── logger.py                  ← Console + file logging
│   └── seed.py                    ← Reproducibility seed setter
│
├── datasets/                      ← Downloaded datasets (auto-created)
├── checkpoints/                   ← Best model .pth files (auto-created)
├── results/                       ← CSV results + all PNG plots (auto-created)
├── logs/                          ← Timestamped log files (auto-created)
│
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set up Kaggle credentials
1. Go to https://www.kaggle.com/settings → **API** → **Create New Token**
2. Download `kaggle.json`
3. Either:
   - Place it at `~/.kaggle/kaggle.json`, **OR**
   - Pass it via `--kaggle-key /path/to/kaggle.json`

### 3. Run the full pipeline
```bash
# Full run — downloads data, trains, evaluates, plots
python main.py --kaggle-key /path/to/kaggle.json

# Demo mode (no Kaggle needed — synthetic images for testing)
python main.py --demo

# Custom options
python main.py --kaggle-key kaggle.json --epochs 30 --datasets breast lung
python main.py --demo --archs resnet50 mobilenet_v2
python main.py --skip-train  # Load existing checkpoints, re-evaluate only
```

---

## Datasets (Kaggle)

| Dataset | Kaggle Slug | Modality |
|---|---|---|
| Breast Histopathology | `ambarish/breakhis` | Microscopy |
| Skin Lesion (HAM10000) | `kmader/skin-cancer-mnist-ham10000` | Dermoscopy |
| Lung CT (LC25000) | `andrewmvd/lung-and-colon-cancer-histopathological-images` | CT Scan |

---

## Architecture Summary

| Model | Key Feature | Use Case |
|---|---|---|
| ResNet50 | Residual connections | Histopathology |
| DenseNet201 | Dense connectivity + feature reuse | CT Imaging |
| MobileNetV2 | Depthwise separable convolutions | Resource-constrained |

---

## Outputs

All outputs saved automatically:

| Location | Contents |
|---|---|
| `results/results_summary.csv` | All metrics in tabular form |
| `results/01_sample_images.png` | Dataset sample grid |
| `results/02_training_curves_*.png` | Loss + accuracy curves |
| `results/03_confusion_matrices_*.png` | Normalised confusion matrices |
| `results/04_metric_comparison.png` | Grouped bar chart |
| `results/05_radar_chart.png` | Spider/radar per dataset |
| `results/06_f1_heatmap.png` | F1 heatmap: arch × dataset |
| `results/07_per_class_f1_*.png` | Per-class F1 breakdown |
| `checkpoints/*_best.pth` | Best model weights per run |
| `logs/run_*.log` | Full timestamped training log |

---

## Config

Edit `config/config.py` to adjust:
- `NUM_EPOCHS`, `LEARNING_RATE`, `BATCH_SIZE`, `PATIENCE`
- `SPLIT_RATIOS` (default 70:15:15)
- `KAGGLE_DATASETS` slugs
- Colour palettes for plots
