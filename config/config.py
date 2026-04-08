# =============================================================================
# config/config.py
# Central configuration for all hyperparameters, paths, and dataset settings
# COM748 – Precision Cancer Image Classification
# =============================================================================

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(BASE_DIR, "datasets")
CHECKPOINT_DIR  = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")
LOG_DIR         = os.path.join(BASE_DIR, "logs")

for d in [DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Kaggle Dataset Slugs ─────────────────────────────────────────────────────
KAGGLE_DATASETS = {
    "breast": "ambarish/breakhis",
    "skin":   "kmader/skin-cancer-mnist-ham10000",
    "lung":   "andrewmvd/lung-and-colon-cancer-histopathological-images",
}

# Sub-folder names inside each downloaded dataset (adjust if Kaggle zip differs)
DATASET_SUBFOLDERS = {
    "breast": "BreaKHis_v1/histology_slides/breast",
    "skin":   "HAM10000_images_part_1",          # merge part_1 + part_2 in loader
    "lung":   "lung_colon_image_set/lung_image_sets",
}

DATASET_ROOTS = {
    name: os.path.join(DATA_DIR, name)
    for name in KAGGLE_DATASETS
}

DATASET_ROOTS = {
    'breast': r'D:\project\cancer_classification\datasets\breast_fixed',
    'skin':   r'D:\project\cancer_classification\datasets\skin_fixed',
    'lung':   r'D:\project\cancer_classification\datasets\lung',
}

# ─── Model / Training ─────────────────────────────────────────────────────────
ARCHITECTURES   = ["resnet50", "densenet201", "mobilenet_v2"]
IMG_SIZE        = 224
# this is for cup vdersion
# BATCH_SIZE      = 32
# NUM_EPOCHS      = 25
# this is for cuda version
BATCH_SIZE  = 16    # down from 32 — safer for 8GB with DenseNet201
NUM_EPOCHS  = 30    # increase since GPU will be fast

LEARNING_RATE   = 1e-4
WEIGHT_DECAY    = 1e-4
PATIENCE        = 6          # early stopping
SPLIT_RATIOS    = (0.70, 0.15, 0.15)
SEED            = 42

# ImageNet normalisation stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─── Colour palette for plots ─────────────────────────────────────────────────
ARCH_COLORS = {
    "resnet50":     "#E63946",
    "densenet201":  "#2196F3",
    "mobilenet_v2": "#4CAF50",
}

DATASET_COLORS = {
    "breast": "#9C27B0",
    "skin":   "#FF9800",
    "lung":   "#00BCD4",
}
