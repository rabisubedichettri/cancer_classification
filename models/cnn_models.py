# =============================================================================
# models/cnn_models.py
# CNN model builder — ResNet50, DenseNet201, MobileNetV2
# All use ImageNet pre-trained weights + custom classification head
# =============================================================================

import torch
import torch.nn as nn
import torchvision.models as models

SUPPORTED_ARCHS = ["resnet50", "densenet201", "mobilenet_v2"]


def build_model(arch: str, num_classes: int, freeze_backbone: bool = False) -> nn.Module:
    """
    Builds a pre-trained CNN with a two-layer dropout classification head.

    Architecture:
        [Pre-trained backbone] → Dropout(0.4) → Linear(256) → ReLU
                               → Dropout(0.3) → Linear(num_classes)

    Args:
        arch:             One of 'resnet50', 'densenet201', 'mobilenet_v2'
        num_classes:      Number of output classes
        freeze_backbone:  If True, only train the classification head

    Returns:
        nn.Module placed on the appropriate device
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        in_feats = model.fc.in_features
        model.fc = _classification_head(in_feats, num_classes)

    elif arch == "densenet201":
        model = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        in_feats = model.classifier.in_features
        model.classifier = _classification_head(in_feats, num_classes)

    elif arch == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        in_feats = model.classifier[1].in_features
        model.classifier = _classification_head(in_feats, num_classes)

    else:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from: {SUPPORTED_ARCHS}")

    return model.to(device)


def _classification_head(in_features: int, num_classes: int) -> nn.Sequential:
    """Shared classification head: Dropout → FC → ReLU → Dropout → FC."""
    return nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )


def count_parameters(model: nn.Module) -> tuple:
    """Returns (total_params, trainable_params)."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_model_summary(num_classes: int = 2):
    """Prints a parameter summary table for all architectures."""
    print(f"\n{'Architecture':<20} {'Total Params':>15} {'Trainable':>15}")
    print("-" * 55)
    for arch in SUPPORTED_ARCHS:
        m = build_model(arch, num_classes)
        total, trainable = count_parameters(m)
        print(f"{arch:<20} {total:>15,} {trainable:>15,}")
        del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
