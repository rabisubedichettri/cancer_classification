# =============================================================================
# data/dataset.py
# Custom Dataset class + DataLoader builder with class-imbalance handling
# =============================================================================

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from PIL import Image

from config.config import BATCH_SIZE, SPLIT_RATIOS, SEED
from data.preprocessing import (
    get_train_transform, get_val_test_transform, PREPROCESS_FNS
)


class CancerDataset(Dataset):
    """
    Wraps torchvision ImageFolder and applies dataset-specific preprocessing
    before the standard augmentation/normalisation transforms.
    """

    def __init__(self, root: str, dataset_name: str, transform=None):
        self.base      = ImageFolder(root)
        self.name      = dataset_name
        self.transform = transform
        self.prep_fn   = PREPROCESS_FNS.get(dataset_name, None)

        # Expose class info for external use
        self.classes      = self.base.classes
        self.class_to_idx = self.base.class_to_idx
        self.targets      = self.base.targets

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        path, label = self.base.samples[idx]
        img = Image.open(path).convert("RGB")

        if self.prep_fn:
            img = self.prep_fn(img)

        if self.transform:
            img = self.transform(img)

        return img, label


class _SubsetWithTransform(Dataset):
    """Applies a specific transform to a Subset of CancerDataset."""

    def __init__(self, subset, transform):
        self.subset    = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        # img is a PIL Image from CancerDataset (transform=None on the base)
        if self.transform:
            img = self.transform(img)
        return img, label


def build_dataloaders(
    dataset_name: str,
    root: str,
    batch_size: int = BATCH_SIZE
) -> tuple:
    """
    Builds train / val / test DataLoaders for a given cancer dataset.

    Returns:
        (train_loader, val_loader, test_loader, class_names list)
    """
    # Load full dataset without transforms so preprocessing can run on PIL images
    full_ds = CancerDataset(root, dataset_name, transform=None)
    n       = len(full_ds)
    n_train = int(n * SPLIT_RATIOS[0])
    n_val   = int(n * SPLIT_RATIOS[1])
    n_test  = n - n_train - n_val

    generator = torch.Generator().manual_seed(SEED)
    train_sub, val_sub, test_sub = random_split(
        full_ds, [n_train, n_val, n_test], generator=generator
    )

    # Weighted sampler for class imbalance in training
    train_labels  = [full_ds.targets[i] for i in train_sub.indices]
    class_counts  = np.bincount(train_labels)
    sample_weights = 1.0 / class_counts[train_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_ds = _SubsetWithTransform(train_sub, get_train_transform())
    val_ds   = _SubsetWithTransform(val_sub,   get_val_test_transform())
    test_ds  = _SubsetWithTransform(test_sub,  get_val_test_transform())

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    return train_loader, val_loader, test_loader, full_ds.classes


def create_demo_dataset(root: str, class_names: list, n_per_class: int = 80):
    """
    Creates a synthetic ImageFolder-compatible dataset for dry-run testing
    when real datasets are not yet available.
    """
    import shutil
    from PIL import Image as PILImage

    if os.path.exists(root):
        shutil.rmtree(root)

    for cls in class_names:
        cls_dir = os.path.join(root, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(n_per_class):
            arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            PILImage.fromarray(arr).save(os.path.join(cls_dir, f"{cls}_{i:04d}.png"))

    print(f"  ✅ Demo dataset: {root}  ({len(class_names)} classes × {n_per_class} imgs)")
