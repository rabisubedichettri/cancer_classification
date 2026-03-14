# =============================================================================
# training/trainer.py
# Full training loop with early stopping, LR scheduling, and checkpointing
# =============================================================================

import os
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config.config import (
    NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    PATIENCE, CHECKPOINT_DIR
)
from utils.logger import get_logger

logger = get_logger()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        _, preds    = outputs.max(1)
        correct    += preds.eq(labels).sum().item()
        total      += labels.size(0)

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss    = criterion(outputs, labels)

            total_loss += loss.item() * imgs.size(0)
            _, preds    = outputs.max(1)
            correct    += preds.eq(labels).sum().item()
            total      += labels.size(0)

    return total_loss / total, correct / total


def train_model(
    model:        nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    arch:         str,
    ds_name:      str,
    num_epochs:   int = NUM_EPOCHS,
) -> tuple:
    """
    Full training loop with:
      - Adam optimiser + cosine annealing LR scheduler
      - Early stopping (patience defined in config)
      - Best-model checkpointing

    Returns:
        (trained_model, history_dict, best_val_accuracy)
    """
    device    = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    best_val_acc   = 0.0
    best_weights   = copy.deepcopy(model.state_dict())
    patience_count = 0
    history        = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    logger.info("=" * 60)
    logger.info(f"  Training  {arch.upper()}  on  {ds_name.upper()}")
    logger.info("=" * 60)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        logger.info(
            f"  Epoch {epoch:02d}/{num_epochs} | "
            f"Train  loss={train_loss:.4f}  acc={train_acc:.4f} | "
            f"Val    loss={val_loss:.4f}  acc={val_acc:.4f} | "
            f"{time.time()-t0:.1f}s"
        )

        # ── Checkpoint best model ──
        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            best_weights   = copy.deepcopy(model.state_dict())
            patience_count = 0
            ckpt = os.path.join(CHECKPOINT_DIR, f"{ds_name}_{arch}_best.pth")
            torch.save(best_weights, ckpt)
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                logger.info(f"  ⏹  Early stopping at epoch {epoch}  (best val acc: {best_val_acc:.4f})")
                break

    model.load_state_dict(best_weights)
    logger.info(f"  ✅ Best val acc: {best_val_acc:.4f}")
    return model, history, best_val_acc
