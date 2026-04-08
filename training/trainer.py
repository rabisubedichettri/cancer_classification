# =============================================================================
# training/trainer.py
# Full training loop with early stopping, LR scheduling, and checkpointing.
#
# Supports two modes:
#   Normal training  : train_model(..., finetune=False)
#   Fine-tune mode   : train_model(..., finetune=True)
#       Loads the existing best checkpoint as starting weights,
#       uses a lower learning rate (lr / 10) so it refines rather
#       than relearns, and saves improved weights only if val acc improves.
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


# =============================================================================
# Epoch helpers
# =============================================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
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


# =============================================================================
# Main training function
# =============================================================================

def train_model(
    model:        nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    arch:         str,
    ds_name:      str,
    num_epochs:   int  = NUM_EPOCHS,
    finetune:     bool = False,
) -> tuple:
    """
    Train or fine-tune a model.

    Args:
        model        : nn.Module (already on correct device)
        train_loader : training DataLoader
        val_loader   : validation DataLoader
        arch         : architecture name string
        ds_name      : dataset name string
        num_epochs   : number of epochs to run
        finetune     : if True, loads best checkpoint and trains with lr/10

    Returns:
        (trained_model, history_dict, best_val_accuracy)
    """
    device    = next(model.parameters()).device
    ckpt_path = os.path.join(CHECKPOINT_DIR, f"{ds_name}_{arch}_best.pth")

    # ── Fine-tune: load existing best weights ──────────────────────────────────
    if finetune:
        if not os.path.exists(ckpt_path):
            logger.info(f"  [WARN] No checkpoint found at {ckpt_path}")
            logger.info(f"         Starting fine-tune from scratch (normal training).")
            finetune = False
        else:
            logger.info(f"  [FINETUNE] Loading checkpoint: {ckpt_path}")
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            logger.info(f"  [FINETUNE] Using learning rate: {LEARNING_RATE / 10:.2e}  (lr / 10)")

    # ── Optimiser: lower LR for fine-tune, normal LR for fresh training ────────
    lr        = LEARNING_RATE / 10 if finetune else LEARNING_RATE
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-7
    )

    # ── If fine-tuning, get baseline val acc from current weights ──────────────
    if finetune:
        _, baseline_acc = validate(model, val_loader, criterion, device)
        best_val_acc    = baseline_acc
        logger.info(f"  [FINETUNE] Baseline val acc: {baseline_acc:.4f}")
    else:
        best_val_acc = 0.0

    best_weights   = copy.deepcopy(model.state_dict())
    patience_count = 0
    history        = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    mode_label     = "FINE-TUNE" if finetune else "TRAINING"

    logger.info("=" * 60)
    logger.info(f"  {mode_label}  {arch.upper()}  on  {ds_name.upper()}")
    logger.info("=" * 60)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Mark improvement with [+] indicator
        improved = val_acc > best_val_acc
        flag     = "  [+] improved" if improved else ""

        logger.info(
            f"  Epoch {epoch:02d}/{num_epochs} | "
            f"Train loss={train_loss:.4f}  acc={train_acc:.4f} | "
            f"Val loss={val_loss:.4f}  acc={val_acc:.4f} | "
            f"{time.time()-t0:.1f}s{flag}"
        )

        # ── Checkpoint if improved ─────────────────────────────────────────────
        if improved:
            best_val_acc   = val_acc
            best_weights   = copy.deepcopy(model.state_dict())
            patience_count = 0
            torch.save(best_weights, ckpt_path)
            logger.info(f"  [SAVE] Checkpoint saved: {ckpt_path}")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                logger.info(
                    f"  Early stopping at epoch {epoch} "
                    f"(best val acc: {best_val_acc:.4f})"
                )
                break

    model.load_state_dict(best_weights)

    if finetune:
        improvement = best_val_acc - baseline_acc
        sign        = "+" if improvement >= 0 else ""
        logger.info(
            f"  Fine-tune complete. "
            f"Val acc: {baseline_acc:.4f} -> {best_val_acc:.4f} "
            f"({sign}{improvement:.4f})"
        )
    else:
        logger.info(f"  Best val acc: {best_val_acc:.4f}")

    return model, history, best_val_acc