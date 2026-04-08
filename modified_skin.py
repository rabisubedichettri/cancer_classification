# =============================================================================
# modified_skin.py
# COM748 - Skin Dataset Retraining with Improvements
#
# Runs ONLY on the skin dataset with:
#   - Class weights to fix severe imbalance (nv=67%, df=1.1%)
#   - 50 epochs by default (skin needs more than breast/lung)
#   - Lower LR option for fine-tuning
#
# Does NOT modify any existing files.
#
# USAGE
# -----
#   Full retrain from ImageNet weights:
#       python modified_skin.py
#
#   Fine-tune from existing checkpoint:
#       python modified_skin.py --finetune
#
#   Custom epochs:
#       python modified_skin.py --epochs 30
#
#   Single architecture:
#       python modified_skin.py --archs resnet50
#
#   Fine-tune single arch:
#       python modified_skin.py --finetune --archs resnet50
# =============================================================================

import os
import sys
import copy
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config     import (
    DATASET_ROOTS, CHECKPOINT_DIR, RESULTS_DIR,
    ARCHITECTURES, LEARNING_RATE, WEIGHT_DECAY,
    PATIENCE, IMAGENET_MEAN, IMAGENET_STD
)
from utils.seed        import set_seed
from utils.logger      import get_logger
from data.dataset      import build_dataloaders
from models.cnn_models import build_model
from evaluation.metrics import evaluate_model, build_results_dataframe, print_summary_table
from visualisation.plots import generate_all_plots

logger = get_logger()

# =============================================================================
# Skin-specific settings
# =============================================================================

DS_NAME = "skin"

# Modified checkpoints saved separately — original checkpoints untouched
MODIFIED_CKPT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "modified_checkpoints"
)

# Class weights — order matches ImageFolder alphabetical sort:
# akiec, bcc, bkl, df, mel, nv, vasc
# nv gets 0.5 (majority), df gets 4.0 (rarest)
SKIN_CLASS_WEIGHTS = [2.0, 1.5, 1.2, 4.0, 2.5, 0.5, 3.5]

SKIN_EPOCHS     = 50      # default epochs for skin
SKIN_LR         = 1e-4    # normal training LR
SKIN_FINETUNE_LR = 1e-5   # fine-tune LR (lr / 10)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Skin dataset improved training — COM748",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python modified_skin.py                          # full retrain\n"
            "  python modified_skin.py --finetune               # fine-tune\n"
            "  python modified_skin.py --epochs 30              # custom epochs\n"
            "  python modified_skin.py --archs resnet50         # one model only\n"
            "  python modified_skin.py --finetune --archs resnet50\n"
        )
    )
    parser.add_argument(
        "--finetune", action="store_true",
        help="Load best checkpoint and continue training with lr/10"
    )
    parser.add_argument(
        "--epochs", type=int, default=SKIN_EPOCHS,
        help=f"Number of epochs (default: {SKIN_EPOCHS})"
    )
    parser.add_argument(
        "--archs", nargs="+",
        default=ARCHITECTURES,
        choices=ARCHITECTURES,
        help="Architectures to train (default: all three)"
    )
    return parser.parse_args()



# =============================================================================
# Save training curve as JPG into modified_checkpoints/<arch>/
# =============================================================================

def save_training_curve(history: dict, arch: str, arch_ckpt_dir: str):
    """Save loss + accuracy curves as JPG in the model checkpoint folder."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    n = len(history["train_loss"])

    # Not enough data to plot
    if n == 0:
        logger.info(f"  [SKIP] No training history to plot for {arch}")
        return None

    # Always use integer epoch numbers on x-axis
    epochs = list(range(1, n + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Skin Training Curves - {arch.upper()} (Modified) | {n} epochs",
                 fontsize=13, fontweight="bold")

    # Loss
    axes[0].plot(epochs, history["train_loss"], "--", color="#E63946",
                 alpha=0.6, label="Train loss", marker="o" if n <= 10 else None,
                 markersize=4)
    axes[0].plot(epochs, history["val_loss"],   "-",  color="#E63946",
                 label="Val loss", marker="o" if n <= 10 else None, markersize=4)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss", fontweight="bold")
    axes[0].set_xticks(epochs if n <= 20 else range(1, n+1, max(1, n//10)))
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)

    # Best val loss annotation
    best_vl_ep = history["val_loss"].index(min(history["val_loss"])) + 1
    axes[0].axvline(x=best_vl_ep, color="gray", linestyle=":", alpha=0.6)
    axes[0].annotate(f"best ep {best_vl_ep}",
                     xy=(best_vl_ep, min(history["val_loss"])),
                     fontsize=8, color="gray",
                     xytext=(5, 5), textcoords="offset points")

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], "--", color="#2196F3",
                 alpha=0.6, label="Train acc", marker="o" if n <= 10 else None,
                 markersize=4)
    axes[1].plot(epochs, history["val_acc"],   "-",  color="#2196F3",
                 label="Val acc", marker="o" if n <= 10 else None, markersize=4)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy", fontweight="bold")
    axes[1].set_ylim(0, 1)
    axes[1].set_xticks(epochs if n <= 20 else range(1, n+1, max(1, n//10)))
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)

    # Best val acc annotation
    best_va_ep = history["val_acc"].index(max(history["val_acc"])) + 1
    axes[1].axvline(x=best_va_ep, color="gray", linestyle=":", alpha=0.6)
    axes[1].annotate(f"best ep {best_va_ep}\n{max(history['val_acc']):.4f}",
                     xy=(best_va_ep, max(history["val_acc"])),
                     fontsize=8, color="gray",
                     xytext=(5, -20), textcoords="offset points")

    # Stats box
    stats = (f"Epochs: {n}  |  "
             f"Best val acc: {max(history['val_acc']):.4f}  |  "
             f"Final train acc: {history['train_acc'][-1]:.4f}")
    fig.text(0.5, -0.02, stats, ha="center", fontsize=9, color="gray")

    plt.tight_layout()
    save_path = os.path.join(arch_ckpt_dir, "training_curve.jpg")
    fig.savefig(save_path, dpi=150, bbox_inches="tight", format="jpeg")
    plt.close(fig)
    return save_path


# =============================================================================
# Training loop with class weights
# =============================================================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += out.max(1)[1].eq(labels).sum().item()
        total      += labels.size(0)
    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out  = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.item() * imgs.size(0)
            correct    += out.max(1)[1].eq(labels).sum().item()
            total      += labels.size(0)
    return total_loss / total, correct / total


def train_skin_model(model, train_loader, val_loader, arch,
                     num_epochs, finetune, device):
    # modified_checkpoints/<arch>/skin_best.pth
    arch_ckpt_dir = os.path.join(MODIFIED_CKPT_DIR, arch)
    os.makedirs(arch_ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(arch_ckpt_dir, f"{DS_NAME}_best.pth")

    # ── Fine-tune: find the best available checkpoint ────────────────────────
    #    Priority: modified_checkpoints/<arch>/ -> checkpoints/ -> scratch
    if finetune:
        original_ckpt  = os.path.join(CHECKPOINT_DIR, f"{DS_NAME}_{arch}_best.pth")
        modified_ckpt  = ckpt_path   # modified_checkpoints/<arch>/skin_best.pth

        if os.path.exists(modified_ckpt):
            load_from  = modified_ckpt
            src_label  = "modified_checkpoints"
        elif os.path.exists(original_ckpt):
            load_from  = original_ckpt
            src_label  = "checkpoints (original)"
        else:
            load_from  = None

        if load_from is None:
            logger.info(f"  [WARN] No checkpoint found in modified_checkpoints/ or checkpoints/")
            logger.info(f"         Starting from scratch instead.")
            finetune = False
        else:
            logger.info(f"  [FINETUNE] Loading from {src_label}:")
            logger.info(f"             {load_from}")
            model.load_state_dict(torch.load(load_from, map_location=device))

    lr = SKIN_FINETUNE_LR if finetune else SKIN_LR

    # ── Class-weighted loss ────────────────────────────────────────────────────
    weights   = torch.tensor(SKIN_CLASS_WEIGHTS, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-7
    )

    # ── Baseline val acc for fine-tune ────────────────────────────────────────
    if finetune:
        _, baseline_acc = validate(model, val_loader, criterion, device)
        best_val_acc    = baseline_acc
        logger.info(f"  [FINETUNE] Baseline val acc: {baseline_acc:.4f}")
    else:
        best_val_acc = 0.0

    best_weights   = copy.deepcopy(model.state_dict())
    patience_count = 0
    history        = {"train_loss": [], "val_loss": [],
                      "train_acc":  [], "val_acc":  []}
    mode = "FINE-TUNE" if finetune else "TRAINING"

    logger.info("=" * 60)
    logger.info(f"  {mode} — {arch.upper()} on SKIN")
    logger.info(f"  LR={lr}  Epochs={num_epochs}  Patience={PATIENCE}")
    logger.info(f"  Class weights: akiec=2.0 bcc=1.5 bkl=1.2 df=4.0"
                f" mel=2.5 nv=0.5 vasc=3.5")
    logger.info("=" * 60)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        tl, ta = train_epoch(model, train_loader, criterion, optimizer, device)
        vl, va = validate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)

        improved = va > best_val_acc
        flag     = "  [+]" if improved else ""

        logger.info(
            f"  Ep {epoch:02d}/{num_epochs} | "
            f"Train loss={tl:.4f} acc={ta:.4f} | "
            f"Val   loss={vl:.4f} acc={va:.4f} | "
            f"{time.time()-t0:.1f}s{flag}"
        )

        if improved:
            best_val_acc   = va
            best_weights   = copy.deepcopy(model.state_dict())
            patience_count = 0
            torch.save(best_weights, ckpt_path)
            logger.info(f"  [SAVE] Checkpoint -> {ckpt_path}")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                logger.info(
                    f"  Early stop at epoch {epoch} "
                    f"(best val acc: {best_val_acc:.4f})"
                )
                break

    model.load_state_dict(best_weights)

    if finetune:
        diff = best_val_acc - baseline_acc
        sign = "+" if diff >= 0 else ""
        logger.info(
            f"  Fine-tune done: {baseline_acc:.4f} -> "
            f"{best_val_acc:.4f} ({sign}{diff:.4f})"
        )
    else:
        logger.info(f"  Best val acc: {best_val_acc:.4f}")

    # Save training curve JPG into modified_checkpoints/<arch>/
    curve_path = save_training_curve(history, arch, arch_ckpt_dir)
    logger.info(f"  [SAVE] Training curve -> {curve_path}")

    return model, history, best_val_acc


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("\n" + "=" * 60)
    logger.info("  modified_skin.py — Skin Improved Training")
    logger.info("  COM748 | Krishna Kumar Patel | 20079229")
    logger.info(f"  Device     : {device}")
    if device.type == "cuda":
        logger.info(f"  GPU        : {torch.cuda.get_device_name(0)}")
    logger.info(f"  Mode       : {'FINE-TUNE' if args.finetune else 'FULL TRAINING'}")
    logger.info(f"  Epochs     : {args.epochs}")
    logger.info(f"  Archs      : {args.archs}")
    logger.info(f"  LR         : {SKIN_FINETUNE_LR if args.finetune else SKIN_LR}")
    logger.info(f"  Weights    : {SKIN_CLASS_WEIGHTS}")
    logger.info("=" * 60)

    # ── Load skin data ─────────────────────────────────────────────────────────
    root = DATASET_ROOTS[DS_NAME]
    if not os.path.exists(root) or len(os.listdir(root)) == 0:
        logger.error(f"  [ERR] Skin dataset not found: {root}")
        logger.error("        Run fix_datasets.py first.")
        sys.exit(1)

    tr, vl, te, cls = build_dataloaders(DS_NAME, root)
    dataloaders = {"skin": {"train": tr, "val": vl, "test": te}}
    class_names = {"skin": cls}
    n_cls       = len(cls)

    logger.info(
        f"  Skin: {n_cls} classes | "
        f"Train={len(tr.dataset)} Val={len(vl.dataset)} Test={len(te.dataset)}"
    )
    logger.info(f"  Classes: {cls}")

    # Show where checkpoints will be saved
    logger.info(f"  Saving checkpoints to:")
    for arch in args.archs:
        p = os.path.join(MODIFIED_CKPT_DIR, arch, f"{DS_NAME}_best.pth")
        logger.info(f"    {p}")

    # ── Train each architecture ────────────────────────────────────────────────
    all_results   = {"skin": {}}
    all_histories = {"skin": {}}

    for arch in args.archs:
        model = build_model(arch, num_classes=n_cls)
        trained, history, _ = train_skin_model(
            model, tr, vl, arch,
            num_epochs=args.epochs,
            finetune=args.finetune,
            device=device
        )
        all_results["skin"][arch]   = {"model": trained}
        all_histories["skin"][arch] = history
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Evaluate ───────────────────────────────────────────────────────────────
    logger.info("\n" + "-" * 60)
    logger.info("  Evaluation on skin test set")
    logger.info("-" * 60)

    eval_results = {"skin": {}}
    for arch in args.archs:
        model  = all_results["skin"][arch]["model"]
        result = evaluate_model(model, te, cls)
        eval_results["skin"][arch] = result
        m = result["metrics"]
        logger.info(
            f"  {arch.upper():15s} | "
            f"Acc={m['accuracy']:.4f}  P={m['precision']:.4f}  "
            f"R={m['recall']:.4f}  F1={m['f1']:.4f}"
        )

    results_df = build_results_dataframe(eval_results)
    print_summary_table(results_df)

    csv_path = os.path.join(RESULTS_DIR, "skin_improved_results.csv")
    results_df.to_csv(csv_path, index=False)
    logger.info(f"  [OK] Results saved: {csv_path}")

    # ── Visualisations ─────────────────────────────────────────────────────────
    logger.info("\n" + "-" * 60)
    logger.info("  Generating visualisations")
    logger.info("-" * 60)
    # Monkey-patch plot_sample_grid to handle single-dataset (squeeze=False fix)
    import visualisation.plots as _plots
    import matplotlib.pyplot as _plt

    _orig_sample_grid = _plots.plot_sample_grid
    def _fixed_sample_grid(run_dir, dataloaders, class_names, n_cols=8):
        n_datasets = len(dataloaders)
        fig, axes  = _plt.subplots(n_datasets, n_cols,
                                    figsize=(n_cols * 2.2, n_datasets * 2.5),
                                    squeeze=False)
        from visualisation.plots import denormalise, _save
        import torch
        fig.suptitle("Sample Images from Each Dataset",
                     fontsize=15, fontweight="bold", y=1.01)
        for row, (ds_name, loaders) in enumerate(dataloaders.items()):
            imgs, labels = next(iter(loaders["train"]))
            for col in range(min(n_cols, len(imgs))):
                ax  = axes[row][col]
                img = denormalise(imgs[col]).permute(1, 2, 0).numpy()
                ax.imshow(img)
                ax.set_title(class_names[ds_name][labels[col]], fontsize=7)
                ax.axis("off")
            axes[row][0].set_ylabel(ds_name.upper(), fontsize=11,
                                    fontweight="bold", rotation=90, labelpad=12)
        _plt.tight_layout()
        _save(fig, run_dir, "01_sample_images.png")

    _plots.plot_sample_grid = _fixed_sample_grid
    generate_all_plots(dataloaders, class_names, all_histories, eval_results, results_df)
    _plots.plot_sample_grid = _orig_sample_grid  # restore original

    logger.info("\n" + "=" * 60)
    logger.info("  [OK] modified_skin.py complete!")
    logger.info(f"  Results     -> {RESULTS_DIR}/")
    logger.info(f"  Checkpoints -> {MODIFIED_CKPT_DIR}/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()