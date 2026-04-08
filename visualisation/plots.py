# =============================================================================
# visualisation/plots.py
# Each run creates a new numbered folder inside results/:
#
#   results/
#     01/   <-- first run (all plots)
#     02/   <-- second run (all plots)
#     03/   <-- third run  (all plots)
#     ...
#
# The next run number is auto-detected by counting existing folders.
# =============================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from config.config import ARCH_COLORS, RESULTS_DIR, IMAGENET_MEAN, IMAGENET_STD

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "font.family":      "DejaVu Sans",
})


# =============================================================================
# Run folder management
# =============================================================================

def get_run_dir() -> str:
    """
    Auto-detect the next run number by counting existing numbered folders
    inside RESULTS_DIR, then create and return the new folder path.

    Example:
        results/ has 01/ and 02/ already  ->  creates and returns results/03/
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Find all existing numbered folders (01, 02, 03 ...)
    existing = [
        d for d in os.listdir(RESULTS_DIR)
        if os.path.isdir(os.path.join(RESULTS_DIR, d)) and d.isdigit()
    ]

    next_num = len(existing) + 1
    run_dir  = os.path.join(RESULTS_DIR, f"{next_num:02d}")
    os.makedirs(run_dir, exist_ok=True)

    print(f"\n  Run folder: {run_dir}")
    return run_dir


# =============================================================================
# Save helper
# =============================================================================

def _save(fig, run_dir: str, filename: str) -> str:
    """Save a figure into the current run folder."""
    path = os.path.join(run_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVE] {filename}")
    return path


def denormalise(tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std  = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return torch.clamp(tensor * std + mean, 0, 1)


# =============================================================================
# Plot functions — each takes run_dir as first argument
# =============================================================================

def plot_sample_grid(run_dir, dataloaders, class_names, n_cols=8):
    n_datasets = len(dataloaders)
    fig, axes  = plt.subplots(n_datasets, n_cols,
                               figsize=(n_cols * 2.2, n_datasets * 2.5))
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

    plt.tight_layout()
    _save(fig, run_dir, "01_sample_images.png")


def plot_training_curves(run_dir, all_histories):
    for ds_name, arch_histories in all_histories.items():
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Training Curves - {ds_name.upper()}",
                     fontsize=13, fontweight="bold")

        for arch, h in arch_histories.items():
            ep = range(1, len(h["train_loss"]) + 1)
            c  = ARCH_COLORS[arch]
            axes[0].plot(ep, h["train_loss"], "--", color=c, alpha=0.55,
                         label=f"{arch} train")
            axes[0].plot(ep, h["val_loss"],   "-",  color=c,
                         label=f"{arch} val")
            axes[1].plot(ep, h["train_acc"],  "--", color=c, alpha=0.55)
            axes[1].plot(ep, h["val_acc"],    "-",  color=c, label=arch.upper())

        for ax, title, ylabel in zip(axes, ["Loss", "Accuracy"], ["Loss", "Accuracy"]):
            ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight="bold")
            ax.legend(fontsize=8)

        plt.tight_layout()
        _save(fig, run_dir, f"02_training_curves_{ds_name}.png")


def plot_confusion_matrices(run_dir, eval_results, class_names):
    archs = list(next(iter(eval_results.values())).keys())

    for ds_name, arch_results in eval_results.items():
        cls_list = class_names[ds_name]
        fig, axes = plt.subplots(1, len(archs), figsize=(6 * len(archs), 5))
        fig.suptitle(f"Confusion Matrices - {ds_name.upper()}",
                     fontsize=13, fontweight="bold")

        for ax, arch in zip(axes, archs):
            cm      = arch_results[arch]["cm"]
            cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
            sns.heatmap(
                cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=cls_list, yticklabels=cls_list,
                ax=ax, linewidths=0.5, cbar=False, annot_kws={"size": 9}
            )
            ax.set_title(arch.upper(), fontsize=11, fontweight="bold")
            ax.set_xlabel("Predicted", fontsize=9)
            ax.set_ylabel("True", fontsize=9)
            ax.tick_params(axis="x", rotation=45, labelsize=8)
            ax.tick_params(axis="y", rotation=0,  labelsize=8)

        plt.tight_layout()
        _save(fig, run_dir, f"03_confusion_matrices_{ds_name}.png")


def plot_metric_comparison(run_dir, results_df):
    metric_map = {
        "Accuracy":  "Accuracy",
        "Precision": "Precision",
        "Recall":    "Recall",
        "F1-Score":  "F1-Score",
    }
    ds_labels = sorted(results_df["Dataset"].unique())
    archs     = sorted(results_df["Architecture"].unique())
    x         = np.arange(len(ds_labels))
    w         = 0.25

    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    fig.suptitle("Model Comparison Across Datasets - All Metrics",
                 fontsize=13, fontweight="bold")

    for ax, (label, col) in zip(axes, metric_map.items()):
        for i, arch in enumerate(archs):
            vals = [
                results_df.loc[
                    (results_df["Dataset"] == ds) &
                    (results_df["Architecture"] == arch), col
                ].values[0]
                for ds in ds_labels
            ]
            color = list(ARCH_COLORS.values())[i % len(ARCH_COLORS)]
            bars  = ax.bar(x + (i - 1) * w, vals, width=w,
                           label=arch, color=color, alpha=0.85, edgecolor="white")
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7, rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(ds_labels, fontsize=9)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel(label)
        ax.set_title(label, fontweight="bold")
        ax.legend(fontsize=8)

    plt.tight_layout()
    _save(fig, run_dir, "04_metric_comparison.png")


def plot_radar_chart(run_dir, eval_results):
    categories  = ["Accuracy", "Precision", "Recall", "F1-Score"]
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    N      = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, axes = plt.subplots(
        1, len(eval_results),
        figsize=(6 * len(eval_results), 6),
        subplot_kw=dict(polar=True)
    )
    fig.suptitle("Radar Chart - Model Performance per Dataset",
                 fontsize=13, fontweight="bold")

    for ax, (ds_name, arch_results) in zip(axes, eval_results.items()):
        ax.set_title(ds_name.upper(), fontsize=11, fontweight="bold", pad=15)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7)

        for arch, result in arch_results.items():
            m    = result["metrics"]
            vals = [m[k] for k in metric_keys] + [m[metric_keys[0]]]
            c    = ARCH_COLORS.get(arch, "#999")
            ax.plot(angles, vals, "-o", color=c, linewidth=2, label=arch.upper())
            ax.fill(angles, vals, color=c, alpha=0.10)

        ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=8)

    plt.tight_layout()
    _save(fig, run_dir, "05_radar_chart.png")


def plot_f1_heatmap(run_dir, results_df):
    pivot = results_df.pivot(index="Architecture",
                              columns="Dataset",
                              values="F1-Score")

    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 2.5), 4))
    sns.heatmap(
        pivot, annot=True, fmt=".4f", cmap="YlGnBu",
        linewidths=0.5, linecolor="white", vmin=0, vmax=1,
        annot_kws={"size": 12, "weight": "bold"}, ax=ax
    )
    ax.set_title("F1-Score Heatmap: Architecture x Dataset",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Dataset", fontsize=10)
    ax.set_ylabel("Architecture", fontsize=10)

    plt.tight_layout()
    _save(fig, run_dir, "06_f1_heatmap.png")


def plot_per_class_f1(run_dir, eval_results, class_names):
    from sklearn.metrics import f1_score

    for ds_name, arch_results in eval_results.items():
        cls_list   = class_names[ds_name]
        n_cls      = len(cls_list)
        archs      = list(arch_results.keys())
        x          = np.arange(n_cls)
        w          = 0.25

        fig, ax = plt.subplots(figsize=(max(8, n_cls * 1.5), 5))
        fig.suptitle(f"Per-Class F1-Score - {ds_name.upper()}",
                     fontsize=13, fontweight="bold")

        for i, arch in enumerate(archs):
            y_true     = arch_results[arch]["y_true"]
            y_pred     = arch_results[arch]["y_pred"]
            per_cls_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
            c = ARCH_COLORS.get(arch, "#999")
            ax.bar(x + (i - 1) * w, per_cls_f1, width=w,
                   label=arch.upper(), color=c, alpha=0.85, edgecolor="white")

        ax.set_xticks(x)
        ax.set_xticklabels(cls_list, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("F1-Score")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        _save(fig, run_dir, f"07_per_class_f1_{ds_name}.png")


# =============================================================================
# Master function
# =============================================================================

def generate_all_plots(dataloaders, class_names, all_histories,
                        eval_results, results_df):
    """
    Creates a new numbered run folder and saves all plots inside it.
    Each call to main.py produces a new folder: 01/, 02/, 03/ ...
    """
    run_dir = get_run_dir()

    # Save results CSV into the run folder too
    csv_path = os.path.join(run_dir, "results_summary.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"  [SAVE] results_summary.csv")

    print("  Generating plots...")
    plot_sample_grid(run_dir, dataloaders, class_names)
    plot_training_curves(run_dir, all_histories)
    plot_confusion_matrices(run_dir, eval_results, class_names)
    plot_metric_comparison(run_dir, results_df)
    plot_radar_chart(run_dir, eval_results)
    plot_f1_heatmap(run_dir, results_df)
    plot_per_class_f1(run_dir, eval_results, class_names)

    # Final summary
    all_files = os.listdir(run_dir)
    print(f"\n  Run complete: {len(all_files)} files saved to {run_dir}/")
    print(f"  Total runs so far: {len([d for d in os.listdir(RESULTS_DIR) if d.isdigit()])}")