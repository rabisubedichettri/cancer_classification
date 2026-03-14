# =============================================================================
# main.py
# COM748 – Precision Cancer Image Classification Using Deep Learning Models
# Student: Krishna Kumar Patel  |  No: 20079229  |  Supervisor: Nouh Sabri
#
# Entry point — runs the full pipeline:
#   1. Kaggle download        (utils/kaggle_downloader.py)
#   2. Data loading           (data/dataset.py)
#   3. Preprocessing          (data/preprocessing.py)
#   4. Model building         (models/cnn_models.py)
#   5. Training               (training/trainer.py)
#   6. Evaluation             (evaluation/metrics.py)
#   7. Visualisations         (visualisation/plots.py)
# =============================================================================

import os
import sys
import argparse
import torch

# ── Make sure project root is on PYTHONPATH ──────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import (
    KAGGLE_DATASETS, DATASET_ROOTS, DATA_DIR,
    ARCHITECTURES, RESULTS_DIR, CHECKPOINT_DIR
)
from utils.seed              import set_seed
from utils.logger            import get_logger
from utils.kaggle_downloader import setup_kaggle_credentials, download_all_datasets
from data.dataset            import build_dataloaders, create_demo_dataset
from models.cnn_models       import build_model, print_model_summary
from training.trainer        import train_model
from evaluation.metrics      import evaluate_model, build_results_dataframe, print_summary_table
from visualisation.plots     import generate_all_plots

logger = get_logger()


# ─── CLI arguments ────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="COM748 Cancer Image Classification — PyTorch Pipeline"
    )
    parser.add_argument(
        "--kaggle-key", type=str, default=None,
        help="Path to kaggle.json (default: ~/.kaggle/kaggle.json)"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Use synthetic demo data instead of downloading real datasets"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override NUM_EPOCHS from config"
    )
    parser.add_argument(
        "--datasets", nargs="+", default=list(KAGGLE_DATASETS.keys()),
        choices=list(KAGGLE_DATASETS.keys()),
        help="Which datasets to run (default: all three)"
    )
    parser.add_argument(
        "--archs", nargs="+", default=ARCHITECTURES,
        choices=ARCHITECTURES,
        help="Which architectures to train (default: all three)"
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip training and load existing checkpoints for evaluation only"
    )
    return parser.parse_args()


# ─── Pipeline steps ───────────────────────────────────────────────────────────

def step_download(args):
    """Step 1 — Download datasets from Kaggle (or prepare demo data)."""
    logger.info("\n" + "━" * 60)
    logger.info("  STEP 1 — Dataset Acquisition")
    logger.info("━" * 60)

    if args.demo:
        logger.info("  ⚠️  Demo mode: creating synthetic datasets.")
        DEMO_CLASSES = {
            "breast": ["benign", "malignant"],
            "skin":   ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"],
            "lung":   ["lung_aca", "lung_n", "lung_scc"],
        }
        for name in args.datasets:
            create_demo_dataset(DATASET_ROOTS[name], DEMO_CLASSES[name], n_per_class=80)
    else:
        setup_kaggle_credentials(args.kaggle_key)
        slugs_to_download = {k: v for k, v in KAGGLE_DATASETS.items() if k in args.datasets}
        download_all_datasets(slugs_to_download, DATA_DIR)


def step_load_data(args):
    """Step 2 — Build DataLoaders."""
    logger.info("\n" + "━" * 60)
    logger.info("  STEP 2 — Data Loading & Preprocessing")
    logger.info("━" * 60)

    dataloaders = {}
    class_names = {}

    for ds_name in args.datasets:
        root = DATASET_ROOTS[ds_name]
        if not os.path.exists(root) or len(os.listdir(root)) == 0:
            logger.error(f"  ❌ Dataset path empty: {root}")
            logger.error("     Run with --demo flag or check your Kaggle download.")
            sys.exit(1)

        tr, vl, te, cls = build_dataloaders(ds_name, root)
        dataloaders[ds_name] = {"train": tr, "val": vl, "test": te}
        class_names[ds_name] = cls
        logger.info(
            f"  ✅ {ds_name.upper():8s} | {len(cls)} classes | "
            f"Train={len(tr.dataset)}  Val={len(vl.dataset)}  Test={len(te.dataset)}"
        )

    return dataloaders, class_names


def step_train(args, dataloaders, class_names, epochs_override=None):
    """Step 3 — Train all architectures on all datasets."""
    logger.info("\n" + "━" * 60)
    logger.info("  STEP 3 — Model Training")
    logger.info("━" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"  Device: {device}"
                + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

    all_results   = {ds: {} for ds in args.datasets}
    all_histories = {ds: {} for ds in args.datasets}

    for ds_name in args.datasets:
        n_cls = len(class_names[ds_name])

        for arch in args.archs:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{ds_name}_{arch}_best.pth")

            if args.skip_train and os.path.exists(ckpt_path):
                logger.info(f"  ⏭  Loading checkpoint: {ckpt_path}")
                model = build_model(arch, n_cls)
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
                history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
            else:
                model = build_model(arch, n_cls)
                num_epochs = epochs_override or None
                model, history, _ = train_model(
                    model,
                    dataloaders[ds_name]["train"],
                    dataloaders[ds_name]["val"],
                    arch, ds_name,
                    **({"num_epochs": num_epochs} if num_epochs else {})
                )

            all_results[ds_name][arch]   = {"model": model}
            all_histories[ds_name][arch] = history

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return all_results, all_histories


def step_evaluate(args, all_results, dataloaders, class_names):
    """Step 4 — Evaluate all models on test sets."""
    logger.info("\n" + "━" * 60)
    logger.info("  STEP 4 — Evaluation")
    logger.info("━" * 60)

    eval_results = {}
    for ds_name in args.datasets:
        eval_results[ds_name] = {}
        cls_list = class_names[ds_name]
        for arch in args.archs:
            model  = all_results[ds_name][arch]["model"]
            result = evaluate_model(model, dataloaders[ds_name]["test"], cls_list)
            eval_results[ds_name][arch] = result
            m = result["metrics"]
            logger.info(
                f"  {ds_name.upper():8s} | {arch.upper():15s} | "
                f"Acc={m['accuracy']:.4f}  P={m['precision']:.4f}  "
                f"R={m['recall']:.4f}  F1={m['f1']:.4f}"
            )

    results_df = build_results_dataframe(eval_results)
    print_summary_table(results_df)
    csv_path = os.path.join(RESULTS_DIR, "results_summary.csv")
    results_df.to_csv(csv_path, index=False)
    logger.info(f"\n  ✅ Results saved: {csv_path}")

    return eval_results, results_df


def step_visualise(dataloaders, class_names, all_histories, eval_results, results_df):
    """Step 5 — Generate all visualisations."""
    logger.info("\n" + "━" * 60)
    logger.info("  STEP 5 — Visualisations")
    logger.info("━" * 60)
    generate_all_plots(dataloaders, class_names, all_histories, eval_results, results_df)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_seed()

    logger.info("\n" + "=" * 60)
    logger.info("  COM748 — Cancer Image Classification Pipeline")
    logger.info("  Student: Krishna Kumar Patel  |  No: 20079229")
    logger.info(f"  Datasets   : {args.datasets}")
    logger.info(f"  Architectures: {args.archs}")
    logger.info(f"  Demo mode  : {args.demo}")
    logger.info("=" * 60)

    # ── Print model summary ──
    logger.info("\n📐 Model parameter summary:")
    print_model_summary(num_classes=2)

    # ── Run pipeline ──
    step_download(args)
    dataloaders, class_names = step_load_data(args)
    all_results, all_histories = step_train(
        args, dataloaders, class_names,
        epochs_override=args.epochs
    )
    eval_results, results_df = step_evaluate(args, all_results, dataloaders, class_names)
    step_visualise(dataloaders, class_names, all_histories, eval_results, results_df)

    logger.info("\n" + "=" * 60)
    logger.info("  ✅  Pipeline complete!")
    logger.info(f"  Results → {RESULTS_DIR}/")
    logger.info(f"  Checkpoints → {CHECKPOINT_DIR}/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
