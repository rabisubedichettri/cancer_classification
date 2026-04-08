# =============================================================================
# main.py
# COM748 - Precision Cancer Image Classification Using Deep Learning Models
# Student: Krishna Kumar Patel  |  No: 20079229  |  Supervisor: Nouh Sabri
#
# USAGE
# -----
#   Normal training (fresh from ImageNet weights):
#       python main.py
#
#   Fine-tune from best checkpoints (lr/10, resumes where you left off):
#       python main.py --finetune
#
#   Skip training, just evaluate + visualise:
#       python main.py --skip-train
#
#   Demo mode (synthetic data, no Kaggle needed):
#       python main.py --demo
#
#   Download from Kaggle:
#       python main.py --kaggle-key path/to/kaggle.json
#
#   Subset runs:
#       python main.py --datasets breast --archs resnet50
#       python main.py --finetune --datasets skin --epochs 10
# =============================================================================

import os
import sys
import argparse
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import (
    KAGGLE_DATASETS, DATASET_ROOTS, DATA_DIR,
    ARCHITECTURES, RESULTS_DIR, CHECKPOINT_DIR
)
from utils.seed              import set_seed
from utils.logger            import get_logger
from utils.kaggle_downloader import setup_kaggle_credentials, download_all_datasets, download_and_prepare
from data.dataset            import build_dataloaders, create_demo_dataset
from models.cnn_models       import build_model, print_model_summary
from training.trainer        import train_model
from evaluation.metrics      import evaluate_model, build_results_dataframe, print_summary_table
from visualisation.plots     import generate_all_plots

logger = get_logger()


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="COM748 Cancer Image Classification -- PyTorch Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py                             # normal training\n"
            "  python main.py --finetune                  # fine-tune from checkpoints\n"
            "  python main.py --skip-train                # eval + plots only\n"
            "  python main.py --demo                      # synthetic data\n"
            "  python main.py --finetune --epochs 10      # fine-tune 10 more epochs\n"
            "  python main.py --finetune --datasets skin  # fine-tune skin only\n"
        )
    )
    parser.add_argument(
        "--kaggle-key", type=str, default=None, metavar="PATH",
        help="Path to kaggle.json to download datasets"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Use synthetic demo data (no Kaggle needed)"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Override NUM_EPOCHS from config.py"
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=list(KAGGLE_DATASETS.keys()),
        choices=list(KAGGLE_DATASETS.keys()),
        help="Which datasets to run (default: all three)"
    )
    parser.add_argument(
        "--archs", nargs="+",
        default=ARCHITECTURES,
        choices=ARCHITECTURES,
        help="Which architectures to train (default: all three)"
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip training entirely — load checkpoints and go straight to evaluation"
    )
    parser.add_argument(
        "--finetune", action="store_true",
        help=(
            "Fine-tune from best saved checkpoints.\n"
            "Loads existing .pth weights, trains with lr/10.\n"
            "Only overwrites checkpoint if val acc improves."
        )
    )
    return parser.parse_args()


# =============================================================================
# Pipeline steps
# =============================================================================

def step_download(args):
    logger.info("\n" + "-" * 60)
    logger.info("  STEP 1 -- Dataset Acquisition")
    logger.info("-" * 60)

    if args.demo:
        logger.info("  [WARN] Demo mode: creating synthetic datasets.")
        DEMO_CLASSES = {
            "breast": ["benign", "malignant"],
            "skin":   ["mel", "nv", "bcc", "akiec", "bkl", "df", "vasc"],
            "lung":   ["lung_aca", "lung_n", "lung_scc"],
        }
        for name in args.datasets:
            create_demo_dataset(DATASET_ROOTS[name], DEMO_CLASSES[name], n_per_class=80)
        logger.info("  [OK] Demo datasets created.")

    elif args.kaggle_key:
        logger.info(f"  Using kaggle.json: {args.kaggle_key}")
        setup_kaggle_credentials(args.kaggle_key)
        roots = {k: DATASET_ROOTS[k] for k in args.datasets}
        download_all_datasets(args.datasets, roots)

    else:
        logger.info("  No download flag -- using existing datasets on disk.")


def step_load_data(args):
    logger.info("\n" + "-" * 60)
    logger.info("  STEP 2 -- Data Loading & Preprocessing")
    logger.info("-" * 60)

    dataloaders = {}
    class_names = {}

    for ds_name in args.datasets:
        root = DATASET_ROOTS[ds_name]
        if not os.path.exists(root) or len(os.listdir(root)) == 0:
            logger.error(f"  [ERR] Dataset not found: {root}")
            logger.error("        Run fix_datasets.py first, or use --demo.")
            sys.exit(1)

        tr, vl, te, cls = build_dataloaders(ds_name, root)
        dataloaders[ds_name] = {"train": tr, "val": vl, "test": te}
        class_names[ds_name] = cls
        logger.info(
            f"  [OK] {ds_name.upper():8s} | {len(cls)} classes | "
            f"Train={len(tr.dataset)}  Val={len(vl.dataset)}  Test={len(te.dataset)}"
        )

    return dataloaders, class_names


def step_train(args, dataloaders, class_names):
    logger.info("\n" + "-" * 60)
    if args.finetune:
        logger.info("  STEP 3 -- Fine-tuning from Best Checkpoints")
    else:
        logger.info("  STEP 3 -- Model Training")
    logger.info("-" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        f"  Device: {device}"
        + (f"  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )

    if args.finetune:
        logger.info("  Mode: FINE-TUNE (lr/10, starts from best checkpoint)")
    elif args.skip_train:
        logger.info("  Mode: SKIP (loading checkpoints, no training)")
    else:
        logger.info("  Mode: FULL TRAINING (from ImageNet weights)")

    all_results   = {ds: {} for ds in args.datasets}
    all_histories = {ds: {} for ds in args.datasets}

    for ds_name in args.datasets:
        n_cls     = len(class_names[ds_name])
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{ds_name}_{{arch}}_best.pth")

        for arch in args.archs:
            ckpt = os.path.join(CHECKPOINT_DIR, f"{ds_name}_{arch}_best.pth")

            # ── Skip-train: load checkpoint, no training ───────────────────────
            if args.skip_train:
                if os.path.exists(ckpt):
                    logger.info(f"  [LOAD] {ckpt}")
                    model = build_model(arch, n_cls)
                    model.load_state_dict(torch.load(ckpt, map_location=device))
                else:
                    logger.warning(f"  [WARN] Checkpoint not found: {ckpt}")
                    logger.warning(f"         Building fresh model (untrained).")
                    model = build_model(arch, n_cls)
                history = {"train_loss": [], "val_loss": [],
                           "train_acc":  [], "val_acc":  []}

            # ── Fine-tune or normal training ────────────────────────────────────
            else:
                model = build_model(arch, n_cls)
                kwargs = {}
                if args.epochs:
                    kwargs["num_epochs"] = args.epochs
                if args.finetune:
                    kwargs["finetune"] = True

                model, history, _ = train_model(
                    model,
                    dataloaders[ds_name]["train"],
                    dataloaders[ds_name]["val"],
                    arch, ds_name,
                    **kwargs
                )

            all_results[ds_name][arch]   = {"model": model}
            all_histories[ds_name][arch] = history

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return all_results, all_histories


def step_evaluate(args, all_results, dataloaders, class_names):
    logger.info("\n" + "-" * 60)
    logger.info("  STEP 4 -- Evaluation")
    logger.info("-" * 60)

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

    # Keep a master CSV in results root for quick reference
    csv_path = os.path.join(RESULTS_DIR, "results_summary_latest.csv")
    results_df.to_csv(csv_path, index=False)
    logger.info(f"  [OK] Latest results: {csv_path}")

    return eval_results, results_df


def step_visualise(dataloaders, class_names, all_histories, eval_results, results_df):
    logger.info("\n" + "-" * 60)
    logger.info("  STEP 5 -- Visualisations")
    logger.info("-" * 60)
    generate_all_plots(dataloaders, class_names, all_histories, eval_results, results_df)


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    set_seed()

    logger.info("\n" + "=" * 60)
    logger.info("  COM748 -- Cancer Image Classification Pipeline")
    logger.info("  Student: Krishna Kumar Patel  |  No: 20079229")
    logger.info(f"  Datasets     : {args.datasets}")
    logger.info(f"  Architectures: {args.archs}")
    logger.info(f"  Demo mode    : {args.demo}")
    logger.info(f"  Skip train   : {args.skip_train}")
    logger.info(f"  Fine-tune    : {args.finetune}")
    if args.epochs:
        logger.info(f"  Epochs       : {args.epochs}")
    logger.info("=" * 60)

    logger.info("\nModel parameter summary:")
    print_model_summary(num_classes=2)

    step_download(args)
    dataloaders, class_names = step_load_data(args)
    all_results, all_histories = step_train(args, dataloaders, class_names)
    eval_results, results_df = step_evaluate(
        args, all_results, dataloaders, class_names
    )
    step_visualise(dataloaders, class_names, all_histories, eval_results, results_df)

    logger.info("\n" + "=" * 60)
    logger.info("  [OK] Pipeline complete!")
    logger.info(f"  Results     -> {RESULTS_DIR}/")
    logger.info(f"  Checkpoints -> {CHECKPOINT_DIR}/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()