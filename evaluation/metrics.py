# =============================================================================
# evaluation/metrics.py
# Evaluation utilities — computes all classification metrics on the test set
# =============================================================================

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
from utils.logger import get_logger

logger = get_logger()


def evaluate_model(model, test_loader, class_names: list, device=None) -> dict:
    """
    Runs inference on test_loader and returns a results dict containing:
      - metrics:  accuracy, precision, recall, f1 (macro averaged)
      - cm:       confusion matrix (numpy array)
      - report:   sklearn classification_report string
      - y_true:   ground-truth labels (list)
      - y_pred:   predicted labels (list)
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs    = imgs.to(device)
            outputs = model(imgs)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    avg = "macro"
    metrics = {
        "accuracy":  accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, average=avg, zero_division=0),
        "recall":    recall_score(all_labels, all_preds, average=avg, zero_division=0),
        "f1":        f1_score(all_labels, all_preds, average=avg, zero_division=0),
    }

    return {
        "metrics": metrics,
        "cm":      confusion_matrix(all_labels, all_preds),
        "report":  classification_report(all_labels, all_preds,
                                         target_names=class_names, zero_division=0),
        "y_true":  all_labels,
        "y_pred":  all_preds,
    }


def build_results_dataframe(eval_results: dict) -> pd.DataFrame:
    """
    Converts the nested eval_results dict into a flat DataFrame.

    Args:
        eval_results: {dataset_name: {arch: {metrics: {...}, ...}}}

    Returns:
        DataFrame with columns: Dataset, Architecture, Accuracy, Precision, Recall, F1-Score
    """
    rows = []
    for ds_name, arch_results in eval_results.items():
        for arch, result in arch_results.items():
            m = result["metrics"]
            rows.append({
                "Dataset":      ds_name.upper(),
                "Architecture": arch.upper(),
                "Accuracy":     round(m["accuracy"],  4),
                "Precision":    round(m["precision"], 4),
                "Recall":       round(m["recall"],    4),
                "F1-Score":     round(m["f1"],        4),
            })
    return pd.DataFrame(rows)


def print_summary_table(df: pd.DataFrame):
    """Prints a formatted summary table to console/log."""
    logger.info("\n" + "=" * 70)
    logger.info("  RESULTS SUMMARY")
    logger.info("=" * 70)
    logger.info("\n" + df.to_string(index=False))

    logger.info("\n📌 Best model per dataset (F1-Score):")
    best = df.loc[df.groupby("Dataset")["F1-Score"].idxmax()]
    logger.info("\n" + best[["Dataset", "Architecture", "F1-Score", "Accuracy"]].to_string(index=False))
