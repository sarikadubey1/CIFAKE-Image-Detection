"""
evaluate.py
Loads a trained model and produces the full evaluation suite:
accuracy, precision, recall, F1, ROC/AUC, PR curve, confusion matrix,
sensitivity/specificity/FPR/FNR, classification report, misclassified
sample visualization, and confidence distribution.

USAGE
-----
    python evaluate.py --model_path saved_models/best_model.h5
"""

import os
import json
import argparse

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

import config
from utils.data_loader import get_datasets, set_global_seed
from utils.visualization import (
    plot_confusion_matrix, plot_roc_curve, plot_precision_recall_curve,
    plot_confidence_distribution, compute_extended_metrics, save_metrics_table,
    _savefig,
)


def get_predictions(model, dataset):
    y_true, y_scores = [], []
    for batch_x, batch_y in dataset:
        preds = model.predict(batch_x, verbose=0).flatten()
        y_scores.extend(preds.tolist())
        y_true.extend(batch_y.numpy().flatten().tolist())
    y_true = np.array(y_true).astype(int)
    y_scores = np.array(y_scores)
    y_pred = (y_scores >= 0.5).astype(int)
    return y_true, y_scores, y_pred


def plot_misclassified_samples(model, dataset, n=16, model_name="model"):
    """Grabs the first n misclassified images encountered and plots them."""
    mis_images, mis_true, mis_pred, mis_conf = [], [], [], []

    for batch_x, batch_y in dataset:
        preds = model.predict(batch_x, verbose=0).flatten()
        pred_labels = (preds >= 0.5).astype(int)
        true_labels = batch_y.numpy().flatten().astype(int)

        wrong_idx = np.where(pred_labels != true_labels)[0]
        for idx in wrong_idx:
            mis_images.append(batch_x[idx].numpy())
            mis_true.append(true_labels[idx])
            mis_pred.append(pred_labels[idx])
            mis_conf.append(preds[idx])
            if len(mis_images) >= n:
                break
        if len(mis_images) >= n:
            break

    if not mis_images:
        print("[INFO] No misclassified samples found (or dataset too small).")
        return None

    n_cols = 4
    n_rows = int(np.ceil(len(mis_images) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.5))
    axes = np.array(axes).flatten()

    for ax, img, true_l, pred_l, conf in zip(axes, mis_images, mis_true, mis_pred, mis_conf):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(
            f"True: {config.CLASS_NAMES[true_l]}\nPred: {config.CLASS_NAMES[pred_l]} "
            f"({conf:.2f})", fontsize=8, color="red",
        )
        ax.axis("off")
    for ax in axes[len(mis_images):]:
        ax.axis("off")

    fig.suptitle(f"{model_name} - Misclassified Samples")
    fig.tight_layout()
    _savefig(fig, f"{model_name}_misclassified.png")
    return fig


def evaluate_model(model_path: str, model_name: str = None):
    set_global_seed(config.SEED)
    model_name = model_name or os.path.splitext(os.path.basename(model_path))[0]

    print(f"[INFO] Loading model from {model_path}")
    model = tf.keras.models.load_model(model_path)

    _, _, test_ds = get_datasets(augment=False)

    print("[INFO] Running inference on test set ...")
    y_true, y_scores, y_pred = get_predictions(model, test_ds)

    fig_cm, cm = plot_confusion_matrix(y_true, y_pred, model_name)
    fig_roc, roc_auc = plot_roc_curve(y_true, y_scores, model_name)
    fig_pr = plot_precision_recall_curve(y_true, y_scores, model_name)
    fig_conf = plot_confidence_distribution(y_scores, model_name)
    fig_mis = plot_misclassified_samples(model, test_ds, n=16, model_name=model_name)

    extended = compute_extended_metrics(y_true, y_pred)
    extended["roc_auc"] = roc_auc
    extended["confusion_matrix"] = cm.tolist()

    summary = {
        "model_name": model_name,
        "accuracy": float((y_true == y_pred).mean()),
        "precision": extended["classification_report"]["REAL"]["precision"],
        "recall": extended["classification_report"]["REAL"]["recall"],
        "f1_score": extended["classification_report"]["REAL"]["f1-score"],
        "roc_auc": roc_auc,
        "sensitivity": extended["sensitivity_recall"],
        "specificity": extended["specificity"],
        "false_positive_rate": extended["false_positive_rate"],
        "false_negative_rate": extended["false_negative_rate"],
    }

    print(json.dumps(summary, indent=2))
    save_metrics_table(summary, filename=f"{model_name}_metrics_summary.csv")

    full_report_path = os.path.join(config.RESULTS_DIR, f"{model_name}_full_report.json")
    with open(full_report_path, "w") as f:
        json.dump(extended, f, indent=2)
    print(f"[SAVED] {full_report_path}")

    return summary, extended


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained CIFAKE model.")
    parser.add_argument("--model_path", type=str, default=config.DEFAULT_MODEL_PATH)
    parser.add_argument("--model_name", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(args.model_path, args.model_name)
