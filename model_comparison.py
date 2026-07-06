"""
model_comparison.py
Trains and compares the custom CNN against MobileNetV2, EfficientNetB0,
ResNet50, and DenseNet121, then produces a summary table + bar-chart
comparison of accuracy, loss, precision, recall, F1, AUC, and training time.

USAGE
-----
    python model_comparison.py --epochs 15
"""

import os
import time
import json
import argparse

import pandas as pd
import matplotlib.pyplot as plt

import config
from train import train
from evaluate import evaluate_model


def run_comparison(epochs: int, batch_size: int):
    all_models = ["custom_cnn"] + config.TRANSFER_MODELS
    comparison_rows = []

    for model_name in all_models:
        print(f"\n{'=' * 70}\nTRAINING: {model_name}\n{'=' * 70}")
        start = time.time()
        try:
            lr = config.LEARNING_RATE if model_name == "custom_cnn" else 1e-4
            _, _, test_results = train(model_name, epochs, batch_size, lr)
            elapsed = time.time() - start

            checkpoint_path = os.path.join(config.SAVED_MODELS_DIR, f"{model_name}_best.h5")
            summary, _ = evaluate_model(checkpoint_path, model_name)
            summary["training_time_sec"] = round(elapsed, 1)
            summary["test_loss"] = test_results.get("loss")
            comparison_rows.append(summary)

        except Exception as exc:
            print(f"[ERROR] Training '{model_name}' failed: {exc}")
            comparison_rows.append({"model_name": model_name, "error": str(exc)})

    df = pd.DataFrame(comparison_rows)
    csv_path = os.path.join(config.RESULTS_DIR, "model_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[SAVED] {csv_path}")
    print(df.to_string(index=False))

    plot_comparison_chart(df)
    return df


def plot_comparison_chart(df: pd.DataFrame):
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    available = [m for m in metrics if m in df.columns]
    if not available or "model_name" not in df.columns:
        print("[WARN] Not enough data to plot comparison chart.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(df))
    width = 0.15
    for i, metric in enumerate(available):
        ax.bar([p + i * width for p in x], df[metric].fillna(0), width, label=metric)

    ax.set_xticks([p + width * (len(available) - 1) / 2 for p in x])
    ax.set_xticklabels(df["model_name"], rotation=20)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: Custom CNN vs Transfer Learning Backbones")
    ax.legend()
    fig.tight_layout()

    path = os.path.join(config.PLOTS_DIR, "model_comparison_chart.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[SAVED] {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Compare multiple CIFAKE detection models.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_comparison(args.epochs, args.batch_size)
