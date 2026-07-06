"""
eda.py
Exploratory Data Analysis for the CIFAKE dataset: class balance, sample
grids, pixel intensity distributions, color histograms, and dataset summary.

USAGE
-----
    python eda.py
"""

import os
import glob
import json
import random

import config
from utils.data_loader import get_class_distribution
from utils.visualization import plot_class_distribution, plot_sample_grid, \
    plot_pixel_and_color_distribution


def gather_image_paths(directory, cls, limit=None):
    cls_dir = os.path.join(directory, cls)
    paths = sorted(glob.glob(os.path.join(cls_dir, "*")))
    return paths[:limit] if limit else paths


def run_eda():
    random.seed(config.SEED)

    print("[INFO] Computing class distribution ...")
    train_counts = get_class_distribution(config.TRAIN_DIR)
    test_counts = get_class_distribution(config.TEST_DIR)
    plot_class_distribution(train_counts, test_counts)

    print("[INFO] Building sample grid ...")
    real_paths = gather_image_paths(config.TRAIN_DIR, "REAL", limit=8)
    fake_paths = gather_image_paths(config.TRAIN_DIR, "FAKE", limit=8)
    sample_items = [(p, "REAL") for p in real_paths] + [(p, "FAKE") for p in fake_paths]
    random.shuffle(sample_items)
    plot_sample_grid(sample_items, n_rows=4, n_cols=4, title="CIFAKE Sample Images")

    print("[INFO] Computing pixel/color distribution ...")
    real_all = gather_image_paths(config.TRAIN_DIR, "REAL")
    fake_all = gather_image_paths(config.TRAIN_DIR, "FAKE")
    plot_pixel_and_color_distribution(real_all, fake_all, n_samples=300)

    summary = {
        "train_class_distribution": train_counts,
        "test_class_distribution": test_counts,
        "total_train_images": sum(train_counts.values()),
        "total_test_images": sum(test_counts.values()),
        "image_size": config.IMG_SIZE,
        "channels": config.IMG_CHANNELS,
    }
    summary_path = os.path.join(config.RESULTS_DIR, "dataset_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"[SAVED] {summary_path}")


if __name__ == "__main__":
    run_eda()
