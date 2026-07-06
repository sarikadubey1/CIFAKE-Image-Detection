"""
train.py
End-to-end training entry point for the CIFAKE custom CNN (or a chosen
transfer-learning backbone). Handles callbacks, mixed precision, logging,
history plotting, and best-checkpoint saving.

USAGE
-----
    python train.py --model custom_cnn
    python train.py --model mobilenetv2 --epochs 20 --batch_size 32
"""

import os
import sys
import json
import argparse
import datetime

import tensorflow as tf

import config
from utils.data_loader import set_global_seed, get_datasets
from utils.visualization import plot_training_history
from models.cnn_model import build_custom_cnn, compile_model as compile_cnn
from models.transfer_models import build_transfer_model, compile_model as compile_transfer


def maybe_enable_mixed_precision():
    if not config.USE_MIXED_PRECISION:
        return
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("[INFO] Mixed precision enabled (mixed_float16).")
    else:
        print("[INFO] No GPU detected; skipping mixed precision.")


def build_callbacks(model_name: str):
    checkpoint_path = os.path.join(config.SAVED_MODELS_DIR, f"{model_name}_best.h5")
    log_dir = os.path.join(
        config.TENSORBOARD_DIR, f"{model_name}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_auc", mode="max",
            save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE, min_lr=config.MIN_LR, verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1),
        tf.keras.callbacks.CSVLogger(
            os.path.join(config.LOGS_DIR, f"{model_name}_history.csv")
        ),
    ]
    return callbacks, checkpoint_path


def train(model_name: str, epochs: int, batch_size: int, learning_rate: float):
    set_global_seed(config.SEED)
    maybe_enable_mixed_precision()

    print(f"[INFO] Loading datasets for '{model_name}' (batch_size={batch_size}) ...")
    train_ds, val_ds, test_ds = get_datasets(batch_size=batch_size, augment=True)

    if model_name == "custom_cnn":
        model = build_custom_cnn()
        model = compile_cnn(model, learning_rate=learning_rate)
    elif model_name in config.TRANSFER_MODELS:
        model = build_transfer_model(model_name)
        model = compile_transfer(model, learning_rate=learning_rate)
    else:
        raise ValueError(f"Unknown model '{model_name}'. Choose 'custom_cnn' or one of "
                          f"{config.TRANSFER_MODELS}")

    model.summary()
    callbacks, checkpoint_path = build_callbacks(model_name)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    plot_training_history(history, model_name=model_name)

    print(f"\n[INFO] Evaluating '{model_name}' on the held-out test set ...")
    test_results = model.evaluate(test_ds, return_dict=True, verbose=1)
    print(f"[TEST RESULTS] {json.dumps(test_results, indent=2)}")

    results_path = os.path.join(config.RESULTS_DIR, f"{model_name}_test_results.json")
    with open(results_path, "w") as f:
        json.dump(test_results, f, indent=2)
    print(f"[SAVED] {results_path}")

    # Also save a copy as the canonical "best_model.h5" if this run beats
    # whatever is currently recorded as best (based on AUC).
    best_meta_path = os.path.join(config.SAVED_MODELS_DIR, "best_model_meta.json")
    current_best_auc = -1.0
    if os.path.exists(best_meta_path):
        with open(best_meta_path) as f:
            current_best_auc = json.load(f).get("auc", -1.0)

    if test_results.get("auc", -1.0) >= current_best_auc:
        model.save(config.DEFAULT_MODEL_PATH)
        with open(best_meta_path, "w") as f:
            json.dump({"model_name": model_name, **test_results}, f, indent=2)
        print(f"[INFO] New best model saved to {config.DEFAULT_MODEL_PATH}")

    return model, history, test_results


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CIFAKE real-vs-fake classifier.")
    parser.add_argument("--model", type=str, default="custom_cnn",
                         choices=["custom_cnn"] + config.TRANSFER_MODELS)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.model, args.epochs, args.batch_size, args.lr)
