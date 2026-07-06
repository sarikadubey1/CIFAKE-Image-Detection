"""
hyperparameter_tuning.py
Hyperparameter search over the custom CNN using KerasTuner (Hyperband).

Tunes: number of conv layers, filters per layer, kernel size, dense units,
dropout rate, learning rate, and optimizer choice.

USAGE
-----
    pip install keras-tuner
    python hyperparameter_tuning.py --max_trials 20
"""

import os
import argparse

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

import config
from utils.data_loader import get_datasets, set_global_seed

try:
    import keras_tuner as kt
except ImportError:
    kt = None


def build_tunable_model(hp):
    if kt is None:
        raise ImportError("keras-tuner is not installed. Run: pip install keras-tuner")

    n_conv_layers = hp.Int("n_conv_layers", min_value=1, max_value=3, step=1)
    dropout_rate = hp.Float("dropout_rate", min_value=0.1, max_value=0.5, step=0.1)
    l2_reg = hp.Choice("l2_reg", values=[1e-5, 1e-4, 1e-3])
    n_dense_layers = hp.Int("n_dense_layers", min_value=1, max_value=2, step=1)
    learning_rate = hp.Choice("learning_rate", values=[1e-2, 1e-3, 5e-4, 1e-4])
    optimizer_name = hp.Choice("optimizer", values=["adam", "rmsprop", "sgd"])

    inputs = layers.Input(shape=config.INPUT_SHAPE)
    x = inputs
    for i in range(n_conv_layers):
        filters = hp.Choice(f"filters_{i}", values=[16, 32, 64, 128])
        kernel_size = hp.Choice(f"kernel_size_{i}", values=[3, 5])
        x = layers.Conv2D(filters, kernel_size, padding="same",
                           kernel_regularizer=regularizers.l2(l2_reg))(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        if x.shape[1] is not None and x.shape[1] >= 2:
            x = layers.MaxPooling2D(2)(x)

    x = layers.Flatten()(x)
    for j in range(n_dense_layers):
        units = hp.Choice(f"dense_units_{j}", values=[32, 64, 128, 256, 512])
        x = layers.Dense(units, kernel_regularizer=regularizers.l2(l2_reg))(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Dropout(dropout_rate)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)

    if optimizer_name == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name == "rmsprop":
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model


def run_tuning(max_trials: int, epochs: int, batch_size: int):
    if kt is None:
        print("[ERROR] keras-tuner is not installed. Run: pip install keras-tuner")
        return None

    set_global_seed(config.SEED)
    train_ds, val_ds, _ = get_datasets(batch_size=batch_size, augment=True)

    tuner = kt.Hyperband(
        build_tunable_model,
        objective=kt.Objective("val_auc", direction="max"),
        max_epochs=epochs,
        factor=3,
        directory=os.path.join(config.LOGS_DIR, "keras_tuner"),
        project_name=config.TUNER_PROJECT_NAME,
        seed=config.SEED,
    )

    stop_early = tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5)
    tuner.search(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[stop_early])

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    print("\n[BEST HYPERPARAMETERS]")
    for key, value in best_hp.values.items():
        print(f"  {key}: {value}")

    best_model = tuner.hypermodel.build(best_hp)
    history = best_model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                              callbacks=[stop_early])

    best_model_path = os.path.join(config.SAVED_MODELS_DIR, "tuned_best_model.h5")
    best_model.save(best_model_path)
    print(f"[SAVED] {best_model_path}")

    return tuner, best_hp, best_model


def parse_args():
    parser = argparse.ArgumentParser(description="Hyperparameter search for the CIFAKE CNN.")
    parser.add_argument("--max_trials", type=int, default=config.TUNER_MAX_TRIALS)
    parser.add_argument("--epochs", type=int, default=config.TUNER_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_tuning(args.max_trials, args.epochs, args.batch_size)
