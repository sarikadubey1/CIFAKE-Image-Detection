"""
config.py
Central configuration for the CIFAKE Explainable Detection project.
Every script imports from here so there is a single source of truth.
"""

import os

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DATASET_DIR = os.path.join(DATA_DIR, "cifake")          # root of unzipped dataset
TRAIN_DIR = os.path.join(DATASET_DIR, "train")           # train/REAL , train/FAKE
TEST_DIR = os.path.join(DATASET_DIR, "test")             # test/REAL , test/FAKE

SAVED_MODELS_DIR = os.path.join(PROJECT_ROOT, "saved_models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
TENSORBOARD_DIR = os.path.join(LOGS_DIR, "tensorboard")

for d in [DATA_DIR, DATASET_DIR, SAVED_MODELS_DIR, RESULTS_DIR,
          PLOTS_DIR, LOGS_DIR, TENSORBOARD_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
IMG_SIZE = (32, 32)          # native CIFAKE resolution
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_SIZE[0], IMG_SIZE[1], IMG_CHANNELS)

CLASS_NAMES = ["FAKE", "REAL"]   # index 0 = FAKE, index 1 = REAL (matches the paper)
LABEL_FAKE = 0
LABEL_REAL = 1

# Kaggle dataset slug (Bird & Lotfi, 2024)
KAGGLE_DATASET = "birdy654/cifake-real-and-ai-generated-synthetic-images"

# ---------------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------------
SEED = 1                     # matches the seed used in the original paper
BATCH_SIZE = 64
EPOCHS = 50
VALIDATION_SPLIT = 0.2       # carved out of the training set
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 8
REDUCE_LR_PATIENCE = 4
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-6

USE_MIXED_PRECISION = True   # enabled automatically if a compatible GPU is found

# Best-performing topology reported in the paper: 2 conv layers x 32 filters,
# followed by a single dense layer of 64 ReLU units.
CNN_CONV_FILTERS = [32, 32]
CNN_CONV_LAYERS = 2
CNN_DENSE_UNITS = [64]

# ---------------------------------------------------------------------------
# AUGMENTATION
# ---------------------------------------------------------------------------
AUGMENTATION_CONFIG = {
    "random_flip": "horizontal",
    "random_rotation": 0.05,     # fraction of 2*pi
    "random_zoom": 0.1,
    "random_translation": 0.1,
    "random_contrast": 0.1,
    "random_brightness": 0.1,
}

# ---------------------------------------------------------------------------
# MODEL COMPARISON (transfer learning backbones)
# ---------------------------------------------------------------------------
TRANSFER_MODELS = ["mobilenetv2", "efficientnetb0", "resnet50", "densenet121"]
TRANSFER_INPUT_SIZE = (96, 96)   # upsampled so pretrained backbones behave sensibly

# ---------------------------------------------------------------------------
# HYPERPARAMETER TUNING
# ---------------------------------------------------------------------------
TUNER_MAX_TRIALS = 20
TUNER_EXECUTIONS_PER_TRIAL = 1
TUNER_EPOCHS = 15
TUNER_PROJECT_NAME = "cifake_tuning"

# ---------------------------------------------------------------------------
# GRAD-CAM
# ---------------------------------------------------------------------------
GRADCAM_LAST_CONV_LAYER = "conv2d_last"   # name given to the final Conv2D layer
GRADCAM_ALPHA = 0.4                        # heatmap overlay opacity

# ---------------------------------------------------------------------------
# FLASK APP
# ---------------------------------------------------------------------------
FLASK_UPLOAD_FOLDER = os.path.join(PROJECT_ROOT, "app", "static", "uploads")
FLASK_MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
os.makedirs(FLASK_UPLOAD_FOLDER, exist_ok=True)

DEFAULT_MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "best_model.h5")
