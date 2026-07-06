# CIFAKE: Explainable AI-Based Detection of AI-Generated Synthetic Images

A complete deep-learning pipeline for classifying images as **REAL** (from CIFAR-10)
or **FAKE** (Stable-Diffusion-generated), built on the CIFAKE dataset
(Bird & Lotfi, 2024, IEEE Access). Includes data pipeline, custom CNN,
transfer-learning model comparison, hyperparameter tuning, Grad-CAM
explainability, and a Flask web app.

> **Note on this codebase:** every script here is complete and runnable, but
> was written and syntax-verified without access to the actual dataset or a
> GPU. You will need to download CIFAKE (see below) and train locally / on
> Colab / on a cloud GPU to get real metrics — no numbers in this repo are
> placeholders pretending to be results.

---

## 1. Project Structure

```
cifake_project/
├── config.py                  # single source of truth for all settings
├── requirements.txt
├── README.md
├── data/
│   └── download_dataset.py    # Kaggle downloader + manual instructions
├── utils/
│   ├── data_loader.py         # tf.data pipeline: load/normalize/augment
│   └── visualization.py       # EDA + metric plotting functions
├── models/
│   ├── cnn_model.py           # custom CNN (paper-inspired architecture)
│   └── transfer_models.py     # MobileNetV2 / EfficientNetB0 / ResNet50 / DenseNet121
├── gradcam/
│   └── gradcam.py             # Grad-CAM implementation (Selvaraju et al. 2017)
├── eda.py                     # exploratory data analysis
├── train.py                   # training entry point (any model)
├── evaluate.py                # full metrics suite + plots
├── predict.py                 # single/batch inference + Grad-CAM export
├── model_comparison.py        # trains & compares all 5 architectures
├── hyperparameter_tuning.py   # KerasTuner Hyperband search
├── app/
│   ├── app.py                 # Flask server
│   ├── templates/index.html
│   └── static/{style.css, script.js}
├── saved_models/              # trained .h5 checkpoints land here
└── results/plots/             # all generated figures land here
```

---

## 2. Installation

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 3. Getting the Dataset

CIFAKE is not bundled in this repo (120k images, ~100MB+). Two options:

**Option A — Kaggle API (recommended)**
```bash
pip install kaggle
# Place kaggle.json (from Kaggle Account -> Create New API Token) at ~/.kaggle/kaggle.json
python data/download_dataset.py
```

**Option B — Manual**
1. Download from https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
2. Unzip and arrange into:
```
data/cifake/train/REAL/*.jpg
data/cifake/train/FAKE/*.jpg
data/cifake/test/REAL/*.jpg
data/cifake/test/FAKE/*.jpg
```

Running `download_dataset.py` without credentials will print these exact
instructions again.

---

## 4. Usage

### Exploratory Data Analysis
```bash
python eda.py
```
Generates class-distribution charts, sample grids, and pixel/color
histograms under `results/plots/`.

### Train the custom CNN
```bash
python train.py --model custom_cnn --epochs 50 --batch_size 64
```

### Train a transfer-learning backbone
```bash
python train.py --model mobilenetv2 --epochs 20
# choices: mobilenetv2, efficientnetb0, resnet50, densenet121
```

### Compare all 5 architectures
```bash
python model_comparison.py --epochs 15
```
Produces `results/model_comparison.csv` and a comparison bar chart.

### Hyperparameter tuning
```bash
python hyperparameter_tuning.py --max_trials 20 --epochs 15
```

### Evaluate a trained model
```bash
python evaluate.py --model_path saved_models/best_model.h5
```
Outputs accuracy, precision, recall, F1, ROC-AUC, confusion matrix,
sensitivity/specificity/FPR/FNR, misclassified samples, and confidence
distribution — all saved to `results/`.

### Run inference on new images
```bash
python predict.py --image path/to/photo.jpg
python predict.py --image_dir path/to/folder/
```
Returns JSON with prediction, probability, confidence, and a saved
Grad-CAM overlay.

### Launch the web app
```bash
cd app
python app.py
# visit http://localhost:5000
```
Requires a trained model at `saved_models/best_model.h5` (created
automatically by `train.py` when a run beats the previous best AUC).

---

## 5. Architecture Notes

The custom CNN's default topology (`config.CNN_CONV_FILTERS = [32, 32]`,
`config.CNN_DENSE_UNITS = [64]`) mirrors the best-performing network found
in the original paper's 36-model hyperparameter sweep (2 conv layers × 32
filters → 1 dense layer × 64 units, ~92.98% reported test accuracy), with
BatchNorm/Dropout/L2 added for more robust regularization in production.

Grad-CAM targets the layer named `conv2d_last` in the custom CNN (set via
`config.GRADCAM_LAST_CONV_LAYER`), or is auto-detected as the last 4D
feature map in transfer-learning models.

---

## 6. Reproducibility

All scripts call `set_global_seed(config.SEED)` (default seed = 1, matching
the original paper) and enable `tf.config.experimental.enable_op_determinism()`.

---

## 7. Limitations & Future Work

- 32×32 resolution limits how much fine-grained artifact detail is
  available; higher-resolution synthetic datasets would let CNNs exploit
  more diffusion-artifact detail.
- Transfer-learning backbones expect much larger inputs than 32×32; this
  repo upsamples via a `Resizing` layer, which is a reasonable but imperfect
  workaround — a dedicated small-image architecture search is a good next step.
- Grad-CAM highlights *where* the network is looking but not precisely
  *which* artifact type (texture, lighting, frequency-domain) it is keying
  on; combining Grad-CAM with Fourier-domain analysis (as in related
  literature) would sharpen interpretability further.
- The dataset reflects Stable Diffusion 1.4-era artifacts specifically;
  periodic re-training against newer generators is necessary as
  generative models improve.

---

## 8. Citation

If you use the CIFAKE dataset, please cite:

Bird, J.J., & Lotfi, A. (2024). CIFAKE: Image Classification and Explainable
Identification of AI-Generated Synthetic Images. *IEEE Access*, 12, 15642–15650.
https://doi.org/10.1109/ACCESS.2024.3356122
