"""
predict.py
Inference pipeline: given one or more images, returns the predicted label
(REAL/FAKE), probability, confidence, and saves a Grad-CAM overlay.

USAGE
-----
    python predict.py --image path/to/image.jpg
    python predict.py --image_dir path/to/folder --model_path saved_models/best_model.h5
"""

import os
import glob
import json
import argparse

import cv2
import numpy as np
import tensorflow as tf

import config
from gradcam.gradcam import generate_gradcam_for_image


def load_model(model_path: str = config.DEFAULT_MODEL_PATH) -> tf.keras.Model:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No model found at {model_path}. Train one first with train.py, "
            f"or point --model_path at an existing .h5 file."
        )
    return tf.keras.models.load_model(model_path)


def predict_single_image(model, image_path: str, save_dir: str = None,
                          last_conv_layer_name: str = None) -> dict:
    result = generate_gradcam_for_image(model, image_path, last_conv_layer_name)

    output = {
        "image_path": image_path,
        "predicted_label": result["predicted_label"],
        "probability_real": round(result["probability_real"], 4),
        "confidence": round(result["confidence"], 4),
    }

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        overlay_path = os.path.join(save_dir, f"{base}_gradcam.png")
        cv2.imwrite(overlay_path, cv2.cvtColor(result["overlay"], cv2.COLOR_RGB2BGR))
        output["gradcam_path"] = overlay_path

    return output


def predict_batch(model, image_dir: str, save_dir: str = None) -> list:
    extensions = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))

    results = []
    for path in sorted(image_paths):
        try:
            results.append(predict_single_image(model, path, save_dir))
        except Exception as exc:
            results.append({"image_path": path, "error": str(exc)})
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Run CIFAKE inference on one or more images.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single image.")
    group.add_argument("--image_dir", type=str, help="Path to a folder of images.")
    parser.add_argument("--model_path", type=str, default=config.DEFAULT_MODEL_PATH)
    parser.add_argument("--save_dir", type=str, default=os.path.join(config.RESULTS_DIR, "predictions"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = load_model(args.model_path)

    if args.image:
        result = predict_single_image(model, args.image, args.save_dir)
        print(json.dumps(result, indent=2))
    else:
        results = predict_batch(model, args.image_dir, args.save_dir)
        print(json.dumps(results, indent=2))
        out_path = os.path.join(args.save_dir, "batch_predictions.json")
        os.makedirs(args.save_dir, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n[SAVED] {out_path}")
