"""
predict.py
----------
Command-line prediction script for a single image.

Usage:
    python predict.py --image sample.jpg
    python predict.py --image sample.jpg --model models/cnn_classifier.keras --show

Output:
    Prediction : Dog
    Confidence : 98.7%
"""

import argparse
import os

import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

import config
import utils


def predict(image_path, model_path=None, show=False):
    model_path = model_path or config.MODEL_SAVE_PATH

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. Train the model first with `python train.py`."
        )
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at '{image_path}'.")

    model = load_model(model_path)
    label, confidence, probs = utils.predict_single_image(model, image_path)

    print(f"Prediction : {label.capitalize()}")
    print(f"Confidence : {confidence:.1f}%")
    print("\nFull class probabilities:")
    for cls, p in zip(config.CLASS_NAMES, probs):
        print(f"  {cls.capitalize():<6}: {p * 100:5.2f}%")

    if show:
        _, img = utils.preprocess_single_image(image_path)
        plt.figure(figsize=(4, 4))
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"Prediction: {label.capitalize()}\nConfidence: {confidence:.1f}%")
        plt.tight_layout()
        plt.savefig("prediction_result.png", dpi=300, bbox_inches="tight")
        print("Prediction saved as prediction_result.png")

    return label, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the class of a single image (cat/dog/duck).")
    parser.add_argument("--image", type=str, required=True, help="Path to the image file.")
    parser.add_argument("--model", type=str, default=None, help="Path to a trained .keras model.")
    parser.add_argument("--show", action="store_true", help="Display the image with prediction overlay.")
    args = parser.parse_args()

    predict(args.image, model_path=args.model, show=args.show)
