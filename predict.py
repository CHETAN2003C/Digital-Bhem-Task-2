"""
Predict handwritten digit from a custom image or random test samples.
Usage:
    python predict.py                    # test on 10 random MNIST samples
    python predict.py --image path.png   # predict on your own image
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from PIL import Image, ImageOps
import os, sys

MODEL_PATH = "outputs/digit_cnn_model.keras"

def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at {MODEL_PATH}")
        print("  Please run train_model.py first.")
        sys.exit(1)
    return tf.keras.models.load_model(MODEL_PATH)

def preprocess_custom_image(path: str) -> np.ndarray:
    """Load any image and convert it to 28×28 grayscale ready for the model."""
    img = Image.open(path).convert("L")          # grayscale
    img = ImageOps.invert(img)                   # white digit on black bg
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img, dtype="float32") / 255.0
    return arr.reshape(1, 28, 28, 1)

def predict_random_samples(model, n=10):
    """Run inference on n random MNIST test images."""
    (_, _), (X_test, y_test) = mnist.load_data()
    X_test = X_test.astype("float32") / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1)

    indices = np.random.choice(len(X_test), n, replace=False)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle("Digit Predictions on Random MNIST Samples", fontsize=14,
                 fontweight='bold')

    for i, idx in enumerate(indices):
        img    = X_test[idx]
        true   = y_test[idx]
        probs  = model.predict(img.reshape(1, 28, 28, 1), verbose=0)[0]
        pred   = np.argmax(probs)
        conf   = probs[pred] * 100

        ax = axes[i // 5, i % 5]
        ax.imshow(img.reshape(28, 28), cmap='gray')
        color = 'green' if pred == true else 'red'
        ax.set_title(
            f"Pred: {pred}  ({conf:.1f}%)\nTrue: {true}",
            fontsize=10, color=color
        )
        ax.axis('off')

    plt.tight_layout()
    out = "outputs/predictions_random.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Prediction image saved → {out}")

def predict_custom_image(model, path: str):
    """Predict digit in a user-supplied image file."""
    img_arr = preprocess_custom_image(path)
    probs   = model.predict(img_arr, verbose=0)[0]
    pred    = int(np.argmax(probs))
    conf    = probs[pred] * 100

    print(f"\nImage      : {path}")
    print(f"Prediction : {pred}   (confidence: {conf:.2f}%)")
    print("\nProbability per digit:")
    for d, p in enumerate(probs):
        bar = "█" * int(p * 30)
        print(f"  {d}: {bar:<30} {p*100:.2f}%")

    # Save visualisation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    raw = Image.open(path).convert("L")
    ax1.imshow(raw, cmap='gray')
    ax1.set_title("Input Image", fontsize=12)
    ax1.axis('off')

    colors = ['#2ecc71' if i == pred else '#95a5a6' for i in range(10)]
    ax2.barh(range(10), probs * 100, color=colors, edgecolor='black')
    ax2.set_yticks(range(10))
    ax2.set_yticklabels([f"Digit {i}" for i in range(10)])
    ax2.set_xlabel("Confidence (%)")
    ax2.set_title(f"Predicted: {pred}  ({conf:.1f}%)", fontsize=12,
                  fontweight='bold')
    ax2.set_xlim(0, 100)
    plt.tight_layout()
    out = "outputs/prediction_custom.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualisation saved → {out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Digit Prediction Script")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a custom digit image")
    args = parser.parse_args()

    model = load_model()
    print(f"Model loaded from {MODEL_PATH}")

    if args.image:
        predict_custom_image(model, args.image)
    else:
        print("No --image provided. Running on 10 random MNIST test samples...")
        predict_random_samples(model)
