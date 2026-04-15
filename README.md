# Handwritten Digit Recognition using CNN
**Digital Bhem Internship — Machine Learning Task 2**

---

## 📌 Project Overview
This project builds a **Convolutional Neural Network (CNN)** to classify handwritten digits (0–9) from the famous **MNIST dataset** with high accuracy (~99%).

---

## 🗂️ Project Structure
```
handwritten_digit_recognition/
│
├── train_model.py       # Full pipeline: data → model → train → evaluate → plots
├── predict.py           # Predict on MNIST test samples or your own image
├── requirements.txt     # Python dependencies
├── README.md            # This file
│
└── outputs/             # Created after running train_model.py
    ├── digit_cnn_model.keras         # Saved trained model
    ├── best_model.keras              # Best checkpoint during training
    ├── metrics.json                  # Test accuracy & per-class stats
    ├── 01_sample_images.png          # Sample MNIST digits
    ├── 02_training_curves.png        # Accuracy & loss curves
    ├── 03_confusion_matrix.png       # Confusion matrix heatmap
    ├── 04_sample_predictions.png     # 30 random predictions
    └── 05_per_class_accuracy.png     # Per-digit accuracy bar chart
```

---

## 🧠 CNN Architecture
| Layer              | Details                        |
|--------------------|--------------------------------|
| Conv2D (32 filters)| 3×3, ReLU, BatchNorm           |
| Conv2D (32 filters)| 3×3, ReLU                      |
| MaxPooling + Dropout| 2×2, 25%                      |
| Conv2D (64 filters)| 3×3, ReLU, BatchNorm           |
| Conv2D (64 filters)| 3×3, ReLU                      |
| MaxPooling + Dropout| 2×2, 25%                      |
| Dense (256)        | ReLU, BatchNorm, Dropout 50%   |
| Dense (10)         | Softmax (output)               |

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_model.py
```
This will:
- Download MNIST automatically
- Train the CNN (~15 epochs with early stopping)
- Save model + all visualisation plots to `outputs/`

### 3. Predict digits

**On random MNIST test samples:**
```bash
python predict.py
```

**On your own image:**
```bash
python predict.py --image your_digit.png
```
> Your image should be a clear digit on a light background. The script handles resizing and inversion automatically.

---

## 📊 Expected Results
| Metric          | Value     |
|-----------------|-----------|
| Test Accuracy   | ~99%      |
| Optimizer       | Adam      |
| Loss Function   | Categorical Crossentropy |
| Epochs          | Up to 15 (early stopping) |
| Batch Size      | 128       |

---

## 📚 Dataset
- **MNIST** — 70,000 handwritten digit images (60k train / 10k test)
- 28×28 grayscale pixels, labels 0–9
- Loaded automatically via `tensorflow.keras.datasets.mnist`

---

## 🏢 Digital Bhem Internship
- **LinkedIn:** https://www.linkedin.com/company/digitalbhem/
- **Website:** www.digitalbhem.com
- **Tags:** #digitalbhem #machinelearning #pythonprogramming #internship
