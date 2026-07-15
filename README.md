# 🐾 Multi-Class Image Classification using CNN (Cat · Dog · Duck)

A complete, production-style deep learning project built with **TensorFlow/Keras** that classifies images into **Cat**, **Dog**, or **Duck**. Designed as a portfolio-ready project for fresher Data Analyst / Data Scientist / AI-ML roles.

---

## 📌 Table of Contents
1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [Installation](#installation)
4. [Dataset Setup](#dataset-setup)
5. [Usage](#usage)
6. [CNN Architecture](#cnn-architecture)
7. [Core Deep Learning Concepts Explained](#core-deep-learning-concepts-explained)
8. [Training Strategy](#training-strategy)
9. [Evaluation & Results](#evaluation--results)
10. [Transfer Learning](#transfer-learning)
11. [Streamlit App](#streamlit-app)
12. [Overfitting, Dropout & Data Augmentation](#overfitting-dropout--data-augmentation)
13. [Future Scope](#future-scope)
14. [Tech Stack](#tech-stack)
15. [License](#license)

---

## Project Overview

| Item | Detail |
|---|---|
| **Task** | Multi-class image classification (3 classes) |
| **Classes** | Cat 🐱, Dog 🐶, Duck 🦆 |
| **Framework** | TensorFlow 2.x / Keras |
| **Input size** | 128×128×3 (custom CNN) / 224×224×3 (transfer learning) |
| **Model type** | Custom CNN + optional MobileNetV2 / ResNet50 transfer learning |
| **Interface** | CLI (`predict.py`) + Web App (`app.py`, Streamlit) |

This project is intentionally **beginner-friendly but professionally structured** — every function is commented, every layer choice is explained, and the code is modular so each piece (data, model, training, prediction, UI) can be understood and modified independently.

---

## Folder Structure

```
cat-dog-duck-classifier/
│
├── dataset/
│   ├── train/{cat,dog,duck}/
│   ├── validation/{cat,dog,duck}/
│   └── test/{cat,dog,duck}/
│
├── models/
│   ├── cnn_classifier.keras          # final saved model
│   ├── best_model_checkpoint.keras   # best epoch during training
│   └── training_history.pkl          # pickled accuracy/loss history
│
├── outputs/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── config.py               # all paths & hyperparameters in one place
├── model.py                # CNN + transfer learning architectures
├── utils.py                # data loading, plotting, evaluation helpers
├── train.py                # training pipeline entry point
├── predict.py               # CLI single-image prediction
├── transfer_learning.py    # MobileNetV2 / ResNet50 training
├── app.py                   # Streamlit web GUI
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/Chetan89-web/cat-dog-duck-classifier.git
cd cat-dog-duck-classifier

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Dataset Setup

Place images in `dataset/train`, `dataset/validation`, `dataset/test`, each with `cat/`, `dog/`, `duck/` subfolders. See `dataset/README.md` for details and a recommended 70/15/15 split.

---

## Usage

**1. Train the model**
```bash
python train.py --epochs 50
```
This trains the CNN, plots accuracy/loss curves, evaluates on the test set, and saves the model to `models/cnn_classifier.keras`.

**2. Predict a single image**
```bash
python predict.py --image sample.jpg --show
```
Output:
```
Prediction : Dog
Confidence : 98.7%
```

**3. Train transfer-learning models (optional, higher accuracy)**
```bash
python transfer_learning.py --backbone mobilenet
python transfer_learning.py --backbone resnet
```

**4. Launch the web app**
```bash
streamlit run app.py
```

---

## CNN Architecture

```
            Input Image (128 x 128 x 3)
                       │
                       ▼
        ┌───────────────────────────┐
        │   Conv2D (32 filters)     │  ── learns simple patterns (edges, color)
        │   BatchNormalization      │  ── stabilizes training
        │   ReLU Activation         │  ── adds non-linearity
        │   MaxPooling2D (2x2)      │  ── downsamples, keeps strongest signal
        └───────────────────────────┘
                       │
        ┌───────────────────────────┐
        │   Conv2D (64 filters)     │
        │   BatchNormalization      │
        │   ReLU                    │
        │   MaxPooling2D            │
        └───────────────────────────┘
                       │
        ┌───────────────────────────┐
        │   Conv2D (128 filters)    │  ── learns complex combined patterns
        │   BatchNormalization      │      (fur texture, beak shape, ears)
        │   ReLU                    │
        │   MaxPooling2D            │
        └───────────────────────────┘
                       │
        ┌───────────────────────────┐
        │   Conv2D (128 filters)    │
        │   BatchNormalization      │
        │   ReLU                    │
        │   MaxPooling2D            │
        └───────────────────────────┘
                       │
                       ▼
                  Flatten()
                       │
                       ▼
            Dense (256 units, ReLU)
                       │
                       ▼
              Dropout (rate = 0.4)
                       │
                       ▼
        Dense (3 units, Softmax) ──► [P(cat), P(dog), P(duck)]
```

### Layer-by-layer explanation

| Layer | Purpose |
|---|---|
| **Conv2D** | Slides small filters (kernels) across the image to detect visual patterns. Early layers detect edges/colors; deeper layers detect complex shapes. |
| **ReLU** | Activation function `f(x) = max(0, x)`. Introduces non-linearity so the network can learn complex, non-linear relationships instead of just a linear transform. |
| **BatchNormalization** | Normalizes layer outputs (mean≈0, std≈1) between layers, which speeds up and stabilizes training. |
| **MaxPooling2D** | Shrinks feature maps by keeping only the max value in each small region, reducing computation and adding translation invariance. |
| **Dropout** | Randomly disables a fraction of neurons during training only, forcing the network to not over-rely on specific neurons — reduces overfitting. |
| **Flatten** | Converts the final 3D feature maps into a 1D vector for the Dense layers. |
| **Dense** | Fully-connected layer; combines all extracted features to make the final decision. |
| **Softmax** | Converts raw output scores into a probability distribution over the 3 classes that sums to 1.0. |

### Model Summary (typical, at 128×128×3 input)

| Property | Value |
|---|---|
| **Input shape** | (128, 128, 3) |
| **Output shape** | (3,) — probability per class |
| **Total parameters** | ≈ 2.34 million |
| **Trainable parameters** | ≈ 2.34 million (all layers trained from scratch) |
| **Non-trainable parameters** | ~700 (BatchNorm running stats) |

Run `model.summary()` (already called inside `train.py`) to see the exact layer-by-layer shape and parameter count for your setup.

---

## Core Deep Learning Concepts Explained

- **Convolution** — a mathematical operation where a small filter (e.g. 3×3) slides over the image, computing a weighted sum at each position to produce a "feature map" highlighting where a pattern occurs.
- **Kernel** — the small matrix of learnable weights that performs the convolution (e.g. a 3×3 grid of numbers).
- **Stride** — how many pixels the kernel moves each step. Stride=1 moves one pixel at a time (dense scan); Stride=2 skips every other pixel (faster, smaller output).
- **Padding** — adding a border of zeros around the image so the kernel can also process edge pixels properly. `padding="same"` keeps output size equal to input size; `padding="valid"` shrinks it.
- **Pooling** — a downsampling operation (e.g. MaxPooling) that reduces the spatial size of feature maps while retaining the most important information.
- **Flatten** — reshapes a multi-dimensional feature map into a single 1D vector.
- **Dense Layer** — a fully-connected layer where every input neuron connects to every output neuron; used for the final decision-making stage.
- **Softmax** — turns raw scores into probabilities across classes, all summing to 1.
- **Backpropagation** — the algorithm that computes how much each weight contributed to the prediction error, then updates every weight in the direction that reduces that error (using the chain rule of calculus).
- **Epoch** — one full pass of the model through the entire training dataset.
- **Batch Size** — the number of images processed together before the model's weights are updated once.
- **Learning Rate** — how big a step the optimizer takes when updating weights. Too high → unstable training; too low → very slow training.

---

## Training Strategy

| Callback | Role |
|---|---|
| **EarlyStopping** | Stops training when `val_loss` stops improving for 8 epochs, restoring the best weights — prevents wasted compute and overfitting. |
| **ModelCheckpoint** | Saves the model whenever `val_accuracy` hits a new best — guarantees you keep the best-performing version. |
| **ReduceLROnPlateau** | Halves the learning rate when `val_loss` plateaus for 4 epochs, letting the optimizer fine-tune more precisely. |

**Optimizer:** Adam (adaptive learning rate, combines momentum + RMSProp benefits — the default best choice for most CNNs)
**Loss:** Categorical Crossentropy (correct choice for multi-class, one-hot-encoded labels)
**Metric:** Accuracy

---

## Evaluation & Results

Running `train.py` automatically generates, inside `outputs/`:
- `training_curves.png` — training vs validation accuracy & loss over epochs
- `confusion_matrix.png` — heatmap of true vs predicted classes
- `classification_report.txt` — precision, recall, F1-score per class + overall accuracy

*(Populate this section with your actual numbers once you've trained on your dataset — e.g. "Test Accuracy: 92.4%".)*

---

## Transfer Learning

`transfer_learning.py` provides two stronger alternatives:

- **MobileNetV2** — lightweight, fast, ideal for deployment on mobile/edge devices, ~3.4M parameters.
- **ResNet50** — deeper, uses residual/skip connections to train very deep networks without vanishing gradients, typically higher accuracy at the cost of more compute.

**Why pretrained models improve accuracy:** both were trained on ImageNet (1.4M images, 1000 classes) and already encode general-purpose visual features (edges, textures, shapes, fur/feather patterns). We freeze these layers and train only a small new classification head on our 3 classes, then optionally fine-tune the top layers. This gives higher accuracy with far less data and training time than learning from scratch.

---

## Streamlit App

`app.py` provides a clean web GUI:
- Upload an image (JPG/PNG)
- View the uploaded image side-by-side with the prediction
- See the predicted class, confidence percentage, and a bar chart of all class probabilities

Run with: `streamlit run app.py`

---

## Overfitting, Dropout & Data Augmentation

- **Overfitting** happens when a model memorizes training data (including its noise) instead of learning generalizable patterns — it shows very high training accuracy but poor validation/test accuracy.
- **Dropout** combats overfitting by randomly deactivating neurons during training, so the network can't rely on any single neuron/path and must learn redundant, robust representations.
- **Data Augmentation** combats overfitting by artificially expanding the training set — rotating, shifting, zooming, and flipping images so the model sees more variation and learns robust features rather than memorizing exact pixel patterns.

---

## Future Scope

- 🎥 Real-time webcam prediction using OpenCV
- 🌐 Flask/FastAPI REST API deployment
- 📱 Mobile app via TensorFlow Lite conversion
- ☁️ Cloud deployment (AWS/GCP/Azure, Streamlit Community Cloud, Hugging Face Spaces)
- 📊 Expand to more animal classes / larger dataset

---

## Tech Stack

`Python` · `TensorFlow/Keras` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn` · `Streamlit` · `Pillow`

---

## License

This project is released under the MIT License — free to use, modify, and distribute for educational and portfolio purposes.
