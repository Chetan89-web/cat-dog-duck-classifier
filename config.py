"""
config.py
---------
Central configuration file for the entire project.

WHY THIS FILE EXISTS:
Hard-coding values like image size, batch size, or file paths inside every
script is a common beginner mistake. If you later want to change the image
size from 128x128 to 224x224, you'd have to hunt through every file.

By keeping all settings in ONE place, we follow the DRY principle
(Don't Repeat Yourself) and make the project easy to maintain, tune,
and hand off to another engineer.
"""

import os

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "validation")
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "cnn_classifier.keras")
BEST_MODEL_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "best_model_checkpoint.keras")
HISTORY_SAVE_PATH = os.path.join(MODELS_DIR, "training_history.pkl")

TRANSFER_MOBILENET_PATH = os.path.join(MODELS_DIR, "mobilenetv2_classifier.keras")
TRANSFER_RESNET_PATH = os.path.join(MODELS_DIR, "resnet50_classifier.keras")

# ---------------------------------------------------------------------------
# CLASS LABELS
# ---------------------------------------------------------------------------
# The order MUST match what ImageDataGenerator assigns (alphabetical by
# default: cat=0, dog=1, duck=2). utils.py verifies this at training time.
CLASS_NAMES = ["cat", "dog", "duck"]
NUM_CLASSES = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# IMAGE / DATA PARAMETERS
# ---------------------------------------------------------------------------
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_CHANNELS = 3                      # RGB images
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

BATCH_SIZE = 32
SEED = 42                             # for reproducibility

# ---------------------------------------------------------------------------
# TRAINING HYPERPARAMETERS
# ---------------------------------------------------------------------------
EPOCHS = 50                           # EarlyStopping will usually stop sooner
LEARNING_RATE = 1e-3
DROPOUT_RATE = 0.4

# EarlyStopping
EARLY_STOPPING_PATIENCE = 8
EARLY_STOPPING_MONITOR = "val_loss"

# ReduceLROnPlateau
LR_REDUCE_FACTOR = 0.5
LR_REDUCE_PATIENCE = 4
LR_MIN = 1e-6

# ---------------------------------------------------------------------------
# TRANSFER LEARNING
# ---------------------------------------------------------------------------
TRANSFER_IMG_SIZE = (224, 224)        # MobileNetV2 / ResNet50 default input
FINE_TUNE_AT_LAYER = 100              # unfreeze layers after this index
TRANSFER_EPOCHS = 20
TRANSFER_LEARNING_RATE = 1e-4
