"""
utils.py
--------
Reusable helper functions shared across train.py, predict.py, and app.py.

Keeping these functions here (instead of copy-pasting into every script)
follows the "single responsibility" and "reusability" principles of good
software engineering.
"""

import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import config


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
def get_data_generators(img_size=None, batch_size=None):
    """
    Build train / validation / test data generators.

    WHY ImageDataGenerator?
    Images on disk can't be fed to a neural network directly - they need to
    be (1) read from disk, (2) decoded, (3) resized to a fixed shape,
    (4) turned into numeric arrays, and (5) normalized. ImageDataGenerator
    does all of this lazily, batch by batch, so we never have to load the
    whole dataset into RAM at once.

    WHY DATA AUGMENTATION (train only)?
    A small dataset makes it very easy for a CNN to "memorize" the training
    images instead of learning general patterns - this is called
    OVERFITTING. Augmentation artificially creates new, slightly modified
    versions of each training image (rotated, zoomed, flipped, shifted) so
    the model sees more variety and generalizes better to unseen images.
    Validation/test data is NEVER augmented - we want to evaluate the model
    on realistic, unmodified images.

    WHY NORMALIZATION (rescale=1./255)?
    Raw pixel values range from 0-255. Neural networks train faster and
    more stably when inputs are small numbers (0-1), because it keeps
    gradients in a numerically well-behaved range.
    """
    img_size = img_size or (config.IMG_HEIGHT, config.IMG_WIDTH)
    batch_size = batch_size or config.BATCH_SIZE

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,          # normalization -> pixel values in [0, 1]
        rotation_range=25,          # randomly rotate images by up to 25 degrees
        width_shift_range=0.15,     # randomly shift image horizontally
        height_shift_range=0.15,    # randomly shift image vertically
        shear_range=0.15,           # randomly apply shearing transformations
        zoom_range=0.2,             # randomly zoom in/out
        horizontal_flip=True,       # randomly flip images left-right
        brightness_range=(0.8, 1.2),  # randomly vary brightness
        fill_mode="nearest",        # how to fill newly created pixels
    )

    # Validation and test data: ONLY normalization, no augmentation.
    val_test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",   # one-hot labels -> needed for softmax + categorical_crossentropy
        classes=config.CLASS_NAMES,
        shuffle=True,
        seed=config.SEED,
    )

    validation_generator = val_test_datagen.flow_from_directory(
        config.VAL_DIR,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=config.CLASS_NAMES,
        shuffle=False,
    )

    test_generator = val_test_datagen.flow_from_directory(
        config.TEST_DIR,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        classes=config.CLASS_NAMES,
        shuffle=False,   # IMPORTANT: keep order so predictions align with true labels
    )

    return train_generator, validation_generator, test_generator


# ---------------------------------------------------------------------------
# TRAINING HISTORY
# ---------------------------------------------------------------------------
def save_history(history, path=None):
    """Persist the Keras History object (dict of per-epoch metrics) to disk."""
    path = path or config.HISTORY_SAVE_PATH
    with open(path, "wb") as f:
        pickle.dump(history.history, f)
    print(f"[INFO] Training history saved to: {path}")


def load_history(path=None):
    path = path or config.HISTORY_SAVE_PATH
    with open(path, "rb") as f:
        return pickle.load(f)


def plot_training_curves(history_dict, save_path=None):
    """
    Plot Training/Validation Accuracy and Loss side by side.

    WHY THESE PLOTS MATTER:
    - If training accuracy keeps rising but validation accuracy plateaus or
      drops, the model is OVERFITTING (memorizing training data).
    - If both curves are low and flat, the model is UNDERFITTING (too simple,
      or not trained long enough).
    - Ideally both curves rise together and stay close - that indicates good
      generalization.
    """
    acc = history_dict["accuracy"]
    val_acc = history_dict["val_accuracy"]
    loss = history_dict["loss"]
    val_loss = history_dict["val_loss"]
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy", marker="o")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy", marker="o")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss", marker="o")
    plt.plot(epochs_range, val_loss, label="Validation Loss", marker="o")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"[INFO] Training curves saved to: {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------------------------
def evaluate_model(model, test_generator, class_names=None, save_dir=None):
    """
    Run full evaluation on the test set:
      - Classification report (precision, recall, f1-score per class)
      - Confusion matrix (as a heatmap image)
      - Overall accuracy

    Returns the classification report as a dict for programmatic use.
    """
    class_names = class_names or config.CLASS_NAMES
    save_dir = save_dir or config.OUTPUTS_DIR
    os.makedirs(save_dir, exist_ok=True)

    test_generator.reset()
    y_true = test_generator.classes
    y_pred_probs = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    report_str = classification_report(y_true, y_pred, target_names=class_names)
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True
    )

    print("\n===== CLASSIFICATION REPORT =====")
    print(report_str)

    with open(os.path.join(save_dir, "classification_report.txt"), "w") as f:
        f.write(report_str)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"[INFO] Confusion matrix saved to: {cm_path}")

    overall_accuracy = report_dict["accuracy"]
    print(f"\n[RESULT] Overall Test Accuracy: {overall_accuracy * 100:.2f}%")

    return report_dict


# ---------------------------------------------------------------------------
# SINGLE IMAGE PREDICTION HELPERS
# ---------------------------------------------------------------------------
def preprocess_single_image(image_path_or_pil, target_size=None):
    """
    Load and preprocess ONE image exactly the way training images were
    preprocessed (resize + normalize), so the model sees consistent input.
    """
    from tensorflow.keras.preprocessing import image as keras_image
    from PIL import Image

    target_size = target_size or (config.IMG_HEIGHT, config.IMG_WIDTH)

    if isinstance(image_path_or_pil, (str, os.PathLike)):
        img = keras_image.load_img(image_path_or_pil, target_size=target_size)
    elif isinstance(image_path_or_pil, Image.Image):
        img = image_path_or_pil.convert("RGB").resize(target_size)
    else:
        raise ValueError("Unsupported image input type.")

    img_array = keras_image.img_to_array(img) / 255.0   # normalize, same as training
    img_array = np.expand_dims(img_array, axis=0)        # add batch dimension -> (1, H, W, C)
    return img_array, img


def predict_single_image(model, image_path_or_pil, class_names=None, target_size=None):
    """
    Run inference on a single image and return (predicted_label, confidence, all_probs).
    """
    class_names = class_names or config.CLASS_NAMES
    img_array, _ = preprocess_single_image(image_path_or_pil, target_size)

    probs = model.predict(img_array, verbose=0)[0]
    predicted_index = int(np.argmax(probs))
    predicted_label = class_names[predicted_index]
    confidence = float(probs[predicted_index]) * 100

    return predicted_label, confidence, probs
