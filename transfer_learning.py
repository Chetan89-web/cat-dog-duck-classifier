"""
transfer_learning.py
--------------------
Trains transfer-learning variants of the classifier using pretrained
MobileNetV2 or ResNet50 backbones.

Usage:
    python transfer_learning.py --backbone mobilenet
    python transfer_learning.py --backbone resnet

WHY THIS IS A PERFORMANCE IMPROVEMENT OVER THE FROM-SCRATCH CNN:
Our custom CNN (model.py) learns every filter from zero, using only our
small cat/dog/duck dataset. MobileNetV2 and ResNet50 were pretrained on
ImageNet (1.4M images, 1000 classes) and already encode rich, general-purpose
visual features. We freeze those layers and only train a small new head,
which usually yields:
  - Higher validation/test accuracy on small datasets
  - Fewer epochs needed to converge
  - Better robustness to lighting/background variation
"""

import argparse
import os

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

import config
import utils
from model import build_transfer_model


def main(backbone="mobilenet"):
    print(f"[STEP 1] Loading data generators at {config.TRANSFER_IMG_SIZE} resolution...")
    train_gen, val_gen, test_gen = utils.get_data_generators(img_size=config.TRANSFER_IMG_SIZE)

    print(f"\n[STEP 2] Building {backbone} transfer model (frozen base)...")
    model, base_model = build_transfer_model(base_name=backbone, freeze_base=True)
    model.summary()

    model.compile(
        optimizer=Adam(learning_rate=config.TRANSFER_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    save_path = (
        config.TRANSFER_MOBILENET_PATH if backbone == "mobilenet" else config.TRANSFER_RESNET_PATH
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=config.EARLY_STOPPING_PATIENCE,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=save_path, monitor="val_accuracy",
                         save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=config.LR_REDUCE_FACTOR,
                           patience=config.LR_REDUCE_PATIENCE, min_lr=config.LR_MIN, verbose=1),
    ]

    print("\n[STEP 3] Training classification head (base frozen)...")
    model.fit(
        train_gen,
        epochs=config.TRANSFER_EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # --- Optional fine-tuning phase: unfreeze top layers of the base model ---
    print("\n[STEP 4] Fine-tuning: unfreezing top layers of the base model...")
    base_model.trainable = True
    for layer in base_model.layers[: config.FINE_TUNE_AT_LAYER]:
        layer.trainable = False  # keep early (generic) layers frozen

    model.compile(
        optimizer=Adam(learning_rate=config.TRANSFER_LEARNING_RATE / 10),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        train_gen,
        epochs=config.TRANSFER_EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    print("\n[STEP 5] Evaluating on test set...")
    utils.evaluate_model(model, test_gen)

    model.save(save_path)
    print(f"\n[DONE] Transfer learning model saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a transfer-learning classifier.")
    parser.add_argument("--backbone", choices=["mobilenet", "resnet"], default="mobilenet")
    args = parser.parse_args()
    main(backbone=args.backbone)
