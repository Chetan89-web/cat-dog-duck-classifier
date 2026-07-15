"""
train.py
--------
Main training script. Run with:

    python train.py

This will:
  1. Load and augment the dataset
  2. Build the CNN (from model.py)
  3. Compile it (Adam + categorical_crossentropy)
  4. Train it with EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
  5. Plot accuracy/loss curves
  6. Evaluate on the test set (classification report + confusion matrix)
  7. Save the final model and training history
"""

import argparse
import os

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

import config
import utils
from model import build_cnn_model


def get_callbacks():
    """
    EarlyStopping:
        Stops training once `val_loss` stops improving for
        `EARLY_STOPPING_PATIENCE` consecutive epochs, and restores the
        weights from the best epoch. Prevents wasting time/compute once the
        model has converged, and prevents overfitting from over-training.

    ModelCheckpoint:
        Saves a copy of the model every time `val_accuracy` improves, so
        you always retain the single best-performing version even if later
        epochs get worse.

    ReduceLROnPlateau:
        If `val_loss` plateaus (stops improving) for a few epochs, the
        learning rate is multiplied by `LR_REDUCE_FACTOR`. A smaller
        learning rate lets the optimizer take smaller, more precise steps
        to fine-tune the weights instead of overshooting the minimum.
    """
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    early_stop = EarlyStopping(
        monitor=config.EARLY_STOPPING_MONITOR,
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    checkpoint = ModelCheckpoint(
        filepath=config.BEST_MODEL_CHECKPOINT_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=config.LR_REDUCE_FACTOR,
        patience=config.LR_REDUCE_PATIENCE,
        min_lr=config.LR_MIN,
        verbose=1,
    )

    return [early_stop, checkpoint, reduce_lr]


def main(epochs=None):
    epochs = epochs or config.EPOCHS

    print("[STEP 1] Loading data generators...")
    train_gen, val_gen, test_gen = utils.get_data_generators()
    print(f"  Classes found: {train_gen.class_indices}")
    print(f"  Train samples: {train_gen.samples} | Val samples: {val_gen.samples} | Test samples: {test_gen.samples}")

    print("\n[STEP 2] Building CNN model...")
    model = build_cnn_model()
    model.summary()

    print("\n[STEP 3] Compiling model...")
    model.compile(
        optimizer=Adam(learning_rate=config.LEARNING_RATE),
        loss="categorical_crossentropy",   # correct choice for multi-class, one-hot labels
        metrics=["accuracy"],
    )

    print("\n[STEP 4] Training model...")
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=get_callbacks(),
        verbose=1,
    )

    print("\n[STEP 5] Plotting training curves...")
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    utils.plot_training_curves(
        history.history,
        save_path=os.path.join(config.OUTPUTS_DIR, "training_curves.png"),
    )

    print("\n[STEP 6] Evaluating on test set...")
    utils.evaluate_model(model, test_gen)

    print("\n[STEP 7] Saving final model and history...")
    model.save(config.MODEL_SAVE_PATH)
    utils.save_history(history)
    print(f"  Model saved to: {config.MODEL_SAVE_PATH}")

    print("\n[DONE] Training pipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Cat/Dog/Duck CNN classifier.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    args = parser.parse_args()
    main(epochs=args.epochs)
