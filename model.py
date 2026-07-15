"""
model.py
--------
Defines the CNN architecture (built from scratch) and two transfer-learning
alternatives (MobileNetV2, ResNet50).

WHY A SEPARATE FILE FOR THE MODEL?
Separating "what the model looks like" (model.py) from "how it's trained"
(train.py) is a standard software engineering practice. It lets you:
  - Reuse the same architecture in train.py, predict.py, and app.py
  - Swap architectures without touching training logic
  - Unit-test the model shape independently
"""

from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2, ResNet50

import config


def build_cnn_model(input_shape=None, num_classes=None, dropout_rate=None):
    """
    Build the custom CNN from scratch.

    ARCHITECTURE WALKTHROUGH (explained layer by layer):

    1. Conv2D (32 filters, 3x3 kernel):
       Slides 32 different small 3x3 "filters" (kernels) across the image,
       each filter learning to detect a simple visual pattern (edges,
       corners, color blobs). Output: 32 "feature maps".

    2. BatchNormalization:
       Normalizes the outputs of the previous layer (mean~0, std~1) before
       passing them on. This stabilizes and speeds up training and acts as
       a mild regularizer.

    3. ReLU Activation (built into Conv2D via activation='relu'):
       Replaces all negative values with 0. This introduces NON-LINEARITY -
       without it, stacking many Conv2D layers would mathematically collapse
       into a single linear operation, unable to learn complex patterns.

    4. MaxPooling2D (2x2):
       Downsamples each feature map by keeping only the maximum value in
       every 2x2 block. This (a) reduces computation, (b) makes the learned
       features slightly translation-invariant (a cat's ear detected 2px to
       the left is still "a cat's ear"), and (c) helps prevent overfitting.

    5. This Conv -> BatchNorm -> ReLU -> Pool block is repeated 4 times with
       an increasing number of filters (32 -> 64 -> 128 -> 128). Early
       layers learn simple patterns (edges, textures); deeper layers combine
       those into complex patterns (fur texture, beak shapes, ears).

    6. Flatten:
       Converts the final 3D feature maps (height x width x channels) into
       a single 1D vector, so it can be fed into Dense (fully-connected)
       layers, which only accept 1D input per sample.

    7. Dense(256, relu):
       A fully-connected layer that combines ALL the extracted features to
       learn high-level combinations relevant to classification.

    8. Dropout(rate):
       During training, RANDOMLY "switches off" a fraction of neurons in
       this layer on every batch. This forces the network to not rely too
       heavily on any single neuron, which reduces OVERFITTING. Dropout is
       automatically disabled during inference/prediction.

    9. Dense(num_classes, softmax):
       The output layer. Softmax converts the raw output scores ("logits")
       into a probability distribution over the 3 classes that sums to 1.0 -
       e.g. [0.02, 0.05, 0.93] means "93% confident this is a duck".
    """
    input_shape = input_shape or config.INPUT_SHAPE
    num_classes = num_classes or config.NUM_CLASSES
    dropout_rate = dropout_rate if dropout_rate is not None else config.DROPOUT_RATE

    model = models.Sequential(name="CatDogDuck_CNN")

    # ---- Block 1 ----
    model.add(layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                             input_shape=input_shape, name="conv_block1"))
    model.add(layers.BatchNormalization(name="bn_block1"))
    model.add(layers.MaxPooling2D((2, 2), name="pool_block1"))

    # ---- Block 2 ----
    model.add(layers.Conv2D(64, (3, 3), activation="relu", padding="same", name="conv_block2"))
    model.add(layers.BatchNormalization(name="bn_block2"))
    model.add(layers.MaxPooling2D((2, 2), name="pool_block2"))

    # ---- Block 3 ----
    model.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv_block3"))
    model.add(layers.BatchNormalization(name="bn_block3"))
    model.add(layers.MaxPooling2D((2, 2), name="pool_block3"))

    # ---- Block 4 ----
    model.add(layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="conv_block4"))
    model.add(layers.BatchNormalization(name="bn_block4"))
    model.add(layers.MaxPooling2D((2, 2), name="pool_block4"))

    # ---- Classifier head ----
    model.add(layers.Flatten(name="flatten"))
    model.add(layers.Dense(256, activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4),
                            name="dense_256"))
    model.add(layers.Dropout(dropout_rate, name="dropout"))
    model.add(layers.Dense(num_classes, activation="softmax", name="output_softmax"))

    return model


def build_transfer_model(base_name="mobilenet", input_shape=None, num_classes=None,
                          dropout_rate=None, freeze_base=True):
    """
    Build a transfer-learning model using a pretrained backbone
    (MobileNetV2 or ResNet50) with a custom classification head.

    WHY TRANSFER LEARNING?
    MobileNetV2 and ResNet50 were pretrained on ImageNet - 1.4 million images
    across 1000 categories. They already know how to detect universal visual
    features (edges, textures, shapes, fur, feathers, eyes) extremely well.
    Instead of learning these from scratch (which needs huge datasets and
    compute), we REUSE that knowledge and only train a small new head on top
    for our specific 3-class problem. This typically gives:
      - Higher accuracy with far less training data
      - Much faster convergence (fewer epochs needed)
      - Better generalization on small/medium datasets like ours
    """
    input_shape = input_shape or (*config.TRANSFER_IMG_SIZE, 3)
    num_classes = num_classes or config.NUM_CLASSES
    dropout_rate = dropout_rate if dropout_rate is not None else config.DROPOUT_RATE

    if base_name.lower() == "mobilenet":
        base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    elif base_name.lower() == "resnet":
        base_model = ResNet50(input_shape=input_shape, include_top=False, weights="imagenet")
    else:
        raise ValueError("base_name must be 'mobilenet' or 'resnet'")

    base_model.trainable = not freeze_base  # freeze pretrained weights initially

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(128, activation="relu", name="dense_head")(x)
    x = layers.Dropout(dropout_rate, name="dropout_head")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_softmax")(x)

    model = models.Model(inputs, outputs, name=f"{base_name}_transfer_model")
    return model, base_model
