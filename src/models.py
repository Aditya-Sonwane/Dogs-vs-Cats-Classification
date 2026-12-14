"""Model definitions. Keras 3 / TensorFlow. Every model ends in one sigmoid unit = P(dog)."""
import os

import keras
from keras import layers

from .config import IMG_SIZE, SMALL_SIZE


def _input(size):
    return keras.Input((size, size, 3), name="image")


def tiny_cnn(size=SMALL_SIZE):
    """Far too small to learn the task: a single conv layer. Included to show what underfitting looks like."""
    x = inp = _input(size)
    x = layers.Rescaling(1 / 255)(x)
    x = layers.Conv2D(8, 3, strides=2, activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    return keras.Model(inp, layers.Dense(1, activation="sigmoid")(x), name="tiny_cnn")


def plain_cnn(size=SMALL_SIZE):
    """A normal-sized CNN with a big dense layer and no regularisation: it memorises the training photos."""
    x = inp = _input(size)
    x = layers.Rescaling(1 / 255)(x)
    for filters in (16, 32, 64, 128):
        x = layers.Conv2D(filters, 3, activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    return keras.Model(inp, layers.Dense(1, activation="sigmoid")(x), name="plain_cnn")


def regularised_cnn(size=SMALL_SIZE):
    """Same idea as plain_cnn, but built to generalise: light augmentation, batch-norm, weight decay, dropout,
    and global average pooling instead of a huge dense layer."""
    l2 = keras.regularizers.l2(1e-4)
    x = inp = _input(size)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomTranslation(0.05, 0.05)(x)
    x = layers.Rescaling(1 / 255)(x)
    for filters in (16, 32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_regularizer=l2)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=l2)(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(1, activation="sigmoid", kernel_regularizer=l2)(x), name="regularised_cnn")


# ---- transfer learning ---------------------------------------------------------------------------
def mobilenet_backbone():
    """ImageNet-pretrained MobileNetV2 (frozen) that outputs one 1280-number summary per photo.

    Weights download automatically. To use a local copy set MOBILENET_WEIGHTS=/path/to/*_no_top.h5.
    """
    local = os.environ.get("MOBILENET_WEIGHTS")
    base = keras.applications.MobileNetV2(weights=None if local else "imagenet", include_top=False,
                                          input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg")
    if local:
        base.load_weights(local)
    base.trainable = False
    return base


def build_head(kind: str):
    """The small classifier trained on top of the frozen backbone's 1280 features."""
    if kind == "linear":
        return keras.Sequential([layers.Dropout(0.3), layers.Dense(1, activation="sigmoid")], name="linear_head")
    if kind == "mlp":
        l2 = keras.regularizers.l2(1e-3)
        return keras.Sequential([layers.Dense(256, activation="relu", kernel_regularizer=l2), layers.Dropout(0.5),
                                 layers.Dense(1, activation="sigmoid")], name="mlp_head")
    if kind == "mlp_unregularised":
        return keras.Sequential([layers.Dense(1024, activation="relu"), layers.Dense(1, activation="sigmoid")],
                                name="mlp_unregularised_head")
    raise ValueError(kind)


def assemble_deployable(base, head):
    """Full model for export: raw 0-255 RGB in, [P(dog), 1280 features] out. Preprocessing is built in."""
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    feats = base(layers.Rescaling(1 / 127.5, offset=-1)(inp), training=False)
    return keras.Model(inp, [head(feats), feats], name="dogs_vs_cats")
