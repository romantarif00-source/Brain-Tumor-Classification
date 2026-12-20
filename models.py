"""Keras model builders for the three-class MRI experiment."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

NUM_CLASSES = 3
INPUT_SHAPE = (224, 224, 3)

def build_ann():
    model = keras.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        layers.Rescaling(1.0 / 255),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="ann_baseline")
    return model

def build_cnn():
    model = keras.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="custom_cnn")
    return model

def build_mobilenetv2():
    inputs = keras.Input(shape=INPUT_SHAPE)
    # MobileNetV2 expects preprocessing to [-1, 1].
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    base = keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE, include_top=False, weights="imagenet"
    )
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2_transfer")
