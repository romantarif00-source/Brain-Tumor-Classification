
"""Define ANN, CNN and MobileNetV2 models for brain tumor classification."""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


IMG_SIZE = (224, 224)
NUM_CLASSES = 3


def build_ann(input_shape=(224, 224, 3), num_classes=NUM_CLASSES):
    """Build a simple ANN baseline."""
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        layers.Rescaling(1.0 / 255),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ], name="ANN")

    return model


def build_cnn(input_shape=(224, 224, 3), num_classes=NUM_CLASSES):
    """Build a custom Convolutional Neural Network."""
    model = keras.Sequential([
        keras.Input(shape=input_shape),
        layers.Rescaling(1.0 / 255),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax")
    ], name="CNN")

    return model


def build_mobilenetv2(input_shape=(224, 224, 3),
                      num_classes=NUM_CLASSES):
    """Build a transfer-learning model using MobileNetV2."""

    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)

    # MobileNetV2 expects pixels scaled to [-1, 1].
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="MobileNetV2")

    return model


def compile_model(model, learning_rate=0.001):
    """Compile a model for multi-class classification."""

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def get_model(model_name):
    """Create and compile the requested architecture."""

    if model_name == "ann":
        model = build_ann()

    elif model_name == "cnn":
        model = build_cnn()

    elif model_name == "mobilenetv2":
        model = build_mobilenetv2()

    else:
        raise ValueError(
            "Model name must be ann, cnn, or mobilenetv2"
        )

    return compile_model(model)


if __name__ == "__main__":
    for name in ["ann", "cnn", "mobilenetv2"]:
        model = get_model(name)
        print("\nModel:", name)
        model.summary()
