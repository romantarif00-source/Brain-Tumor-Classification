
"""Train ANN, CNN or MobileNetV2 on prepared MRI images."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from models import get_model


SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)


def load_datasets():
    """Load training, validation and test image datasets."""

    train_ds = keras.utils.image_dataset_from_directory(
        "data/processed/train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        seed=SEED
    )

    val_ds = keras.utils.image_dataset_from_directory(
        "data/processed/val",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    class_names = train_ds.class_names

    if len(class_names) != 3:
        raise ValueError("Expected exactly 3 tumor classes.")

    if val_ds.class_names != class_names:
        raise ValueError("Training and validation classes do not match.")

    train_ds = train_ds.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    val_ds = val_ds.prefetch(
        buffer_size=tf.data.AUTOTUNE
    )

    return train_ds, val_ds, class_names


def train(model_name):
    set_seed()

    train_ds, val_ds, class_names = load_datasets()

    # Create model
    model = get_model(model_name)

    # Save directories
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    # Save class names for prediction
    with open(
        "data/processed/class_names.json",
        "w"
    ) as file:
        json.dump(class_names, file, indent=2)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),

        keras.callbacks.ModelCheckpoint(
            filepath="models/{}.keras".format(model_name),
            monitor="val_loss",
            save_best_only=True
        ),

        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2
        )
    ]

    print("\nTraining model:", model_name)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Save training history
    history_path = "results/{}_history.json".format(
        model_name
    )

    with open(history_path, "w") as file:
        json.dump(history.history, file, indent=2)

    print("\nTraining completed!")
    print("Model saved in models/")
    print("Training history saved in results/")

    return model


def main():
    parser = argparse.ArgumentParser(
        description="Train brain tumor classification models"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=["ann", "cnn", "mobilenetv2"]
    )

    args = parser.parse_args()

    train(args.model)


if __name__ == "__main__":
    main()
