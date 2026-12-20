
"""Predict the brain tumor class from a single MRI image."""

import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras


def predict_image(model_path, image_path, class_names_path):
    # Load trained model
    model = keras.models.load_model(model_path)

    # Load class names in the same order used during training
    with open(class_names_path, "r") as file:
        class_names = json.load(file)

    # Load and resize MRI image
    image = keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    image_array = keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    # Get prediction probabilities
    probabilities = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index]) * 100

    print("\nBrain Tumor Classification Result")
    print("---------------------------------")
    print("Predicted Class:", predicted_class)
    print("Confidence: {:.2f}%".format(confidence))

    print("\nAll Class Probabilities:")
    for name, probability in zip(class_names, probabilities):
        print("{}: {:.2f}%".format(name, probability * 100))

    print("\nNote: This is an educational project, not a medical diagnosis.")


def main():
    parser = argparse.ArgumentParser(
        description="Predict brain tumor class from MRI image"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=["ann", "cnn", "mobilenetv2"]
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to MRI image"
    )

    parser.add_argument(
        "--classes",
        default="data/processed/class_names.json"
    )

    args = parser.parse_args()

    model_path = "models/{}.keras".format(args.model)

    predict_image(
        model_path,
        args.image,
        args.classes
    )


if __name__ == "__main__":
    main()
