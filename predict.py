"""Predict one unseen MRI image (educational demonstration only)."""
import argparse
import numpy as np
from PIL import Image
from tensorflow import keras

CLASSES = ["glioma", "meningioma", "pituitary"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--model-path", default="models/cnn.keras")
    args = p.parse_args()
    image = Image.open(args.image).convert("RGB").resize((224, 224))
    x = np.asarray(image, dtype=np.float32)[None, ...]
    model = keras.models.load_model(args.model_path)
    probs = model.predict(x, verbose=0)[0]
    print("Predicted dataset class:", CLASSES[int(np.argmax(probs))])
    print("Model scores:", {c: round(float(v), 4) for c, v in zip(CLASSES, probs)})
    print("Educational output only; not a medical diagnosis.")

if __name__ == "__main__":
    main()
