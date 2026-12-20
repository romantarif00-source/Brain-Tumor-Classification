
"""Prepare brain MRI dataset for deep learning."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
from sklearn.model_selection import train_test_split


SEED = 42
IMAGE_SIZE = (224, 224)

# Dataset label mapping
CLASS_NAMES = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary"
}


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)


def find_mat_files(data_dir):
    """Find MATLAB dataset files."""
    return list(Path(data_dir).rglob("*.mat"))


def extract_images_and_labels(mat_path):
    """Extract images and labels from a MATLAB file."""

    data = loadmat(mat_path)

    if "cjdata" not in data:
        return [], []

    cjdata = data["cjdata"]

    image = np.asarray(cjdata["image"][0, 0])
    label = int(np.asarray(cjdata["label"][0, 0]).squeeze())

    if label not in CLASS_NAMES:
        return [], []

    return [image], [label]


def save_image(image, output_path):
    """Normalize and save an MRI image."""

    image = np.asarray(image, dtype=np.float32)

    minimum = image.min()
    maximum = image.max()

    if maximum > minimum:
        image = (image - minimum) / (maximum - minimum)
    else:
        image = np.zeros_like(image)

    image = (image * 255).astype(np.uint8)

    pil_image = Image.fromarray(image)
    pil_image = pil_image.convert("RGB")
    pil_image = pil_image.resize(IMAGE_SIZE)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_image.save(output_path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/raw"
    )

    parser.add_argument(
        "--output",
        default="data/processed"
    )

    args = parser.parse_args()

    set_seed()

    mat_files = find_mat_files(args.input)

    if not mat_files:
        raise FileNotFoundError(
            "No MATLAB files found in data/raw"
        )

    records = []

    for mat_file in mat_files:
        images, labels = extract_images_and_labels(mat_file)

        for image, label in zip(images, labels):
            records.append((image, label, mat_file.stem))

    if not records:
        raise ValueError("No valid MRI images were found.")

    labels = np.array([record[1] for record in records])
    indices = np.arange(len(records))

    # Split into 70% training and 30% remaining data.
    train_idx, remaining_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    # Split remaining data equally into validation and test.
    remaining_labels = labels[remaining_idx]

    val_idx, test_idx = train_test_split(
        remaining_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=remaining_labels
    )

    splits = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx
    }

    output_dir = Path(args.output)

    for split_name, split_indices in splits.items():
        for index in split_indices:
            image, label, filename = records[index]

            class_name = CLASS_NAMES[label]

            output_path = (
                output_dir
                / split_name
                / class_name
                / "{}.png".format(filename)
            )

            save_image(image, output_path)

    class_names = [
        CLASS_NAMES[label]
        for label in sorted(CLASS_NAMES)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "class_names.json", "w") as file:
        json.dump(class_names, file, indent=2)

    print("Dataset preparation completed.")
    print("Total images:", len(records))

    for split_name, split_indices in splits.items():
        print(split_name, "images:", len(split_indices))

    print("Classes:", class_names)


if __name__ == "__main__":
    main()
