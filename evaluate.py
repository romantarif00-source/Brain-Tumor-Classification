"""Evaluate a saved model and export metrics, confusion matrix, curves, and errors."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from tensorflow import keras

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["ann", "cnn", "mobilenetv2"], required=True)
    args = p.parse_args()
    model = keras.models.load_model(f"models/{args.model}.keras")
    ds = keras.utils.image_dataset_from_directory(
        "data/processed/test", image_size=(224, 224), batch_size=32,
        label_mode="int", shuffle=False
    )
    names = ds.class_names
    y_true = np.concatenate([y.numpy() for _, y in ds])
    probs = model.predict(ds)
    y_pred = probs.argmax(axis=1)
    report = classification_report(y_true, y_pred, target_names=names,
                                   output_dict=True, zero_division=0)
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{args.model}_classification_report.json", "w") as f:
        json.dump(report, f, indent=2)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=names)
    disp.plot(xticks_rotation=30)
    plt.tight_layout()
    plt.savefig(f"results/{args.model}_confusion_matrix.png", dpi=160)
    plt.close()

    # Plot learning curves if training history exists.
    hp = Path(f"results/{args.model}_history.json")
    if hp.exists():
        hist = json.loads(hp.read_text())
        for metric in ("accuracy", "loss"):
            if metric in hist and f"val_{metric}" in hist:
                plt.plot(hist[metric], label=f"train_{metric}")
                plt.plot(hist[f"val_{metric}"], label=f"val_{metric}")
                plt.xlabel("Epoch"); plt.ylabel(metric); plt.legend()
                plt.tight_layout()
                plt.savefig(f"results/{args.model}_{metric}_curve.png", dpi=160)
                plt.close()

    # Save up to 10 wrong predictions for the required error analysis.
    wrong = np.where(y_true != y_pred)[0][:10]
    with open(f"results/{args.model}_failure_cases.txt", "w") as f:
        f.write("Index, actual, predicted, predicted_probabilities\\n")
        for i in wrong:
            f.write(f"{int(i)}, {names[int(y_true[i])]}, {names[int(y_pred[i])]}, "
                    f"{np.round(probs[i], 4).tolist()}\\n")
    print(classification_report(y_true, y_pred, target_names=names, zero_division=0))
    print("Evaluation files saved under results/")

if __name__ == "__main__":
    main()
