"""Train one model: ann, cnn, or mobilenetv2."""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from src.models import build_ann, build_cnn, build_mobilenetv2

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

def load_split(folder, shuffle):
    ds = keras.utils.image_dataset_from_directory(
        folder, image_size=(224, 224), batch_size=32,
        label_mode="int", shuffle=shuffle, seed=SEED
    )
    return ds.prefetch(tf.data.AUTOTUNE)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ann", "cnn", "mobilenetv2"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    train_ds = load_split("data/processed/train", True)
    val_ds = load_split("data/processed/val", False)
    class_names = train_ds.class_names
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    builders = {"ann": build_ann, "cnn": build_cnn, "mobilenetv2": build_mobilenetv2}
    model = builders[args.model]()
    model.compile(optimizer=keras.optimizers.Adam(),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(f"models/{args.model}.keras",
                                        monitor="val_loss", save_best_only=True),
    ]
    start = time.time()
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=args.epochs, callbacks=callbacks)
    elapsed = time.time() - start
    model.save(f"models/{args.model}.keras")
    with open(f"results/{args.model}_history.json", "w") as f:
        json.dump({k: [float(v) for v in vals]
                   for k, vals in history.history.items()}, f, indent=2)
    with open(f"results/{args.model}_metadata.json", "w") as f:
        json.dump({"model": args.model, "class_names": class_names,
                   "training_seconds": elapsed, "epochs_run": len(history.epoch),
                   "seed": SEED}, f, indent=2)
    print("Training seconds:", round(elapsed, 2))
    print("Class order:", class_names)

if __name__ == "__main__":
    main()
