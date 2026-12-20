"""Convert Cheng Figshare MAT files into patient-aware train/val/test folders."""
from pathlib import Path
import random
import numpy as np
from scipy.io import loadmat
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
SIZE = (224, 224)
RAW = Path("data/raw")
OUT = Path("data/processed")
LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}

def read_mat_records():
    records = []
    for path in sorted(RAW.glob("*.mat")):
        try:
            mat = loadmat(path, squeeze_me=True, struct_as_record=False)
            if "cjdata" not in mat:
                continue
            cj = mat["cjdata"]
            image = np.asarray(cj.image)
            label = int(np.asarray(cj.label).squeeze())
            pid_value = getattr(cj, "PID", None)
            pid = str(np.asarray(pid_value).squeeze()) if pid_value is not None else path.stem
            if label in LABELS and image.size:
                records.append((image, label, pid, path.name))
        except Exception as exc:
            print(f"Skipped {path.name}: {exc}")
    return records

def normalize_image(arr):
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr)
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        arr = (arr - lo) / (hi - lo)
    else:
        arr = np.zeros_like(arr)
    arr = (arr * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB").resize(SIZE)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = read_mat_records()
    if not records:
        raise RuntimeError(
            "No cjdata records found. Inspect the downloaded Figshare files and adapt "
            "the loader to their actual format; do not proceed with an empty dataset."
        )
    labels = np.array([r[1] for r in records])
    groups = np.array([r[2] for r in records])
    print("Images:", len(records))
    print("Class counts:", {LABELS[k]: int((labels == k).sum()) for k in LABELS})
    print("Unique patient IDs:", len(set(groups.tolist())))

    # 15% test, then 15% of total validation (0.15/0.85 of remaining).
    first = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    trainval_idx, test_idx = next(first.split(np.zeros(len(records)), labels, groups))
    remaining_groups = groups[trainval_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=SEED)
    tr_rel, val_rel = next(second.split(
        np.zeros(len(trainval_idx)), labels[trainval_idx], remaining_groups
    ))
    split_indices = {
        "train": trainval_idx[tr_rel],
        "val": trainval_idx[val_rel],
        "test": test_idx,
    }
    for split, indices in split_indices.items():
        for idx in indices:
            image, label, pid, source = records[idx]
            folder = OUT / split / LABELS[label]
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{idx:05d}_{Path(source).stem}.png"
            normalize_image(image).save(target)
    print("Saved splits to", OUT)
    for split, indices in split_indices.items():
        print(split, len(indices), "images;", len(set(groups[indices].tolist())), "patients")

if __name__ == "__main__":
    main()
