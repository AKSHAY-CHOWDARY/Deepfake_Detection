import os
import random
import shutil

random.seed(42)

REAL_DIR = "real"
FAKE_DIR = "fake"
OUT_DIR = "dataset"

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

def split_and_copy(src_dir, label):
    files = [f for f in os.listdir(src_dir) if f.endswith(".mp4")]
    random.shuffle(files)

    n = len(files)
    train_n = int(n * TRAIN_RATIO)
    val_n = int(n * VAL_RATIO)

    splits = {
        "train": files[:train_n],
        "val": files[train_n:train_n + val_n],
        "test": files[train_n + val_n:]
    }

    for split, split_files in splits.items():
        dst = os.path.join(OUT_DIR, split, label)
        os.makedirs(dst, exist_ok=True)

        for f in split_files:
            shutil.copy(
                os.path.join(src_dir, f),
                os.path.join(dst, f)
            )

    print(f"{label.upper()} → Train: {len(splits['train'])}, "
          f"Val: {len(splits['val'])}, "
          f"Test: {len(splits['test'])}")

if __name__ == "__main__":
    split_and_copy(REAL_DIR, "real")
    split_and_copy(FAKE_DIR, "fake")
