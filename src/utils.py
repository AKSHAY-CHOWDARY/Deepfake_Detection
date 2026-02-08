import torch
import random
import numpy as np
import os
import shutil


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def save_checkpoint(state, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)

def load_checkpoint(model, optimizer, filename, device):
    checkpoint = torch.load(filename, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    start_epoch = checkpoint["epoch"]
    print(f"Resumed training from epoch {start_epoch}")
    return model, optimizer, start_epoch


def prepare_dataset(real_dir, fake_dir, out_dir,
                    train_ratio=0.8, val_ratio=0.1):
    random.seed(42)

    def split_and_copy(files, label):
        random.shuffle(files)
        n = len(files)
        train_n = int(n * train_ratio)
        val_n = int(n * val_ratio)

        splits = {
            "train": files[:train_n],
            "val": files[train_n:train_n+val_n],
            "test": files[train_n+val_n:]
        }

        for split, split_files in splits.items():
            dst = os.path.join(out_dir, split, label)
            os.makedirs(dst, exist_ok=True)
            for f in split_files:
                shutil.copy(f, dst)

    split_and_copy(
        [os.path.join(real_dir, f) for f in os.listdir(real_dir)],
        "real"
    )
    split_and_copy(
        [os.path.join(fake_dir, f) for f in os.listdir(fake_dir)],
        "fake"
    )
