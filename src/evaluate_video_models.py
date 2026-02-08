import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import numpy as np
import os

from src.video_dataset import VideoDataset
from src.model import (
    FrozenCNN,
    CNN_LSTM,
    CNN_Attention,
    CNN_Proto_Attention
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
FRAMES = 12

def evaluate(model, loader):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for videos, labels in loader:
            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(videos)

            # Handle different model outputs
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            preds = torch.argmax(outputs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary"
    )
    cm = confusion_matrix(y_true, y_pred)

    return acc, p, r, f1, cm


def main():
    test_dataset = VideoDataset(
        root_dir="dataset/test",
        frames_per_video=FRAMES
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    results = {}

    # ---------- Model 1: CNN + LSTM ----------
    cnn = FrozenCNN("checkpoints/frame_cnn_epoch_12.pth").to(DEVICE)
    lstm_model = CNN_LSTM(cnn).to(DEVICE)
    lstm_model.load_state_dict(
        torch.load("checkpoints/video_lstm_epoch_11.pth", map_location=DEVICE)
    )

    results["CNN + LSTM"] = evaluate(lstm_model, test_loader)

    # ---------- Model 2: CNN + Attention ----------
    cnn = FrozenCNN("checkpoints/frame_cnn_epoch_12.pth").to(DEVICE)
    attn_model = CNN_Attention(cnn).to(DEVICE)
    attn_model.load_state_dict(
        torch.load("checkpoints/video_attention_epoch_5.pth", map_location=DEVICE)
    )

    results["CNN + Attention"] = evaluate(attn_model, test_loader)

    # ---------- Model 3: CNN + Proto + Attention (FINAL) ----------
    cnn = FrozenCNN("checkpoints/frame_cnn_epoch_12.pth").to(DEVICE)
    proto_model = CNN_Proto_Attention(cnn, num_prototypes=40).to(DEVICE)
    proto_model.load_state_dict(
        torch.load("checkpoints/video_proto_attention_epoch_12.pth", map_location=DEVICE)
    )

    results["CNN + Proto + Attention"] = evaluate(proto_model, test_loader)

    # ---------- Print results ----------
    print("\n===== FINAL EVALUATION RESULTS =====\n")
    for name, (acc, p, r, f1, cm) in results.items():
        print(f"{name}")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {p:.4f}")
        print(f"Recall   : {r:.4f}")
        print(f"F1-score : {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)
        print("-" * 40)

if __name__ == "__main__":
    main()
