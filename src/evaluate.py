import torch
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def evaluate(model, loader, device):
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for clips, labels in loader:
            clips = clips.to(device)
            outputs = model(clips)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["Real", "Fake"])

    print(f"\nAccuracy: {acc:.4f}")
    print("Confusion Matrix:\n", cm)
    print("Classification Report:\n", report)

    return acc, cm, report
