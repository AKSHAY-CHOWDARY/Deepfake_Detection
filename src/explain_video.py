import os
import cv2
import torch
import numpy as np

from src.model import FrozenCNN, CNN_Proto_Attention
from src.video_dataset import extract_frames

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FRAMES = 12


def normalize_map(x):
    x = x - x.min()
    x = x / (x.max() + 1e-8)
    return x


def explain(video_path, save_dir="results/explanations"):
    os.makedirs(save_dir, exist_ok=True)

    # ---------------- Load model ----------------
    cnn = FrozenCNN("checkpoints/frame_cnn_epoch_12.pth").to(DEVICE)

    model = CNN_Proto_Attention(
        cnn,
        num_prototypes=40
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            "checkpoints/video_proto_attention_epoch_12.pth",
            map_location=DEVICE
        )
    )
    model.eval()

    # ---------------- Extract frames ----------------
    frames_tensor, raw_frames, frame_indices = extract_frames(
        video_path, FRAMES
    )
    frames_tensor = frames_tensor.unsqueeze(0).to(DEVICE)

    # ---------------- Forward pass ----------------
    with torch.no_grad():
        outputs, attn_weights, proto_sim = model(frames_tensor)

    # ---------------- Prediction ----------------
    pred_class = torch.argmax(outputs, dim=1).item()
    pred_label = "FAKE" if pred_class == 1 else "REAL"

    print("\nPrediction:", pred_label)

    # ---------------- Temporal attention ----------------
    attn = attn_weights.squeeze().cpu().numpy()
    top_frames = np.argsort(attn)[-3:][::-1]

    print("Top attended frames:", top_frames.tolist())

    # ---------------- Prototype tensor ----------------
    proto_sim = proto_sim.detach().cpu()   # (1, T, K, H, W)
    B, T, K, H, W = proto_sim.shape

    # ---------------- Select most influential prototype ----------------
    proto_scores = proto_sim.mean(dim=(0, 1, 3, 4))  # (K,)
    top_proto = int(torch.argmax(proto_scores).item())

    print("Most activated prototype:", top_proto)

    # ---------------- Class-aware weighting ----------------
    class_weight = model.classifier.weight[pred_class, top_proto].detach().cpu()

    # ---------------- Generate side-by-side explanations ----------------
    for i in top_frames:
        # Original frame
        original = cv2.resize(raw_frames[i], (224, 224))

        # Prototype spatial map
        proto_map = proto_sim[0, i, top_proto]
        proto_map = proto_map * class_weight

        proto_map = normalize_map(proto_map)
        proto_map = cv2.resize(proto_map.numpy(), (224, 224))

        heatmap = cv2.applyColorMap(
            np.uint8(255 * proto_map),
            cv2.COLORMAP_JET
        )

        explained = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

        # -------- SIDE BY SIDE --------
        combined = np.hstack((original, explained))

        idx = frame_indices[i]
        out_path = f"{save_dir}/frame_{idx}_{pred_label}_proto_{top_proto}.jpg"

        cv2.imwrite(out_path, combined)

    print("Side-by-side explanation images saved to:", save_dir)

# --------------------------------------------------
# Run
# --------------------------------------------------
if __name__ == "__main__":
    explain(r"C:\\Users\\kvaks\\Downloads\\fake-agotmizucf-0.mp4")
