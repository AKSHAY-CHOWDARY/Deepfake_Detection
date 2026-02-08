import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.video_dataset import VideoDataset
from src.model import FrozenCNN, CNN_Proto_Attention
from src.logger import setup_logger


def train_proto_attention():
    logger = setup_logger("Stage4_SpatialProtoAttention")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------- Dataset --------
    dataset = VideoDataset("dataset/train", frames_per_video=12)
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    # -------- Model --------
    cnn = FrozenCNN("checkpoints/frame_cnn_epoch_12.pth").to(device)
    model = CNN_Proto_Attention(cnn, num_prototypes=40).to(device)

    logger.info("Training Stage-4 Spatial Prototype Attention from scratch")

    # -------- Optimizer & Loss --------
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3   # higher LR is important for prototype learning
    )

    criterion = nn.CrossEntropyLoss()

    EPOCHS = 25

    # -------- Training loop --------
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0

        for videos, labels in loader:
            videos = videos.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs, _, _ = model(videos)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        logger.info(f"Epoch {epoch:02d} | Avg Loss {avg_loss:.4f}")

        torch.save(
            model.state_dict(),
            f"checkpoints/video_proto_attention_epoch_{epoch}.pth"
        )

    logger.info("Stage-4 Spatial Prototype Attention training completed")


if __name__ == "__main__":
    train_proto_attention()
