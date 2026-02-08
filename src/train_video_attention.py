import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.video_dataset import VideoDataset
from src.model import FrozenCNN, CNN_Attention
from src.logger import setup_logger

def train_attention():
    logger = setup_logger("Stage3_Attention")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = VideoDataset("dataset/train", frames_per_video=12)
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    cnn = FrozenCNN("checkpoints/frame_cnn_epoch_12.pth").to(device)
    model = CNN_Attention(cnn).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    EPOCHS = 6

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0

        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs, _ = model(videos)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        logger.info(f"Epoch {epoch} | Avg Loss {avg_loss:.4f}")

        torch.save(
            model.state_dict(),
            f"checkpoints/video_attention_epoch_{epoch}.pth"
        )

    logger.info("Stage-3 Attention training completed")

if __name__ == "__main__":
    train_attention()
 