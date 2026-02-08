import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.frame_dataset import FrameDataset
from src.model import FrameCNN
from src.logger import setup_logger

def train_frame():
    logger = setup_logger("Stage1_FrameTraining")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    train_ds = FrameDataset("dataset/train", logger)
    val_ds = FrameDataset("dataset/val", logger)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=32, num_workers=4)

    model = FrameCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    EPOCHS = 12

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0

        for batch_idx, (frames, labels) in enumerate(train_loader):
            frames, labels = frames.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(frames)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 20 == 0:
                logger.info(
                    f"Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} | "
                    f"Loss {loss.item():.4f}"
                )

        avg_loss = running_loss / len(train_loader)
        logger.info(f"Epoch {epoch} completed | Avg Loss {avg_loss:.4f}")

        torch.save(
            model.state_dict(),
            f"checkpoints/frame_cnn_epoch_{epoch}.pth"
        )

    logger.info("Stage 1 training completed")

if __name__ == "__main__":
    train_frame()
