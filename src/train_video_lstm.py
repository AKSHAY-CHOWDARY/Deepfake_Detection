import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.video_dataset import VideoDataset
from src.model import FrozenCNN, CNN_LSTM
from src.logger import setup_logger

def train_video():
    logger = setup_logger("Stage2_LSTM")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("using device", device)

    dataset = VideoDataset("dataset/train")
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    cnn = FrozenCNN("checkpoints/frame_cnn_epoch_12.pth").to(device)
    model = CNN_LSTM(cnn).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 16):
        model.train()
        total_loss = 0

        for videos, labels in loader:
            videos, labels = videos.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(videos)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        logger.info(
            f"Epoch {epoch} | Avg Loss {total_loss/len(loader):.4f}"
        )

        torch.save(
            model.state_dict(),
            f"checkpoints/video_lstm_epoch_{epoch}.pth"
        )

if __name__ == "__main__":
    train_video()
