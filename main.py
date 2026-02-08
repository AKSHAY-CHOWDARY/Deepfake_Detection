# from torch.utils.data import DataLoader
# from src.dataset import VideoDataset
# from src.model import ExplaNET
# from train_frame import train
# from src.evaluate import evaluate
# from src.utils import set_seed, get_device, load_checkpoint
# import torch
# import os

# def main():
#     set_seed(42)
#     device = get_device()

#     dataset = VideoDataset("dataset")
#     loader = DataLoader(dataset, batch_size=2, shuffle=True)

#     model = ExplaNET().to(device)
#     optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

#     start_epoch = 0
#     checkpoint_path = "checkpoints/explanet_epoch_5.pth"

#     # 🔥 RESUME LOGIC
#     if os.path.exists(checkpoint_path):
#         model, optimizer, start_epoch = load_checkpoint(
#             model, optimizer, checkpoint_path, device
#         )

#     train(
#         model=model,
#         loader=loader,
#         device=device,
#         epochs=10,
#         save_dir="checkpoints",
#         optimizer=optimizer,
#         start_epoch=start_epoch
#     )

#     evaluate(model, loader, device)

# if __name__ == "__main__":
#     main()

from src.utils import prepare_dataset

prepare_dataset(
    real_dir="CelebReal",
    fake_dir="CelebSynthesis",
    out_dir="dataset"
)
