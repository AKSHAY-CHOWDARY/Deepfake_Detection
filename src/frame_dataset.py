import os
import cv2
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class FrameDataset(Dataset):
    def __init__(self, root_dir, logger):
        self.samples = []
        self.logger = logger

        for label, cls in enumerate(["real", "fake"]):
            class_dir = os.path.join(root_dir, cls)
            for vid in os.listdir(class_dir):
                self.samples.append(
                    (os.path.join(class_dir, vid), label)
                )

        self.logger.info(
            f"FrameDataset loaded with {len(self.samples)} videos from {root_dir}"
        )

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path, label = self.samples[idx]

        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count <= 0:
            self.logger.warning(f"Invalid video: {video_path}")
            frame = torch.zeros(3, 224, 224)
        else:
            frame_id = random.randint(0, frame_count - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if not ret:
                frame = torch.zeros(3, 224, 224)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = self.transform(frame)

        cap.release()
        return frame, torch.tensor(label)
