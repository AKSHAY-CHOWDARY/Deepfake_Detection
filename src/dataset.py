import os, cv2, torch
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 224
NUM_FRAMES = 16

class VideoDataset(Dataset):
    def __init__(self, root_dir):
        self.samples = []
        for label, cls in enumerate(["real", "fake"]):
            for vid in os.listdir(os.path.join(root_dir, cls)):
                self.samples.append((os.path.join(root_dir, cls, vid), label))

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],
                                 [0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video, label = self.samples[idx]
        cap = cv2.VideoCapture(video)
        frames = []

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, total-1, NUM_FRAMES).astype(int)

        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(self.transform(frame))

        cap.release()
        return torch.stack(frames), torch.tensor(label)
