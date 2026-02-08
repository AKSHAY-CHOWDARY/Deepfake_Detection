import os, cv2, random
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class VideoDataset(Dataset):
    def __init__(self, root_dir, frames_per_video=16):
        self.samples = []
        self.frames_per_video = frames_per_video

        for label, cls in enumerate(["real", "fake"]):
            class_dir = os.path.join(root_dir, cls)
            for vid in os.listdir(class_dir):
                self.samples.append((os.path.join(class_dir, vid), label))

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
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # indices = sorted(random.sample(range(total), self.frames_per_video))
        if total >= self.frames_per_video:
            indices = sorted(random.sample(range(total), self.frames_per_video))
        else:
            # Not enough frames → repeat frames
            indices = list(range(total))
            while len(indices) < self.frames_per_video:
                indices.append(random.choice(indices))
            indices = sorted(indices)

        frames = []

        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                frame = torch.zeros(3, 224, 224)
            else:
                frame = self.transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(frame)

        cap.release()
        return torch.stack(frames), torch.tensor(label)

def extract_frames(video_path, frames_per_video=12):
    """
    Utility function to extract frames from a video
    Used for explanation / visualization
    """
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total >= frames_per_video:
        indices = sorted(random.sample(range(total), frames_per_video))
    else:
        indices = list(range(total))
        while len(indices) < frames_per_video:
            indices.append(random.choice(indices))
        indices = sorted(indices)

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    frames = []
    raw_frames = []

    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue

        raw_frames.append(frame.copy())
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = transform(frame)
        frames.append(frame)

    cap.release()

    return torch.stack(frames), raw_frames, indices
