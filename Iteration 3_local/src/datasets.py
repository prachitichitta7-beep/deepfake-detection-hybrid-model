import os
from collections import Counter
from torch.utils.data import Dataset, WeightedRandomSampler
from PIL import Image


class FrameDataset(Dataset):
    def __init__(self, root, split, transform=None):
        self.samples = []
        self.transform = transform
        for label_name, label in [("real", 0), ("fake", 1)]:
            label_dir = os.path.join(root, split, label_name)
            if not os.path.isdir(label_dir):
                continue
            for video_id in os.listdir(label_dir):
                video_dir = os.path.join(label_dir, video_id)
                if not os.path.isdir(video_dir):
                    continue
                for fname in os.listdir(video_dir):
                    if fname.lower().endswith((".jpg", ".png")):
                        self.samples.append((os.path.join(video_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class MultiFrameDataset(Dataset):
    def __init__(self, dataset_roots, split, transform=None):
        self.transform = transform
        self.samples = []

        for dataset_name, root in dataset_roots.items():
            for label_name, label in [("real", 0), ("fake", 1)]:
                label_dir = os.path.join(root, split, label_name)
                if not os.path.isdir(label_dir):
                    continue
                for video_id in os.listdir(label_dir):
                    video_dir = os.path.join(label_dir, video_id)
                    if not os.path.isdir(video_dir):
                        continue
                    for fname in os.listdir(video_dir):
                        if fname.lower().endswith((".jpg", ".png")):
                            self.samples.append((os.path.join(video_dir, fname), label, dataset_name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, _dataset_name = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def make_balanced_sampler(self):
        counts = Counter(name for _, _, name in self.samples)
        weights = [1.0 / counts[name] for _, _, name in self.samples]
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)