import os
import random
from collections import Counter

import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from PIL import Image


class MultiSequenceDataset(Dataset):
    def __init__(self, dataset_roots, split, sequence_length=8, transform=None, deterministic=False):
        self.transform = transform
        self.sequence_length = sequence_length
        self.deterministic = deterministic
        self.videos = []

        for dataset_name, root in dataset_roots.items():
            for label_name, label in [("real", 0), ("fake", 1)]:
                label_dir = os.path.join(root, split, label_name)
                if not os.path.isdir(label_dir):
                    continue
                for video_id in os.listdir(label_dir):
                    video_dir = os.path.join(label_dir, video_id)
                    if not os.path.isdir(video_dir):
                        continue
                    frames = sorted(
                        os.path.join(video_dir, f)
                        for f in os.listdir(video_dir)
                        if f.lower().endswith((".jpg", ".png"))
                    )
                    if frames:
                        self.videos.append((frames, label, dataset_name))

    def __len__(self):
        return len(self.videos)

    def _sample_frames(self, frame_paths):
        n = len(frame_paths)
        k = self.sequence_length
        if n >= k:
            if self.deterministic:
                idxs = [round(i * (n - 1) / (k - 1)) for i in range(k)] if k > 1 else [0]
            else:
                idxs = sorted(random.sample(range(n), k))
            return [frame_paths[i] for i in idxs]
        return frame_paths + [frame_paths[-1]] * (k - n)

    def __getitem__(self, idx):
        frame_paths, label, dataset_name = self.videos[idx]
        paths = self._sample_frames(frame_paths)
        frames = []
        for p in paths:
            img = Image.open(p).convert("RGB")
            if self.transform:
                img = self.transform(img)
            frames.append(img)
        seq = torch.stack(frames, dim=0)
        return seq, label, dataset_name

    def make_balanced_sampler(self):
        counts = Counter(v[2] for v in self.videos)
        weights = [1.0 / counts[v[2]] for v in self.videos]
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)