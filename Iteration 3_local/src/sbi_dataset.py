import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.sbi import generate_sbi


class SBIAppliedDataset(Dataset):
    def __init__(self, base_dataset, transform=None, sbi_prob=0.5):
        self.base = base_dataset
        self.transform = transform
        self.sbi_prob = sbi_prob

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        image_path, label, dataset_name = self.base.samples[idx]
        img = Image.open(image_path).convert("RGB")

        if label == 0 and random.random() < self.sbi_prob:
            img_np = np.array(img)
            blended_np = generate_sbi(img_np)
            img = Image.fromarray(blended_np)
            label = 1

        if self.transform is not None:
            img = self.transform(img)

        return img, label, dataset_name