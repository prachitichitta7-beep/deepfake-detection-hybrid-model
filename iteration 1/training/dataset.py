from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class DeepfakeDataset(Dataset):

    def __init__(self, root_dir, transform=None):

        self.root_dir = Path(root_dir)

        self.images = []
        self.labels = []

        # ----------------------------------------------------
        # Find fake images recursively
        # ----------------------------------------------------
        fake_dir = self.root_dir / "fake"

        if fake_dir.exists():
            fake_images = sorted(fake_dir.rglob("*.jpg"))

            self.images.extend(fake_images)
            self.labels.extend([1] * len(fake_images))

        # ----------------------------------------------------
        # Find real images recursively
        # ----------------------------------------------------
        real_dir = self.root_dir / "real"

        if real_dir.exists():
            real_images = sorted(real_dir.rglob("*.jpg"))

            self.images.extend(real_images)
            self.labels.extend([0] * len(real_images))

        # ----------------------------------------------------
        # Image transformation
        # ----------------------------------------------------
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transform

        print(f"\nDataset loaded from: {self.root_dir}")
        print(f"Total images: {len(self.images)}")
        print(f"Fake images: {sum(self.labels)}")
        print(f"Real images: {len(self.labels) - sum(self.labels)}")

        if len(self.images) == 0:
            raise RuntimeError(
                f"No JPG images were found inside {self.root_dir}. "
                "Check the dataset path and folder structure."
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]
        label = self.labels[index]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image = self.transform(image)

        except Exception as error:
            raise RuntimeError(
                f"Could not load image: {image_path}"
            ) from error

        label = torch.tensor(
            label,
            dtype=torch.long,
        )

        return image, label