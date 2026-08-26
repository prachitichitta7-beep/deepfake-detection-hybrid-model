from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class DeepfakeSequenceDataset(Dataset):
    def __init__(
        self,
        root_dir,
        sequence_length=10,
        transform=None,
    ):
        self.root_dir = Path(root_dir)
        self.sequence_length = sequence_length

        self.samples = []

        class_folders = {
            "real": 0,
            "fake": 1,
        }

        for class_name, label in class_folders.items():
            class_dir = self.root_dir / class_name

            if not class_dir.exists():
                continue

            for video_folder in sorted(class_dir.iterdir()):
                if not video_folder.is_dir():
                    continue

                frame_paths = sorted(
                    video_folder.glob("*.jpg")
                )

                if len(frame_paths) == 0:
                    continue

                self.samples.append(
                    {
                        "video_folder": video_folder,
                        "frame_paths": frame_paths,
                        "label": label,
                        "class_name": class_name,
                    }
                )

        if transform is None:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((299, 299)),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.transform = transform

        real_videos = sum(
            sample["label"] == 0
            for sample in self.samples
        )

        fake_videos = sum(
            sample["label"] == 1
            for sample in self.samples
        )

        print("\nSequence dataset loaded")
        print(f"Root: {self.root_dir}")
        print(f"Total videos: {len(self.samples)}")
        print(f"Real videos: {real_videos}")
        print(f"Fake videos: {fake_videos}")
        print(f"Sequence length: {self.sequence_length}")

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No video folders found in {self.root_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def select_frame_paths(self, frame_paths):
        """
        Select frames evenly across the full video folder.
        """

        total_frames = len(frame_paths)

        if total_frames >= self.sequence_length:
            indices = torch.linspace(
                0,
                total_frames - 1,
                steps=self.sequence_length,
            ).long()

            selected_paths = [
                frame_paths[index.item()]
                for index in indices
            ]

        else:
            selected_paths = frame_paths.copy()

            while len(selected_paths) < self.sequence_length:
                selected_paths.append(
                    selected_paths[-1]
                )

        return selected_paths

    def __getitem__(self, index):
        sample = self.samples[index]

        selected_paths = self.select_frame_paths(
            sample["frame_paths"]
        )

        frames = []

        for frame_path in selected_paths:
            try:
                with Image.open(frame_path) as image:
                    image = image.convert("RGB")
                    image = self.transform(image)

                frames.append(image)

            except Exception as error:
                raise RuntimeError(
                    f"Could not load frame: {frame_path}"
                ) from error

        frame_sequence = torch.stack(
            frames,
            dim=0,
        )

        label = torch.tensor(
            sample["label"],
            dtype=torch.long,
        )

        return frame_sequence, label