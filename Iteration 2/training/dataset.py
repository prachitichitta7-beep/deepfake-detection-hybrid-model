from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ============================================================
# Make project root importable
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from configs.config import (  # noqa: E402
    FACE_IMAGE_SIZE,
    FFPP_SPLIT_MANIFEST_PATH,
)


# ============================================================
# ImageNet normalization
# ============================================================

# EfficientNet-B0 is initialized using ImageNet pretrained
# weights, so the input images should use the same
# normalization statistics.

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406,
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225,
]


# ============================================================
# Training transforms
# ============================================================

TRAIN_TRANSFORM = transforms.Compose(
    [
        # Keep the face resolution used throughout the project.
        transforms.Resize(
            (
                FACE_IMAGE_SIZE,
                FACE_IMAGE_SIZE,
            )
        ),

        # Horizontal flipping is safe for facial deepfake
        # classification and gives the model more variation.
        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        # Mild colour variation helps reduce dependence on
        # dataset-specific lighting and colour statistics.
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.02,
        ),

        # Very small geometric variations.
        # Keep these conservative because deepfake detection
        # relies on subtle facial artefacts.
        transforms.RandomAffine(
            degrees=5,
            translate=(
                0.02,
                0.02,
            ),
            scale=(
                0.95,
                1.05,
            ),
        ),

        transforms.ToTensor(),

        # Match ImageNet-pretrained EfficientNet-B0.
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ]
)


# ============================================================
# Validation / test transforms
# ============================================================

EVAL_TRANSFORM = transforms.Compose(
    [
        # Validation and test data must NOT contain random
        # augmentation.
        transforms.Resize(
            (
                FACE_IMAGE_SIZE,
                FACE_IMAGE_SIZE,
            )
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ]
)


# ============================================================
# FaceForensics++ Dataset
# ============================================================

class FFPPDataset(Dataset):
    """
    FaceForensics++ face-crop dataset.

    Reads ffpp_split_manifest.csv and returns:

        image tensor
        label

    Labels:
        0 = REAL
        1 = FAKE
    """

    def __init__(
        self,
        split: str,
        manifest_path: Path = FFPP_SPLIT_MANIFEST_PATH,
    ) -> None:

        # ----------------------------------------------------
        # Validate split
        # ----------------------------------------------------

        valid_splits = {
            "train",
            "val",
            "test",
        }

        if split not in valid_splits:
            raise ValueError(
                "split must be "
                "'train', 'val', or 'test'"
            )

        self.split = split

        # ----------------------------------------------------
        # Validate manifest
        # ----------------------------------------------------

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found: "
                f"{manifest_path}"
            )

        dataframe = pd.read_csv(
            manifest_path
        )

        required_columns = {
            "face_path",
            "label",
            "split",
        }

        missing_columns = (
            required_columns
            - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                "Manifest is missing required "
                f"columns: "
                f"{sorted(missing_columns)}"
            )

        # ----------------------------------------------------
        # Select requested split
        # ----------------------------------------------------

        self.dataframe = (
            dataframe[
                dataframe["split"] == split
            ]
            .reset_index(drop=True)
        )

        if self.dataframe.empty:
            raise RuntimeError(
                f"No samples found for "
                f"split: {split}"
            )

        # ----------------------------------------------------
        # Select transforms
        # ----------------------------------------------------

        if split == "train":
            self.transform = TRAIN_TRANSFORM

        else:
            self.transform = EVAL_TRANSFORM

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        real_count = int(
            (
                self.dataframe["label"] == 0
            ).sum()
        )

        fake_count = int(
            (
                self.dataframe["label"] == 1
            ).sum()
        )

        print(
            f"{split.upper()} dataset loaded"
        )

        print(
            f"Total face crops: "
            f"{len(self.dataframe)}"
        )

        print(
            f"Real: {real_count}"
        )

        print(
            f"Fake: {fake_count}"
        )

        if split == "train":
            print(
                "Transforms: "
                "ImageNet normalization "
                "+ training augmentation"
            )

        else:
            print(
                "Transforms: "
                "ImageNet normalization "
                "(no augmentation)"
            )


    # ========================================================
    # Dataset length
    # ========================================================

    def __len__(
        self,
    ) -> int:

        return len(
            self.dataframe
        )


    # ========================================================
    # Load one sample
    # ========================================================

    def __getitem__(
        self,
        index: int,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:

        row = (
            self.dataframe
            .iloc[index]
        )

        # ----------------------------------------------------
        # Resolve image path
        # ----------------------------------------------------

        face_path = Path(
            str(
                row["face_path"]
            )
        )

        if face_path.is_absolute():

            image_path = face_path

        else:

            image_path = (
                PROJECT_ROOT
                / face_path
            )

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found: "
                f"{image_path}"
            )

        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )

            image = self.transform(
                image
            )

        # ----------------------------------------------------
        # Binary label
        # ----------------------------------------------------

        label = torch.tensor(
            int(
                row["label"]
            ),
            dtype=torch.long,
        )

        return image, label


# ============================================================
# Quick dataset test
# ============================================================

if __name__ == "__main__":

    print(
        "\nTesting FaceForensics++ dataset loader..."
    )

    dataset = FFPPDataset(
        split="train"
    )

    image, label = (
        dataset[0]
    )

    print(
        "\nDATASET TEST"
    )

    print(
        "=" * 50
    )

    print(
        f"Number of samples: "
        f"{len(dataset)}"
    )

    print(
        f"Image shape: "
        f"{image.shape}"
    )

    print(
        f"Image dtype: "
        f"{image.dtype}"
    )

    print(
        f"Label: "
        f"{label.item()}"
    )

    print(
        f"Tensor minimum: "
        f"{image.min().item():.4f}"
    )

    print(
        f"Tensor maximum: "
        f"{image.max().item():.4f}"
    )

    print(
        "\nRESULT: "
        "Dataset loader PASSED"
    )