from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ============================================================
# Project setup
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from configs.config import (
    FACE_IMAGE_SIZE,
    FFPP_SPLIT_MANIFEST_PATH,
)


# ============================================================
# Configuration
# ============================================================

SEQUENCE_LENGTH = 10


# ============================================================
# IMPORTANT
#
# Keep preprocessing consistent with the EfficientNet
# baseline checkpoint that we already trained.
# ============================================================

SEQUENCE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(
            (
                FACE_IMAGE_SIZE,
                FACE_IMAGE_SIZE,
            )
        ),

        transforms.ToTensor(),

        # Use ImageNet normalization to match EfficientNet-B0
        # pretrained weights (same as CNN training dataset.py)
        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406,
            ],
            std=[
                0.229,
                0.224,
                0.225,
            ],
        ),
    ]
)


# ============================================================
# Sequence dataset
# ============================================================

class FFPPSequenceDataset(Dataset):
    """
    FaceForensics++ sequence dataset for the hybrid model.

    Instead of returning one face crop, this dataset returns
    an ordered sequence of face crops belonging to the SAME
    video.

    Output:

        frames:
            [sequence_length, 3, H, W]

        label:
            0 = Real
            1 = Fake

    Example:

        [10, 3, 299, 299], 1
    """

    def __init__(
        self,
        split: str,
        sequence_length: int = SEQUENCE_LENGTH,
        manifest_path: Path = FFPP_SPLIT_MANIFEST_PATH,
    ) -> None:

        if split not in {
            "train",
            "val",
            "test",
        }:

            raise ValueError(
                "split must be "
                "'train', 'val', or 'test'"
            )

        self.split = split
        self.sequence_length = sequence_length

        # ====================================================
        # Load manifest
        # ====================================================

        if not manifest_path.exists():

            raise FileNotFoundError(
                f"Manifest not found: "
                f"{manifest_path}"
            )

        dataframe = pd.read_csv(
            manifest_path
        )

        required_columns = {
            "split",
            "label",
            "face_path",
            "video_id",
        }

        missing_columns = (
            required_columns
            - set(dataframe.columns)
        )

        if missing_columns:

            raise ValueError(
                "Manifest is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        # ====================================================
        # Select requested split only
        # ====================================================

        dataframe = (
            dataframe[
                dataframe["split"] == split
            ]
            .copy()
            .reset_index(drop=True)
        )

        if dataframe.empty:

            raise RuntimeError(
                f"No samples found for split: "
                f"{split}"
            )

        # ====================================================
        # Determine frame ordering column
        # ====================================================

        if "frame_index" in dataframe.columns:

            self.order_column = "frame_index"

        elif "sample_number" in dataframe.columns:

            self.order_column = "sample_number"

        else:

            # If neither exists, preserve manifest order.
            dataframe["_manifest_order"] = range(
                len(dataframe)
            )

            self.order_column = "_manifest_order"

        # ====================================================
        # Build sequence list
        # ====================================================

        self.sequences = []

        grouped_videos = dataframe.groupby(
            "video_id",
            sort=False,
        )

        skipped_videos = 0

        for video_id, video_dataframe in grouped_videos:

            video_dataframe = (
                video_dataframe
                .sort_values(
                    self.order_column
                )
                .reset_index(drop=True)
            )

            # ------------------------------------------------
            # All frames in one sequence MUST share one label
            # ------------------------------------------------

            labels = (
                video_dataframe[
                    "label"
                ]
                .astype(int)
                .unique()
            )

            if len(labels) != 1:

                raise RuntimeError(
                    f"Video {video_id} contains "
                    f"multiple labels: {labels}"
                )

            label = int(
                labels[0]
            )

            number_of_frames = len(
                video_dataframe
            )

            # ------------------------------------------------
            # Need at least sequence_length frames
            # ------------------------------------------------

            if (
                number_of_frames
                <
                sequence_length
            ):

                skipped_videos += 1
                continue

            # ------------------------------------------------
            # Split video into non-overlapping sequences
            #
            # Example with 30 frames:
            #
            # 0-9
            # 10-19
            # 20-29
            #
            # This avoids generating huge numbers of almost
            # identical overlapping sequences.
            # ------------------------------------------------

            for start_index in range(
                0,
                number_of_frames
                - sequence_length
                + 1,
                sequence_length,
            ):

                end_index = (
                    start_index
                    +
                    sequence_length
                )

                sequence_dataframe = (
                    video_dataframe
                    .iloc[
                        start_index:end_index
                    ]
                )

                face_paths = (
                    sequence_dataframe[
                        "face_path"
                    ]
                    .astype(str)
                    .tolist()
                )

                self.sequences.append(
                    {
                        "video_id":
                            str(video_id),

                        "label":
                            label,

                        "face_paths":
                            face_paths,

                        "start_index":
                            start_index,
                    }
                )

        # ====================================================
        # Dataset statistics
        # ====================================================

        if not self.sequences:

            raise RuntimeError(
                f"No valid {sequence_length}-frame "
                f"sequences could be created "
                f"for split '{split}'."
            )

        real_sequences = sum(
            1
            for sequence in self.sequences
            if sequence["label"] == 0
        )

        fake_sequences = sum(
            1
            for sequence in self.sequences
            if sequence["label"] == 1
        )

        print(
            f"{split.upper()} SEQUENCE dataset loaded"
        )

        print(
            f"Sequence length: "
            f"{sequence_length}"
        )

        print(
            f"Total sequences: "
            f"{len(self.sequences)}"
        )

        print(
            f"Real sequences: "
            f"{real_sequences}"
        )

        print(
            f"Fake sequences: "
            f"{fake_sequences}"
        )

        print(
            f"Videos skipped "
            f"(< {sequence_length} frames): "
            f"{skipped_videos}"
        )


    # ========================================================
    # Dataset length
    # ========================================================

    def __len__(
        self,
    ) -> int:

        return len(
            self.sequences
        )


    # ========================================================
    # Get sequence
    # ========================================================

    def __getitem__(
        self,
        index: int,
    ):

        sequence = (
            self.sequences[index]
        )

        frame_tensors = []

        for face_path_string in (
            sequence["face_paths"]
        ):

            face_path = Path(
                face_path_string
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

            with Image.open(
                image_path
            ) as image:

                image = image.convert(
                    "RGB"
                )

                image_tensor = (
                    SEQUENCE_TRANSFORM(
                        image
                    )
                )

            frame_tensors.append(
                image_tensor
            )

        # ----------------------------------------------------
        # List of 10 [3,H,W] images
        #
        # becomes
        #
        # [10,3,H,W]
        # ----------------------------------------------------

        frames = torch.stack(
            frame_tensors,
            dim=0,
        )

        label = torch.tensor(
            sequence["label"],
            dtype=torch.long,
        )

        return (
            frames,
            label,
        )


# ============================================================
# Standalone test
# ============================================================

if __name__ == "__main__":

    print(
        "\nTesting FF++ sequence dataset..."
    )

    print(
        "=" * 60
    )

    dataset = FFPPSequenceDataset(
        split="train",
        sequence_length=10,
    )

    frames, label = dataset[0]

    print(
        "\nFIRST SEQUENCE"
    )

    print(
        "=" * 60
    )

    print(
        f"Sequence tensor shape: "
        f"{frames.shape}"
    )

    print(
        f"Label number: "
        f"{label.item()}"
    )

    print(
        "Label name: "
        f"{'Real' if label.item() == 0 else 'Fake'}"
    )

    print(
        f"Video ID: "
        f"{dataset.sequences[0]['video_id']}"
    )

    print(
        f"Number of frames: "
        f"{frames.shape[0]}"
    )

    expected_shape = (
        10,
        3,
        FACE_IMAGE_SIZE,
        FACE_IMAGE_SIZE,
    )

    if (
        tuple(frames.shape)
        ==
        expected_shape
    ):

        print(
            "\nRESULT: Sequence dataset "
            "test PASSED"
        )

    else:

        raise RuntimeError(
            "Unexpected sequence shape. "
            f"Expected {expected_shape}, "
            f"received "
            f"{tuple(frames.shape)}."
        )