from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from configs.config import (
    FFPP_MANIFEST_PATH,
    FFPP_SPLIT_MANIFEST_PATH,
    RANDOM_SEED,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
)


def split_video_ids(
    video_ids: list[str],
    seed: int,
) -> dict[str, str]:
    """
    Split unique video IDs into train / val / test.

    All face crops from the same video inherit the same split.
    """

    rng = np.random.default_rng(seed)

    video_ids = np.array(sorted(video_ids), dtype=str)
    rng.shuffle(video_ids)

    total = len(video_ids)

    train_count = int(round(total * TRAIN_RATIO))
    val_count = int(round(total * VAL_RATIO))

    train_ids = video_ids[:train_count]
    val_ids = video_ids[
        train_count:train_count + val_count
    ]
    test_ids = video_ids[
        train_count + val_count:
    ]

    split_map = {}

    for video_id in train_ids:
        split_map[video_id] = "train"

    for video_id in val_ids:
        split_map[video_id] = "val"

    for video_id in test_ids:
        split_map[video_id] = "test"

    return split_map


def check_video_leakage(
    video_table: pd.DataFrame,
) -> None:
    """
    Check that the same method+video_id does not appear
    in more than one split.
    """

    counts = (
        video_table
        .groupby(["method", "video_id"])["split"]
        .nunique()
    )

    leaking = counts[counts > 1]

    if not leaking.empty:
        raise RuntimeError(
            f"VIDEO LEAKAGE DETECTED: "
            f"{len(leaking)} videos appear in multiple splits."
        )


def check_face_crop_leakage(
    dataframe: pd.DataFrame,
) -> None:
    """
    Check that the exact same face crop path does not
    appear in more than one split.
    """

    counts = (
        dataframe
        .groupby("face_path")["split"]
        .nunique()
    )

    leaking = counts[counts > 1]

    if not leaking.empty:
        raise RuntimeError(
            f"FACE CROP LEAKAGE DETECTED: "
            f"{len(leaking)} face crops appear in multiple splits."
        )


def main() -> None:

    print("\nFACEFORENSICS++ DATASET SPLIT")
    print("=" * 60)

    if not FFPP_MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {FFPP_MANIFEST_PATH}"
        )

    df = pd.read_csv(
        FFPP_MANIFEST_PATH,
        dtype={"video_id": str},
    )

    required_columns = {
        "method",
        "class_name",
        "video_id",
        "face_path",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # One row per unique video
    # --------------------------------------------------------

    videos = (
        df[
            ["method", "class_name", "video_id"]
        ]
        .drop_duplicates()
        .copy()
    )

    print(f"Unique videos found: {len(videos)}")

    # --------------------------------------------------------
    # Split REAL and FAKE separately
    # to keep class balance
    # --------------------------------------------------------

    real_videos = (
        videos[
            videos["class_name"] == "real"
        ]["video_id"]
        .tolist()
    )

    fake_videos = (
        videos[
            videos["class_name"] == "fake"
        ][["method", "video_id"]]
        .copy()
    )

    real_split_map = split_video_ids(
        real_videos,
        seed=RANDOM_SEED,
    )

    # Fake videos are split per manipulation method
    # so all four fake types remain represented.
    fake_split_maps = {}

    for index, method in enumerate(
        sorted(fake_videos["method"].unique())
    ):
        method_ids = (
            fake_videos[
                fake_videos["method"] == method
            ]["video_id"]
            .tolist()
        )

        fake_split_maps[method] = split_video_ids(
            method_ids,
            seed=RANDOM_SEED + index + 1,
        )

    # --------------------------------------------------------
    # Assign split to unique videos
    # --------------------------------------------------------

    def assign_video_split(row) -> str:

        if row["class_name"] == "real":
            return real_split_map[
                row["video_id"]
            ]

        return fake_split_maps[
            row["method"]
        ][
            row["video_id"]
        ]

    videos["split"] = videos.apply(
        assign_video_split,
        axis=1,
    )

    # --------------------------------------------------------
    # Give every face crop the split of its video
    # --------------------------------------------------------

    split_lookup = {
        (row.method, row.video_id): row.split
        for row in videos.itertuples()
    }

    df["split"] = df.apply(
        lambda row: split_lookup[
            (row["method"], row["video_id"])
        ],
        axis=1,
    )

    # --------------------------------------------------------
    # Leakage checks
    # --------------------------------------------------------

    check_video_leakage(videos)
    check_face_crop_leakage(df)

    duplicate_face_paths = df["face_path"].duplicated().sum()

    if duplicate_face_paths > 0:
        raise RuntimeError(
            f"DUPLICATE FACE PATHS DETECTED: "
            f"{duplicate_face_paths}"
        )

    # --------------------------------------------------------
    # Save split manifest
    # --------------------------------------------------------

    FFPP_SPLIT_MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        FFPP_SPLIT_MANIFEST_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\nVIDEO COUNTS")
    print(
        videos
        .groupby(["split", "class_name"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nFACE CROP COUNTS")
    print(
        df
        .groupby(["split", "class_name"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nLEAKAGE CHECK")
    print("Video overlap: 0")
    print("Face-crop overlap: 0")
    print("Duplicate face paths: 0")
    print("RESULT: PASSED")

    print(
        "\nSplit manifest saved to:"
    )
    print(
        FFPP_SPLIT_MANIFEST_PATH
    )


if __name__ == "__main__":
    main()