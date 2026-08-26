import csv
import random
import shutil
from pathlib import Path

from tqdm import tqdm


# ============================================================
# Configuration
# ============================================================
FACES_ROOT = Path("datasets/Celeb-DF/faces")
OUTPUT_ROOT = Path("datasets/Celeb-DF/processed")

DATASET_NAME = "Celeb-DF"

CLASS_FOLDERS = {
    "Celeb-real": "real",
    "Celeb-synthesis": "fake",
}

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42
MAX_VIDEOS_PER_CLASS = 500

# True removes old train/val/test folders before rebuilding.
CLEAN_EXISTING_SPLIT = True

MANIFEST_PATH = OUTPUT_ROOT / "split_manifest.csv"


# ============================================================
# Validation
# ============================================================
def validate_ratios() -> None:
    total = TRAIN_RATIO + VAL_RATIO + TEST_RATIO

    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            "TRAIN_RATIO + VAL_RATIO + TEST_RATIO must equal 1.0"
        )


# ============================================================
# Clean previous split
# ============================================================
def clean_existing_split() -> None:
    if not CLEAN_EXISTING_SPLIT:
        return

    for split_name in ["train", "val", "test"]:
        split_path = OUTPUT_ROOT / split_name

        if split_path.exists():
            print(f"Removing old split: {split_path}")
            shutil.rmtree(split_path)

    if MANIFEST_PATH.exists():
        MANIFEST_PATH.unlink()


# ============================================================
# Find valid video folders
# ============================================================
def find_video_folders(class_folder: Path) -> list[Path]:
    """
    Return only video folders that contain at least one JPG face image.
    """

    if not class_folder.exists():
        raise FileNotFoundError(
            f"Face folder does not exist: {class_folder}"
        )

    video_folders = []

    for folder in sorted(class_folder.iterdir()):
        if not folder.is_dir():
            continue

        if any(folder.glob("*.jpg")):
            video_folders.append(folder)

    return video_folders


# ============================================================
# Limit videos per class
# ============================================================
def limit_video_folders(
    video_folders: list[Path],
    maximum_videos: int | None,
    seed: int,
) -> list[Path]:
    """
    Select a reproducible random subset when more folders are available
    than the configured maximum.
    """

    if maximum_videos is None or len(video_folders) <= maximum_videos:
        return video_folders

    random_generator = random.Random(seed)

    return sorted(
        random_generator.sample(
            video_folders,
            maximum_videos,
        )
    )


# ============================================================
# Split folders at video level
# ============================================================
def split_video_folders(
    video_folders: list[Path],
    seed: int,
) -> dict[str, list[Path]]:
    """
    Split complete video folders instead of individual frames.

    This prevents frames from the same source video from appearing
    across train, validation, and test.
    """

    shuffled_folders = video_folders.copy()

    random_generator = random.Random(seed)
    random_generator.shuffle(shuffled_folders)

    total_videos = len(shuffled_folders)

    train_count = int(total_videos * TRAIN_RATIO)
    val_count = int(total_videos * VAL_RATIO)

    train_end = train_count
    val_end = train_end + val_count

    return {
        "train": shuffled_folders[:train_end],
        "val": shuffled_folders[train_end:val_end],
        "test": shuffled_folders[val_end:],
    }


# ============================================================
# Create image-level manifest
# ============================================================
def initialise_manifest() -> None:
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with MANIFEST_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "image_path",
                "image_name",
                "dataset",
                "source_class",
                "source_video",
                "split",
                "class_name",
                "numeric_label",
                "status",
            ]
        )


def write_manifest_row(
    image_path: Path,
    image_name: str,
    dataset_name: str,
    source_class: str,
    source_video: str,
    split_name: str,
    class_name: str,
    numeric_label: int,
    status: str,
) -> None:
    """
    Write one CSV row for one processed face image.
    """

    relative_image_path = image_path.relative_to(
        OUTPUT_ROOT
    ).as_posix()

    with MANIFEST_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                relative_image_path,
                image_name,
                dataset_name,
                source_class,
                source_video,
                split_name,
                class_name,
                numeric_label,
                status,
            ]
        )


# ============================================================
# Copy one complete video folder
# ============================================================
def copy_video_folder(
    source_folder: Path,
    destination_folder: Path,
    split_name: str,
    class_name: str,
    source_class: str,
) -> int:
    """
    Copy all face images from one source video folder.

    A separate manifest row is written for every copied image.
    """

    destination_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_files = sorted(source_folder.glob("*.jpg"))
    copied_images = 0

    numeric_label = 1 if class_name == "fake" else 0

    for image_path in image_files:
        destination_path = destination_folder / image_path.name

        try:
            shutil.copy2(
                image_path,
                destination_path,
            )

            write_manifest_row(
                image_path=destination_path,
                image_name=image_path.name,
                dataset_name=DATASET_NAME,
                source_class=source_class,
                source_video=source_folder.name,
                split_name=split_name,
                class_name=class_name,
                numeric_label=numeric_label,
                status="ready",
            )

            copied_images += 1

        except Exception as error:
            print(
                f"\nCould not copy {image_path}: {error}"
            )

    return copied_images


# ============================================================
# Check for video leakage
# ============================================================
def verify_no_video_leakage(
    all_class_splits: dict[str, dict[str, list[Path]]],
) -> None:
    """
    Confirm that the same video folder does not appear in more
    than one split within the same class.
    """

    for source_class, splits in all_class_splits.items():
        train_names = {
            folder.name for folder in splits["train"]
        }

        val_names = {
            folder.name for folder in splits["val"]
        }

        test_names = {
            folder.name for folder in splits["test"]
        }

        if train_names & val_names:
            raise RuntimeError(
                f"Leakage detected between train and val "
                f"for {source_class}"
            )

        if train_names & test_names:
            raise RuntimeError(
                f"Leakage detected between train and test "
                f"for {source_class}"
            )

        if val_names & test_names:
            raise RuntimeError(
                f"Leakage detected between val and test "
                f"for {source_class}"
            )

    print("\nVideo-level leakage check: PASSED")


# ============================================================
# Main program
# ============================================================
def main() -> None:
    validate_ratios()
    clean_existing_split()
    initialise_manifest()

    all_class_splits = {}

    print("=" * 68)
    print("CELEB-DF VIDEO-LEVEL DATASET SPLIT")
    print("=" * 68)
    print(f"Training ratio:   {TRAIN_RATIO:.0%}")
    print(f"Validation ratio: {VAL_RATIO:.0%}")
    print(f"Testing ratio:    {TEST_RATIO:.0%}")
    print(f"Random seed:      {RANDOM_SEED}")
    print(f"Maximum videos per class: {MAX_VIDEOS_PER_CLASS}")
    print("=" * 68)

    # --------------------------------------------------------
    # Build the video-level split for every class
    # --------------------------------------------------------
    for class_index, (source_class, class_name) in enumerate(
        CLASS_FOLDERS.items()
    ):
        class_folder = FACES_ROOT / source_class

        available_video_folders = find_video_folders(
            class_folder
        )

        selected_video_folders = limit_video_folders(
            video_folders=available_video_folders,
            maximum_videos=MAX_VIDEOS_PER_CLASS,
            seed=RANDOM_SEED + class_index,
        )

        class_splits = split_video_folders(
            video_folders=selected_video_folders,
            seed=RANDOM_SEED + class_index,
        )

        all_class_splits[source_class] = class_splits

        print(f"\nClass: {source_class} -> {class_name}")
        print(
            f"Available video folders: "
            f"{len(available_video_folders)}"
        )
        print(
            f"Selected video folders: "
            f"{len(selected_video_folders)}"
        )
        print(
            f"Train videos: "
            f"{len(class_splits['train'])}"
        )
        print(
            f"Validation videos: "
            f"{len(class_splits['val'])}"
        )
        print(
            f"Test videos: "
            f"{len(class_splits['test'])}"
        )

    verify_no_video_leakage(
        all_class_splits
    )

    split_statistics = {
        "train": {
            "real_videos": 0,
            "fake_videos": 0,
            "real_faces": 0,
            "fake_faces": 0,
        },
        "val": {
            "real_videos": 0,
            "fake_videos": 0,
            "real_faces": 0,
            "fake_faces": 0,
        },
        "test": {
            "real_videos": 0,
            "fake_videos": 0,
            "real_faces": 0,
            "fake_faces": 0,
        },
    }

    # --------------------------------------------------------
    # Copy complete video folders into their assigned split
    # --------------------------------------------------------
    for source_class, class_name in CLASS_FOLDERS.items():
        class_splits = all_class_splits[source_class]

        for split_name, video_folders in class_splits.items():
            for video_folder in tqdm(
                video_folders,
                desc=f"Copying {split_name}/{class_name}",
                unit="video",
            ):
                destination_folder = (
                    OUTPUT_ROOT
                    / split_name
                    / class_name
                    / video_folder.name
                )

                copied_faces = copy_video_folder(
                    source_folder=video_folder,
                    destination_folder=destination_folder,
                    split_name=split_name,
                    class_name=class_name,
                    source_class=source_class,
                )

                split_statistics[split_name][
                    f"{class_name}_videos"
                ] += 1

                split_statistics[split_name][
                    f"{class_name}_faces"
                ] += copied_faces

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------
    print("\n" + "=" * 68)
    print("FINAL DATASET SPLIT SUMMARY")
    print("=" * 68)

    grand_total_videos = 0
    grand_total_faces = 0

    for split_name in ["train", "val", "test"]:
        stats = split_statistics[split_name]

        total_videos = (
            stats["real_videos"]
            + stats["fake_videos"]
        )

        total_faces = (
            stats["real_faces"]
            + stats["fake_faces"]
        )

        grand_total_videos += total_videos
        grand_total_faces += total_faces

        print(f"\n{split_name.upper()}")
        print(f"Real videos: {stats['real_videos']}")
        print(f"Fake videos: {stats['fake_videos']}")
        print(f"Total videos: {total_videos}")
        print(f"Real faces: {stats['real_faces']}")
        print(f"Fake faces: {stats['fake_faces']}")
        print(f"Total faces: {total_faces}")

    print("\n" + "=" * 68)
    print("OVERALL SUMMARY")
    print("=" * 68)
    print(f"Total videos: {grand_total_videos}")
    print(f"Total face images: {grand_total_faces}")
    print("Numeric label 0: REAL")
    print("Numeric label 1: FAKE")
    print(f"Processed dataset: {OUTPUT_ROOT}")
    print(f"Image-level manifest: {MANIFEST_PATH}")
    print("=" * 68)


if __name__ == "__main__":
    main()