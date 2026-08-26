import shutil
from pathlib import Path


# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

FFPP_ROOT = PROJECT_ROOT / "datasets" / "FaceForensics++"

SOURCE_REAL = FFPP_ROOT / "faces" / "original"
SOURCE_FAKE = FFPP_ROOT / "faces" / "Deepfakes"

DESTINATION_ROOT = FFPP_ROOT / "processed" / "test"
DESTINATION_REAL = DESTINATION_ROOT / "real"
DESTINATION_FAKE = DESTINATION_ROOT / "fake"

MINIMUM_FRAMES = 10


# ============================================================
# Copy processed video folders
# ============================================================
def copy_video_folders(
    source: Path,
    destination: Path,
) -> tuple[int, int]:

    if not source.exists():
        raise FileNotFoundError(
            f"Source folder not found: {source}"
        )

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    video_folders = sorted(
        folder
        for folder in source.iterdir()
        if folder.is_dir()
    )

    copied_count = 0
    skipped_count = 0

    for video_folder in video_folders:
        face_images = sorted(
            video_folder.glob("*.jpg")
        )

        if len(face_images) < MINIMUM_FRAMES:
            print(
                f"Skipped {video_folder.name}: "
                f"only {len(face_images)} face frames"
            )
            skipped_count += 1
            continue

        destination_folder = (
            destination / video_folder.name
        )

        shutil.copytree(
            video_folder,
            destination_folder,
        )

        copied_count += 1

        print(
            f"Copied {copied_count}/{len(video_folders)}: "
            f"{video_folder.name}"
        )

    return copied_count, skipped_count


# ============================================================
# Main
# ============================================================
def main() -> None:

    print("=" * 70)
    print("PREPARING FACEFORENSICS++ TEST DATASET")
    print("=" * 70)

    # Remove any previous test set completely.
    if DESTINATION_ROOT.exists():
        shutil.rmtree(DESTINATION_ROOT)

    real_count, real_skipped = copy_video_folders(
        source=SOURCE_REAL,
        destination=DESTINATION_REAL,
    )

    fake_count, fake_skipped = copy_video_folders(
        source=SOURCE_FAKE,
        destination=DESTINATION_FAKE,
    )

    print("\n" + "=" * 70)
    print("FACEFORENSICS++ TEST DATASET READY")
    print("=" * 70)
    print(f"Real videos copied: {real_count}")
    print(f"Fake videos copied: {fake_count}")
    print(f"Total videos copied: {real_count + fake_count}")
    print(f"Real videos skipped: {real_skipped}")
    print(f"Fake videos skipped: {fake_skipped}")
    print(f"Output folder: {DESTINATION_ROOT}")
    print("=" * 70)


if __name__ == "__main__":
    main()