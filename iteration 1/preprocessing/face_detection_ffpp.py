import csv
import time
from pathlib import Path

import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm


# ============================================================
# Configuration
# ============================================================
DATASET_ROOT = Path("datasets/FaceForensics++")

VIDEO_TYPES = [
    "original",
    "Deepfakes",
]

FRAMES_ROOT = DATASET_ROOT / "frames"
FACES_ROOT = DATASET_ROOT / "faces"

LOG_FILE = DATASET_ROOT / "face_detection_log_ffpp.csv"

IMAGE_SIZE = 299
MARGIN = 20

# Existing face images will not be processed again.
SKIP_EXISTING_FACES = True


# ============================================================
# Device configuration
# ============================================================
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")


# ============================================================
# Load MTCNN
# ============================================================
mtcnn = MTCNN(
    image_size=IMAGE_SIZE,
    margin=MARGIN,
    keep_all=False,
    post_process=True,
    device=DEVICE,
)


# ============================================================
# CSV logging
# ============================================================
def initialise_log() -> None:
    """Create the CSV log if it does not already exist."""

    if LOG_FILE.exists():
        return

    LOG_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with LOG_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "video_type",
                "video_folder",
                "total_frames",
                "faces_detected",
                "failed_detections",
                "skipped_existing",
                "detection_rate",
                "processing_seconds",
                "status",
            ]
        )


def write_log_row(
    video_type: str,
    video_folder: str,
    total_frames: int,
    faces_detected: int,
    failed_detections: int,
    skipped_existing: int,
    processing_seconds: float,
    status: str,
) -> None:
    """Write the result for one video folder to the CSV log."""

    detection_rate = (
        faces_detected / total_frames * 100
        if total_frames > 0
        else 0
    )

    with LOG_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                video_type,
                video_folder,
                total_frames,
                faces_detected,
                failed_detections,
                skipped_existing,
                round(detection_rate, 2),
                round(processing_seconds, 2),
                status,
            ]
        )


# ============================================================
# Face conversion
# ============================================================
def save_face_tensor(
    face_tensor: torch.Tensor,
    output_path: Path,
) -> None:
    """Convert an MTCNN tensor into a JPEG image."""

    face_image = (
        (
            face_tensor
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            + 1
        )
        / 2
        * 255
    ).clip(
        0,
        255,
    ).astype(
        "uint8"
    )

    Image.fromarray(face_image).save(
        output_path,
        quality=95,
    )


# ============================================================
# Process one frame folder
# ============================================================
def process_video_folder(
    video_type: str,
    video_folder: Path,
    output_directory: Path,
) -> tuple[int, int, int, int, str]:
    """
    Process all extracted frames belonging to one video.

    Returns:
        total_frames
        detected_faces
        failed_detections
        skipped_existing
        status
    """

    image_files = sorted(
        video_folder.glob("*.jpg")
    )

    if not image_files:
        return 0, 0, 0, 0, "no_frames_found"

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    detected_faces = 0
    failed_detections = 0
    skipped_existing = 0

    for image_path in tqdm(
        image_files,
        desc=(
            f"{video_type}/"
            f"{video_folder.name}"
        ),
        leave=False,
        unit="frame",
    ):
        output_path = (
            output_directory
            / image_path.name
        )

        if (
            SKIP_EXISTING_FACES
            and output_path.exists()
        ):
            detected_faces += 1
            skipped_existing += 1
            continue

        try:
            with Image.open(image_path) as image:
                rgb_image = image.convert("RGB")
                face = mtcnn(rgb_image)

            if face is None:
                failed_detections += 1
                continue

            save_face_tensor(
                face_tensor=face,
                output_path=output_path,
            )

            detected_faces += 1

        except Exception as error:
            failed_detections += 1

            print(
                f"\nError processing "
                f"{image_path}: {error}"
            )

    total_frames = len(image_files)

    if detected_faces == total_frames:
        status = "completed"
    elif detected_faces > 0:
        status = "partially_completed"
    else:
        status = "failed"

    return (
        total_frames,
        detected_faces,
        failed_detections,
        skipped_existing,
        status,
    )


# ============================================================
# Main program
# ============================================================
def main() -> None:
    initialise_log()

    grand_total_folders = 0
    grand_total_frames = 0
    grand_total_detected = 0
    grand_total_failed = 0
    grand_total_skipped = 0

    print("=" * 68)
    print("FACEFORENSICS++ FACE DETECTION")
    print("=" * 68)
    print(f"Device: {DEVICE}")
    print(
        f"Image size: "
        f"{IMAGE_SIZE} x {IMAGE_SIZE}"
    )
    print(f"MTCNN margin: {MARGIN}")
    print(f"Log file: {LOG_FILE}")
    print("=" * 68)

    for video_type in VIDEO_TYPES:
        frames_type_root = (
            FRAMES_ROOT / video_type
        )

        faces_type_root = (
            FACES_ROOT / video_type
        )

        if not frames_type_root.exists():
            print(
                f"\nFrames folder not found: "
                f"{frames_type_root}"
            )
            continue

        faces_type_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        video_folders = sorted(
            folder
            for folder in frames_type_root.iterdir()
            if folder.is_dir()
        )

        print("\n" + "=" * 68)
        print(f"Video type: {video_type}")
        print(
            f"Video folders found: "
            f"{len(video_folders)}"
        )
        print("=" * 68)

        type_total_frames = 0
        type_total_detected = 0
        type_total_failed = 0
        type_total_skipped = 0

        for video_folder in tqdm(
            video_folders,
            desc=f"Processing {video_type}",
            unit="video",
        ):
            output_directory = (
                faces_type_root
                / video_folder.name
            )

            start_time = time.perf_counter()

            (
                total_frames,
                detected_faces,
                failed_detections,
                skipped_existing,
                status,
            ) = process_video_folder(
                video_type=video_type,
                video_folder=video_folder,
                output_directory=(
                    output_directory
                ),
            )

            elapsed_seconds = (
                time.perf_counter()
                - start_time
            )

            write_log_row(
                video_type=video_type,
                video_folder=(
                    video_folder.name
                ),
                total_frames=total_frames,
                faces_detected=(
                    detected_faces
                ),
                failed_detections=(
                    failed_detections
                ),
                skipped_existing=(
                    skipped_existing
                ),
                processing_seconds=(
                    elapsed_seconds
                ),
                status=status,
            )

            grand_total_folders += 1
            grand_total_frames += (
                total_frames
            )
            grand_total_detected += (
                detected_faces
            )
            grand_total_failed += (
                failed_detections
            )
            grand_total_skipped += (
                skipped_existing
            )

            type_total_frames += (
                total_frames
            )
            type_total_detected += (
                detected_faces
            )
            type_total_failed += (
                failed_detections
            )
            type_total_skipped += (
                skipped_existing
            )

        type_detection_rate = (
            type_total_detected
            / type_total_frames
            * 100
            if type_total_frames > 0
            else 0
        )

        print(f"\nSummary for {video_type}")
        print(
            f"Frames processed: "
            f"{type_total_frames}"
        )
        print(
            f"Faces detected: "
            f"{type_total_detected}"
        )
        print(
            f"Failed detections: "
            f"{type_total_failed}"
        )
        print(
            f"Existing faces skipped: "
            f"{type_total_skipped}"
        )
        print(
            f"Detection rate: "
            f"{type_detection_rate:.2f}%"
        )

    overall_detection_rate = (
        grand_total_detected
        / grand_total_frames
        * 100
        if grand_total_frames > 0
        else 0
    )

    print("\n" + "=" * 68)
    print("OVERALL FACE DETECTION SUMMARY")
    print("=" * 68)
    print(
        f"Video folders processed: "
        f"{grand_total_folders}"
    )
    print(
        f"Total frames: "
        f"{grand_total_frames}"
    )
    print(
        f"Total faces detected: "
        f"{grand_total_detected}"
    )
    print(
        f"Total failed detections: "
        f"{grand_total_failed}"
    )
    print(
        f"Existing faces skipped: "
        f"{grand_total_skipped}"
    )
    print(
        f"Overall detection rate: "
        f"{overall_detection_rate:.2f}%"
    )
    print(f"CSV log: {LOG_FILE}")
    print("=" * 68)


if __name__ == "__main__":
    main()