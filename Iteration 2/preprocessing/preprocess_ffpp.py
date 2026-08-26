from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm


# ============================================================
# Make project root importable
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from configs.config import (  # noqa: E402
    CLASS_TO_LABEL,
    DEVICE,
    FACE_DETECTION_MIN_PROBABILITY,
    FACE_IMAGE_SIZE,
    FACE_MARGIN,
    FFPP_FACES_ROOT,
    FFPP_MANIFEST_PATH,
    FFPP_PREPROCESSING_LOG_PATH,
    FFPP_VIDEO_DIRS,
    FRAMES_PER_VIDEO,
    IMAGE_EXTENSION,
    JPEG_QUALITY,
    MAX_FAKE_VIDEOS_PER_METHOD,
    MAX_REAL_VIDEOS,
    RANDOM_SEED,
    REAL_CLASS_NAME,
    SUPPORTED_VIDEO_EXTENSIONS,
    create_output_directories,
    validate_configuration,
)


# ============================================================
# CSV column definitions
# ============================================================

MANIFEST_FIELDS = [
    "dataset",
    "method",
    "class_name",
    "label",
    "video_id",
    "source_video",
    "face_path",
    "sample_number",
    "frame_index",
    "face_probability",
]

LOG_FIELDS = [
    "method",
    "video_id",
    "source_video",
    "frames_requested",
    "frames_read",
    "faces_detected",
    "failed_detections",
    "status",
    "error",
]


# ============================================================
# File utilities
# ============================================================

def get_video_files(folder: Path) -> list[Path]:
    """Return supported videos from a folder in filename order."""

    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder does not exist: {folder}"
        )

    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )


def get_dataset_limit(dataset_name: str) -> int:
    """Return the configured video limit for a category."""

    if dataset_name == REAL_CLASS_NAME:
        return MAX_REAL_VIDEOS

    return MAX_FAKE_VIDEOS_PER_METHOD


def select_videos(
    dataset_name: str,
    videos: list[Path],
) -> list[Path]:
    """Select videos reproducibly using the project seed."""

    limit = get_dataset_limit(dataset_name)

    if len(videos) < limit:
        raise ValueError(
            f"{dataset_name} has only {len(videos)} videos, "
            f"but the configuration requests {limit}."
        )

    dataset_seed = RANDOM_SEED + sum(
        ord(character) for character in dataset_name
    )

    rng = random.Random(dataset_seed)

    shuffled_videos = videos.copy()
    rng.shuffle(shuffled_videos)

    return sorted(shuffled_videos[:limit])


def relative_path(path: Path) -> str:
    """Return a portable project-relative path."""

    return path.relative_to(PROJECT_ROOT).as_posix()


# ============================================================
# Frame sampling
# ============================================================

def get_uniform_frame_indices(
    total_frames: int,
    frames_per_video: int,
) -> list[int]:
    """Generate uniformly distributed frame positions."""

    if total_frames <= 0:
        return []

    sample_count = min(total_frames, frames_per_video)

    indices = np.linspace(
        0,
        total_frames - 1,
        num=sample_count,
        dtype=np.int64,
    )

    return sorted(set(indices.tolist()))


# ============================================================
# Face cropping
# ============================================================

def crop_face(
    image: Image.Image,
    box: np.ndarray,
) -> Image.Image | None:
    """
    Crop a detected face manually.

    This avoids using mtcnn.extract(), which caused the previous
    shape-related errors.
    """

    image_width, image_height = image.size

    x1, y1, x2, y2 = map(float, box)

    x1 -= FACE_MARGIN
    y1 -= FACE_MARGIN
    x2 += FACE_MARGIN
    y2 += FACE_MARGIN

    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(image_width, int(round(x2)))
    y2 = min(image_height, int(round(y2)))

    if x2 <= x1 or y2 <= y1:
        return None

    cropped_face = image.crop((x1, y1, x2, y2))

    return cropped_face.resize(
        (FACE_IMAGE_SIZE, FACE_IMAGE_SIZE),
        Image.Resampling.LANCZOS,
    )


def save_face(
    face: Image.Image,
    output_path: Path,
) -> bool:
    """Save a face crop as a high-quality JPEG."""

    try:
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        face.save(
            output_path,
            format="JPEG",
            quality=JPEG_QUALITY,
            optimize=True,
        )

        return True

    except Exception as error:
        print(f"\nCould not save {output_path}: {error}")
        return False


# ============================================================
# CSV utilities
# ============================================================

def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read an existing CSV file for resumable processing."""

    if not path.exists():
        return []

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        return list(csv.DictReader(csv_file))


def write_csv_rows(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    """Safely rewrite a CSV file."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(path)


# ============================================================
# Video processing
# ============================================================

def process_video(
    video_path: Path,
    dataset_name: str,
    mtcnn: MTCNN,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Sample frames and save detected faces for one video."""

    class_name = (
        "real"
        if dataset_name == REAL_CLASS_NAME
        else "fake"
    )

    label = CLASS_TO_LABEL[class_name]
    video_id = video_path.stem

    output_folder = (
        FFPP_FACES_ROOT
        / dataset_name
        / video_id
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        return [], {
            "method": dataset_name,
            "video_id": video_id,
            "source_video": relative_path(video_path),
            "frames_requested": FRAMES_PER_VIDEO,
            "frames_read": 0,
            "faces_detected": 0,
            "failed_detections": FRAMES_PER_VIDEO,
            "status": "failed",
            "error": "Could not open video",
        }

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    frame_indices = get_uniform_frame_indices(
        total_frames,
        FRAMES_PER_VIDEO,
    )

    manifest_rows: list[dict[str, object]] = []

    frames_read = 0
    faces_detected = 0
    failed_detections = 0
    error_message = ""

    try:
        for sample_number, frame_index in enumerate(
            frame_indices
        ):
            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index,
            )

            success, frame_bgr = capture.read()

            if not success:
                failed_detections += 1
                continue

            frames_read += 1

            frame_rgb = cv2.cvtColor(
                frame_bgr,
                cv2.COLOR_BGR2RGB,
            )

            image = Image.fromarray(frame_rgb)

            boxes, probabilities = mtcnn.detect(image)

            if (
                boxes is None
                or probabilities is None
                or len(boxes) == 0
            ):
                failed_detections += 1
                continue

            best_index = int(
                np.nanargmax(probabilities)
            )

            best_probability = float(
                probabilities[best_index]
            )

            if (
                not np.isfinite(best_probability)
                or best_probability
                < FACE_DETECTION_MIN_PROBABILITY
            ):
                failed_detections += 1
                continue

            best_box = boxes[best_index]

            face = crop_face(
                image=image,
                box=best_box,
            )

            if face is None:
                failed_detections += 1
                continue

            output_path = (
                output_folder
                / f"face_{sample_number:03d}{IMAGE_EXTENSION}"
            )

            if not save_face(face, output_path):
                failed_detections += 1
                continue

            faces_detected += 1

            manifest_rows.append(
                {
                    "dataset": "FaceForensics++",
                    "method": dataset_name,
                    "class_name": class_name,
                    "label": label,
                    "video_id": video_id,
                    "source_video": relative_path(
                        video_path
                    ),
                    "face_path": relative_path(
                        output_path
                    ),
                    "sample_number": sample_number,
                    "frame_index": frame_index,
                    "face_probability": round(
                        best_probability,
                        6,
                    ),
                }
            )

    except Exception as error:
        error_message = str(error)

    finally:
        capture.release()

    if faces_detected > 0:
        status = "complete"
    else:
        status = "failed"

    log_row = {
        "method": dataset_name,
        "video_id": video_id,
        "source_video": relative_path(video_path),
        "frames_requested": FRAMES_PER_VIDEO,
        "frames_read": frames_read,
        "faces_detected": faces_detected,
        "failed_detections": failed_detections,
        "status": status,
        "error": error_message,
    }

    return manifest_rows, log_row


# ============================================================
# Main pipeline
# ============================================================

def main() -> None:
    """Run the complete FaceForensics++ preprocessing pipeline."""

    validate_configuration()
    create_output_directories()

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    device = torch.device(DEVICE)

    mtcnn = MTCNN(
        image_size=FACE_IMAGE_SIZE,
        margin=0,
        keep_all=True,
        post_process=False,
        device=device,
    )

    existing_manifest_rows = read_csv_rows(
        FFPP_MANIFEST_PATH
    )

    existing_log_rows = read_csv_rows(
        FFPP_PREPROCESSING_LOG_PATH
    )

    completed_video_keys = {
        (row["method"], row["video_id"])
        for row in existing_log_rows
        if row.get("status") == "complete"
    }

    all_manifest_rows: list[dict[str, object]] = list(
        existing_manifest_rows
    )

    all_log_rows: list[dict[str, object]] = list(
        existing_log_rows
    )

    print("\nFACEFORENSICS++ PREPROCESSING")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Frames sampled per video: {FRAMES_PER_VIDEO}")
    print(f"Minimum detection probability: "
          f"{FACE_DETECTION_MIN_PROBABILITY}")
    print(f"Face size: {FACE_IMAGE_SIZE} x {FACE_IMAGE_SIZE}")
    print(f"Faces output: {FFPP_FACES_ROOT}")
    print(f"Manifest: {FFPP_MANIFEST_PATH}")
    print("=" * 70)

    total_selected = 0
    total_skipped = 0
    total_processed_now = 0

    for dataset_name, video_folder in (
        FFPP_VIDEO_DIRS.items()
    ):
        all_videos = get_video_files(video_folder)

        selected_videos = select_videos(
            dataset_name,
            all_videos,
        )

        total_selected += len(selected_videos)

        print("\n" + "=" * 70)
        print(f"Method: {dataset_name}")
        print(f"Videos found: {len(all_videos)}")
        print(f"Videos selected: {len(selected_videos)}")
        print("=" * 70)

        for video_path in tqdm(
            selected_videos,
            desc=f"Processing {dataset_name}",
            unit="video",
        ):
            video_key = (
                dataset_name,
                video_path.stem,
            )

            if video_key in completed_video_keys:
                total_skipped += 1
                continue

            manifest_rows, log_row = process_video(
                video_path=video_path,
                dataset_name=dataset_name,
                mtcnn=mtcnn,
            )

            all_manifest_rows.extend(
                manifest_rows
            )

            all_log_rows.append(log_row)

            if log_row["status"] == "complete":
                completed_video_keys.add(video_key)

            total_processed_now += 1

            # Save after every video so interruption is safe.
            write_csv_rows(
                FFPP_MANIFEST_PATH,
                all_manifest_rows,
                MANIFEST_FIELDS,
            )

            write_csv_rows(
                FFPP_PREPROCESSING_LOG_PATH,
                all_log_rows,
                LOG_FIELDS,
            )

    successful_videos = sum(
        row.get("status") == "complete"
        for row in all_log_rows
    )

    failed_videos = sum(
        row.get("status") == "failed"
        for row in all_log_rows
    )

    total_faces = len(all_manifest_rows)

    print("\n" + "=" * 70)
    print("PREPROCESSING SUMMARY")
    print("=" * 70)
    print(f"Videos selected: {total_selected}")
    print(f"Previously completed and skipped: {total_skipped}")
    print(f"Videos processed this run: {total_processed_now}")
    print(f"Successful videos: {successful_videos}")
    print(f"Failed videos: {failed_videos}")
    print(f"Face crops in manifest: {total_faces}")
    print(f"Manifest: {FFPP_MANIFEST_PATH}")
    print(f"Processing log: {FFPP_PREPROCESSING_LOG_PATH}")


if __name__ == "__main__":
    main()