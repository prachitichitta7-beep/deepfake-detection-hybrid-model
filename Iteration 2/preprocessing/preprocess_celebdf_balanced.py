from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm


# ============================================================
# Project setup
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# Paths
# ============================================================

CELEBDF_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "CelebDF"
)

BALANCED_TEST_LIST = (
    CELEBDF_ROOT
    / "List_of_testing_videos_balanced.txt"
)

FACES_ROOT = (
    CELEBDF_ROOT
    / "faces_balanced_test"
)

MANIFEST_DIR = (
    CELEBDF_ROOT
    / "manifests"
)

MANIFEST_PATH = (
    MANIFEST_DIR
    / "celebdf_balanced_test_manifest.csv"
)


# ============================================================
# Preprocessing configuration
# ============================================================

FACE_IMAGE_SIZE = 299

TARGET_FRAMES_PER_VIDEO = 20

MTCNN_MARGIN = 20

MIN_FACE_PROBABILITY = 0.90


# ============================================================
# Device
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# MTCNN
# ============================================================

mtcnn = MTCNN(
    image_size=FACE_IMAGE_SIZE,
    margin=MTCNN_MARGIN,
    keep_all=False,
    post_process=False,
    device=DEVICE,
)


# ============================================================
# Label helper
# ============================================================

def get_class_from_relative_path(
    relative_path: str,
) -> tuple[str, int, str]:

    normalized = relative_path.replace(
        "\\",
        "/",
    )

    if normalized.startswith(
        "Celeb-synthesis/"
    ):
        return (
            "fake",
            1,
            "Celeb-synthesis",
        )

    if normalized.startswith(
        "Celeb-real/"
    ):
        return (
            "real",
            0,
            "Celeb-real",
        )

    if normalized.startswith(
        "YouTube-real/"
    ):
        return (
            "real",
            0,
            "YouTube-real",
        )

    raise ValueError(
        f"Unknown Celeb-DF category: "
        f"{relative_path}"
    )


# ============================================================
# Read balanced test list
# ============================================================

def read_balanced_test_list() -> list[dict]:

    if not BALANCED_TEST_LIST.exists():

        raise FileNotFoundError(
            "Balanced test list not found:\n"
            f"{BALANCED_TEST_LIST}"
        )

    entries = []

    with BALANCED_TEST_LIST.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            parts = line.split(
                maxsplit=1
            )

            if len(parts) != 2:

                raise ValueError(
                    f"Unexpected line format: "
                    f"{line}"
                )

            official_label = parts[0]
            relative_path = parts[1]

            (
                class_name,
                label,
                method,
            ) = get_class_from_relative_path(
                relative_path
            )

            video_path = (
                CELEBDF_ROOT
                / relative_path
            )

            entries.append(
                {
                    "official_label":
                        official_label,

                    "relative_path":
                        relative_path,

                    "video_path":
                        video_path,

                    "class_name":
                        class_name,

                    "label":
                        label,

                    "method":
                        method,
                }
            )

    return entries


# ============================================================
# Even frame sampling
# ============================================================

def get_frame_indices(
    total_frames: int,
    target_count: int,
) -> list[int]:

    if total_frames <= 0:
        return []

    if total_frames <= target_count:
        return list(
            range(total_frames)
        )

    indices = []

    for i in range(
        target_count
    ):

        position = int(
            round(
                i
                * (total_frames - 1)
                / (target_count - 1)
            )
        )

        indices.append(
            position
        )

    return sorted(
        set(indices)
    )


# ============================================================
# Process one video
# ============================================================

def process_video(
    entry: dict,
) -> list[dict]:

    video_path = entry[
        "video_path"
    ]

    class_name = entry[
        "class_name"
    ]

    label = entry[
        "label"
    ]

    method = entry[
        "method"
    ]


    if not video_path.exists():

        print(
            f"\nWARNING: Missing video: "
            f"{video_path}"
        )

        return []


    video_stem = (
        video_path.stem
    )

    video_id = (
        f"{method}_{video_stem}"
    )


    # ========================================================
    # Output folder
    # ========================================================

    output_dir = (
        FACES_ROOT
        / method
        / video_stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # Open video
    # ========================================================

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():

        print(
            f"\nWARNING: Could not open: "
            f"{video_path}"
        )

        return []


    total_frames = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    selected_indices = (
        get_frame_indices(
            total_frames,
            TARGET_FRAMES_PER_VIDEO,
        )
    )


    rows = []

    successful_face_number = 0


    # ========================================================
    # Process selected frames
    # ========================================================

    for frame_index in selected_indices:

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index,
        )

        success, frame = (
            capture.read()
        )

        if not success:
            continue


        # ----------------------------------------------------
        # BGR -> RGB
        # ----------------------------------------------------

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        image = Image.fromarray(
            frame_rgb
        )


        # ----------------------------------------------------
        # Face detection
        # ----------------------------------------------------

        boxes, probabilities = (
            mtcnn.detect(
                image
            )
        )

        if (
            boxes is None
            or probabilities is None
            or len(boxes) == 0
        ):
            continue


        best_index = int(
            probabilities.argmax()
        )

        face_probability = float(
            probabilities[
                best_index
            ]
        )


        if (
            face_probability
            < MIN_FACE_PROBABILITY
        ):
            continue


        box = boxes[
            best_index
        ]


        # ----------------------------------------------------
        # Crop with margin
        # ----------------------------------------------------

        x1, y1, x2, y2 = [
            int(value)
            for value in box
        ]

        half_margin = (
            MTCNN_MARGIN // 2
        )

        x1 -= half_margin
        y1 -= half_margin
        x2 += half_margin
        y2 += half_margin


        width, height = (
            image.size
        )

        x1 = max(
            0,
            x1,
        )

        y1 = max(
            0,
            y1,
        )

        x2 = min(
            width,
            x2,
        )

        y2 = min(
            height,
            y2,
        )


        if (
            x2 <= x1
            or y2 <= y1
        ):
            continue


        face = image.crop(
            (
                x1,
                y1,
                x2,
                y2,
            )
        )


        face = face.resize(
            (
                FACE_IMAGE_SIZE,
                FACE_IMAGE_SIZE,
            ),
            Image.Resampling.LANCZOS,
        )


        # ----------------------------------------------------
        # Save face crop
        # ----------------------------------------------------

        face_filename = (
            f"face_"
            f"{successful_face_number:03d}"
            f".jpg"
        )

        face_path = (
            output_dir
            / face_filename
        )

        face.save(
            face_path,
            quality=95,
        )


        relative_face_path = (
            face_path.relative_to(
                PROJECT_ROOT
            )
        )

        relative_source_path = (
            video_path.relative_to(
                PROJECT_ROOT
            )
        )


        rows.append(
            {
                "dataset":
                    "Celeb-DF v2",

                "method":
                    method,

                "class_name":
                    class_name,

                "label":
                    label,

                "video_id":
                    video_id,

                "source_video":
                    str(
                        relative_source_path
                    ).replace(
                        "\\",
                        "/",
                    ),

                "face_path":
                    str(
                        relative_face_path
                    ).replace(
                        "\\",
                        "/",
                    ),

                "sample_number":
                    successful_face_number,

                "frame_index":
                    frame_index,

                "face_probability":
                    round(
                        face_probability,
                        6,
                    ),

                "split":
                    "external_test",
            }
        )

        successful_face_number += 1


    capture.release()

    return rows


# ============================================================
# Main
# ============================================================

def main() -> None:

    print(
        "\n"
        + "=" * 70
    )

    print(
        "CELEB-DF V2 BALANCED CROSS-DATASET PREPROCESSING"
    )

    print(
        "=" * 70
    )

    print(
        f"Device: {DEVICE}"
    )

    print(
        f"Balanced test list: "
        f"{BALANCED_TEST_LIST}"
    )

    print(
        f"Target frames per video: "
        f"{TARGET_FRAMES_PER_VIDEO}"
    )

    print(
        f"Face image size: "
        f"{FACE_IMAGE_SIZE}x"
        f"{FACE_IMAGE_SIZE}"
    )

    print(
        f"Minimum face probability: "
        f"{MIN_FACE_PROBABILITY}"
    )


    # ========================================================
    # Read balanced test list
    # ========================================================

    entries = (
        read_balanced_test_list()
    )


    real_videos = sum(
        1
        for entry in entries
        if entry["label"] == 0
    )

    fake_videos = sum(
        1
        for entry in entries
        if entry["label"] == 1
    )


    print(
        "\nBALANCED EXTERNAL TEST SET"
    )

    print(
        "-" * 50
    )

    print(
        f"Real videos: "
        f"{real_videos}"
    )

    print(
        f"Fake videos: "
        f"{fake_videos}"
    )

    print(
        f"Total videos: "
        f"{len(entries)}"
    )


    if (
        real_videos
        != fake_videos
    ):

        raise RuntimeError(
            "Balanced test list is not balanced."
        )


    # ========================================================
    # Prepare output folders
    # ========================================================

    FACES_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # Preprocess videos
    # ========================================================

    all_rows = []

    videos_with_faces = 0

    videos_without_faces = 0


    progress_bar = tqdm(
        entries,
        desc="Processing balanced Celeb-DF",
        unit="video",
    )


    for entry in progress_bar:

        rows = process_video(
            entry
        )

        if rows:

            videos_with_faces += 1

            all_rows.extend(
                rows
            )

        else:

            videos_without_faces += 1


    # ========================================================
    # Save manifest
    # ========================================================

    fieldnames = [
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
        "split",
    ]


    with MANIFEST_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            all_rows
        )


    # ========================================================
    # Statistics
    # ========================================================

    total_faces = len(
        all_rows
    )

    real_faces = sum(
        1
        for row in all_rows
        if row["label"] == 0
    )

    fake_faces = sum(
        1
        for row in all_rows
        if row["label"] == 1
    )


    unique_real_videos = len(
        {
            row["video_id"]
            for row in all_rows
            if row["label"] == 0
        }
    )

    unique_fake_videos = len(
        {
            row["video_id"]
            for row in all_rows
            if row["label"] == 1
        }
    )


    # ========================================================
    # Final summary
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "BALANCED CELEB-DF PREPROCESSING COMPLETE"
    )

    print(
        "=" * 70
    )


    print(
        "\nVIDEO SUMMARY"
    )

    print(
        "-" * 50
    )

    print(
        f"Requested videos: "
        f"{len(entries)}"
    )

    print(
        f"Videos with usable faces: "
        f"{videos_with_faces}"
    )

    print(
        f"Videos without usable faces: "
        f"{videos_without_faces}"
    )

    print(
        f"Processed Real videos: "
        f"{unique_real_videos}"
    )

    print(
        f"Processed Fake videos: "
        f"{unique_fake_videos}"
    )


    print(
        "\nFACE CROP SUMMARY"
    )

    print(
        "-" * 50
    )

    print(
        f"Total face crops: "
        f"{total_faces}"
    )

    print(
        f"Real face crops: "
        f"{real_faces}"
    )

    print(
        f"Fake face crops: "
        f"{fake_faces}"
    )


    print(
        "\nOUTPUT"
    )

    print(
        "-" * 50
    )

    print(
        f"Faces folder:\n"
        f"{FACES_ROOT}"
    )

    print(
        f"\nManifest:\n"
        f"{MANIFEST_PATH}"
    )


    print(
        "\nIMPORTANT:"
    )

    print(
        "This Celeb-DF subset is used ONLY "
        "for external cross-dataset evaluation."
    )

    print(
        "No Celeb-DF samples are used for "
        "training or validation."
    )


if __name__ == "__main__":

    main()