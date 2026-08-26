import csv
import random
import time
from pathlib import Path

import cv2
from tqdm import tqdm


# ============================================================
# Configuration
# ============================================================
DATASET_ROOT = Path("datasets/Celeb-DF")

VIDEO_TYPES = {
    "Celeb-real": 500,
    "Celeb-synthesis": 500,
}

FRAMES_PER_VIDEO = 32
RANDOM_SEED = 42
SKIP_COMPLETED_VIDEOS = True

OUTPUT_ROOT = DATASET_ROOT / "frames"
LOG_FILE = DATASET_ROOT / "frame_extraction_log.csv"


# ============================================================
# Select videos
# ============================================================
def select_videos(
    video_directory: Path,
    maximum_videos: int | None,
    seed: int,
) -> list[Path]:

    video_files = sorted(video_directory.glob("*.mp4"))

    if maximum_videos is None or maximum_videos >= len(video_files):
        return video_files

    random_generator = random.Random(seed)

    return sorted(
        random_generator.sample(video_files, maximum_videos)
    )


# ============================================================
# Check whether video is already processed
# ============================================================
def video_is_complete(output_directory: Path) -> bool:

    existing_frames = list(output_directory.glob("frame_*.jpg"))

    return len(existing_frames) == FRAMES_PER_VIDEO


# ============================================================
# Extract frames from one video
# ============================================================
def extract_uniform_frames(
    video_path: Path,
    output_directory: Path,
) -> tuple[int, int, str]:

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        return 0, 0, "could_not_open"

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        capture.release()
        return total_frames, 0, "invalid_frame_count"

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Remove incomplete frames before processing again
    for existing_frame in output_directory.glob("frame_*.jpg"):
        existing_frame.unlink()

    if total_frames >= FRAMES_PER_VIDEO:

        frame_indices = [
            round(
                index
                * (total_frames - 1)
                / (FRAMES_PER_VIDEO - 1)
            )
            for index in range(FRAMES_PER_VIDEO)
        ]

    else:

        frame_indices = list(range(total_frames))

    saved_frames = 0

    for output_index, frame_index in enumerate(frame_indices):

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = capture.read()

        if not success or frame is None:
            continue

        output_path = (
            output_directory
            / f"frame_{output_index:05d}.jpg"
        )

        write_success = cv2.imwrite(
            str(output_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

        if write_success:
            saved_frames += 1

    capture.release()

    if saved_frames == len(frame_indices):
        status = "completed"

    elif saved_frames > 0:
        status = "partially_completed"

    else:
        status = "failed"

    return total_frames, saved_frames, status


# ============================================================
# Create CSV log
# ============================================================
def initialise_log() -> None:

    if LOG_FILE.exists():
        return

    LOG_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with LOG_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "video_type",
                "video_name",
                "total_video_frames",
                "frames_requested",
                "frames_saved",
                "status",
                "processing_seconds",
            ]
        )


# ============================================================
# Write result to CSV
# ============================================================
def write_log_row(
    video_type: str,
    video_name: str,
    total_video_frames: int,
    frames_saved: int,
    status: str,
    processing_seconds: float,
) -> None:

    with LOG_FILE.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                video_type,
                video_name,
                total_video_frames,
                FRAMES_PER_VIDEO,
                frames_saved,
                status,
                round(processing_seconds, 2),
            ]
        )


# ============================================================
# Main program
# ============================================================
def main() -> None:

    initialise_log()

    grand_total_selected = 0
    grand_total_processed = 0
    grand_total_skipped = 0
    grand_total_failed = 0
    grand_total_saved_frames = 0

    print("=" * 65)
    print("CELEB-DF FRAME EXTRACTION")
    print("=" * 65)

    print(f"Frames per video: {FRAMES_PER_VIDEO}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Log file: {LOG_FILE}")

    print("=" * 65)

    for class_index, (
        video_type,
        maximum_videos,
    ) in enumerate(VIDEO_TYPES.items()):

        video_directory = (
            DATASET_ROOT / video_type
        )

        output_type_directory = (
            OUTPUT_ROOT / video_type
        )

        if not video_directory.exists():

            print(
                f"\nFolder not found: "
                f"{video_directory}"
            )

            continue

        available_videos = sorted(
            video_directory.glob("*.mp4")
        )

        selected_videos = select_videos(
            video_directory=video_directory,
            maximum_videos=maximum_videos,
            seed=RANDOM_SEED + class_index,
        )

        grand_total_selected += len(
            selected_videos
        )

        print("\n" + "=" * 65)

        print(f"Video type: {video_type}")
        print(
            f"Available videos: "
            f"{len(available_videos)}"
        )
        print(
            f"Selected videos: "
            f"{len(selected_videos)}"
        )

        print("=" * 65)

        for video_path in tqdm(
            selected_videos,
            desc=f"Extracting {video_type}",
            unit="video",
        ):

            video_output_directory = (
                output_type_directory
                / video_path.stem
            )

            if (
                SKIP_COMPLETED_VIDEOS
                and video_is_complete(
                    video_output_directory
                )
            ):

                grand_total_skipped += 1
                continue

            start_time = time.perf_counter()

            (
                total_video_frames,
                frames_saved,
                status,
            ) = extract_uniform_frames(
                video_path=video_path,
                output_directory=(
                    video_output_directory
                ),
            )

            elapsed_seconds = (
                time.perf_counter()
                - start_time
            )

            write_log_row(
                video_type=video_type,
                video_name=video_path.name,
                total_video_frames=(
                    total_video_frames
                ),
                frames_saved=frames_saved,
                status=status,
                processing_seconds=(
                    elapsed_seconds
                ),
            )

            grand_total_processed += 1
            grand_total_saved_frames += (
                frames_saved
            )

            if status not in {
                "completed",
                "partially_completed",
            }:
                grand_total_failed += 1

    print("\n" + "=" * 65)
    print("FRAME EXTRACTION SUMMARY")
    print("=" * 65)

    print(
        f"Videos selected: "
        f"{grand_total_selected}"
    )

    print(
        f"Videos processed this run: "
        f"{grand_total_processed}"
    )

    print(
        f"Videos skipped as complete: "
        f"{grand_total_skipped}"
    )

    print(
        f"Videos failed: "
        f"{grand_total_failed}"
    )

    print(
        f"Frames saved this run: "
        f"{grand_total_saved_frames}"
    )

    print(f"CSV log: {LOG_FILE}")

    print("=" * 65)


if __name__ == "__main__":
    main()