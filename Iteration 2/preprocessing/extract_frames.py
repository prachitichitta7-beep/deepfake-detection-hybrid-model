from __future__ import annotations

import sys
from pathlib import Path

import cv2
from tqdm import tqdm

# Allow imports from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    FFPP_VIDEO_DIRS,
    FFPP_FRAMES_ROOT,
    IMAGE_EXTENSION,
    JPEG_QUALITY,
    MAX_FAKE_VIDEOS_PER_METHOD,
    MAX_REAL_VIDEOS,
    REAL_CLASS_NAME,
    SUPPORTED_VIDEO_EXTENSIONS,
    TARGET_FPS,
    create_output_directories,
)


def get_video_files(folder: Path) -> list[Path]:
    """Return supported video files sorted by filename."""

    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )


def choose_video_subset(
    dataset_name: str,
    videos: list[Path],
) -> list[Path]:
    """Apply the configured test-run limit."""

    if dataset_name == REAL_CLASS_NAME:
        limit = MAX_REAL_VIDEOS
    else:
        limit = MAX_FAKE_VIDEOS_PER_METHOD

    if limit is None:
        return videos

    return videos[:limit]


def extract_frames_from_video(
    video_path: Path,
    output_folder: Path,
) -> tuple[int, str | None]:
    """
    Extract frames from one video at approximately TARGET_FPS.

    Returns:
        Number of frames saved and an optional error message.
    """

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        return 0, "Could not open video"

    source_fps = capture.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        capture.release()
        return 0, "Invalid source FPS"

    frame_interval = max(1, round(source_fps / TARGET_FPS))

    output_folder.mkdir(parents=True, exist_ok=True)

    frame_index = 0
    saved_count = 0

    while True:
        success, frame = capture.read()

        if not success:
            break

        if frame_index % frame_interval == 0:
            output_path = (
                output_folder
                / f"frame_{saved_count:05d}{IMAGE_EXTENSION}"
            )

            write_success = cv2.imwrite(
                str(output_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )

            if write_success:
                saved_count += 1

        frame_index += 1

    capture.release()

    if saved_count == 0:
        return 0, "No frames were saved"

    return saved_count, None


def process_dataset(dataset_name: str, video_folder: Path) -> dict[str, int]:
    """Extract frames for one FaceForensics++ category."""

    all_videos = get_video_files(video_folder)
    selected_videos = choose_video_subset(dataset_name, all_videos)

    print("\n" + "=" * 65)
    print(f"Dataset: {dataset_name}")
    print(f"Video folder: {video_folder}")
    print(f"Videos found: {len(all_videos)}")
    print(f"Videos selected: {len(selected_videos)}")
    print("=" * 65)

    successful_videos = 0
    failed_videos = 0
    total_frames_saved = 0

    output_dataset_folder = FFPP_FRAMES_ROOT / dataset_name

    for video_path in tqdm(
        selected_videos,
        desc=f"Extracting {dataset_name}",
        unit="video",
    ):
        video_output_folder = output_dataset_folder / video_path.stem

        saved_count, error = extract_frames_from_video(
            video_path,
            video_output_folder,
        )

        if error is None:
            successful_videos += 1
            total_frames_saved += saved_count
        else:
            failed_videos += 1
            print(f"\nFailed: {video_path.name} — {error}")

    return {
        "selected": len(selected_videos),
        "successful": successful_videos,
        "failed": failed_videos,
        "frames_saved": total_frames_saved,
    }


def main() -> None:
    """Run frame extraction for all configured FF++ categories."""

    create_output_directories()

    overall_selected = 0
    overall_successful = 0
    overall_failed = 0
    overall_frames = 0

    print("\nFACEFORENSICS++ FRAME EXTRACTION")
    print(f"Target FPS: {TARGET_FPS}")
    print(f"Frames output: {FFPP_FRAMES_ROOT}")

    for dataset_name, video_folder in FFPP_VIDEO_DIRS.items():
        if not video_folder.exists():
            print(f"\nSkipping missing folder: {video_folder}")
            continue

        summary = process_dataset(dataset_name, video_folder)

        overall_selected += summary["selected"]
        overall_successful += summary["successful"]
        overall_failed += summary["failed"]
        overall_frames += summary["frames_saved"]

    print("\n" + "=" * 65)
    print("FRAME EXTRACTION SUMMARY")
    print("=" * 65)
    print(f"Videos selected: {overall_selected}")
    print(f"Videos processed successfully: {overall_successful}")
    print(f"Videos failed: {overall_failed}")
    print(f"Frames saved: {overall_frames}")
    print(f"Output folder: {FFPP_FRAMES_ROOT}")


if __name__ == "__main__":
    main()