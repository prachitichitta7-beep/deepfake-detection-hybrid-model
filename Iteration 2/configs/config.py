from pathlib import Path

# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASETS_ROOT = PROJECT_ROOT / "datasets"

FFPP_ROOT = DATASETS_ROOT / "FaceForensics++_C23"
CELEBDF_ROOT = DATASETS_ROOT / "CelebDF"

# FaceForensics++ source video folders
FFPP_VIDEO_DIRS = {
    "original": FFPP_ROOT / "original",
    "Deepfakes": FFPP_ROOT / "Deepfakes",
    "Face2Face": FFPP_ROOT / "Face2Face",
    "FaceSwap": FFPP_ROOT / "FaceSwap",
    "NeuralTextures": FFPP_ROOT / "NeuralTextures",
}

# Generated preprocessing folders
FFPP_FRAMES_ROOT = FFPP_ROOT / "frames"
FFPP_FACES_ROOT = FFPP_ROOT / "faces"
FFPP_MANIFESTS_ROOT = FFPP_ROOT / "manifests"

# Generated output folders
CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints"
RESULTS_ROOT = PROJECT_ROOT / "results"

# ============================================================
# Dataset configuration
# ============================================================

REAL_CLASS_NAME = "original"

FAKE_CLASS_NAMES = [
    "Deepfakes",
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
]

CLASS_TO_LABEL = {
    "real": 0,
    "fake": 1,
}

# Reproducible random seed
RANDOM_SEED = 42

# Dataset split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Final balanced FaceForensics++ dataset:
# 500 real videos
# 125 videos from each of the four fake methods
# 500 fake videos total
# 1,000 videos overall
MAX_REAL_VIDEOS = 1000
MAX_FAKE_VIDEOS_PER_METHOD = 250

# ============================================================
# Frame sampling
# ============================================================

# Uniformly sample a fixed number of frames from each video.
# This replaces extracting every frame at a fixed FPS.
FRAMES_PER_VIDEO = 20

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
}

IMAGE_EXTENSION = ".jpg"
JPEG_QUALITY = 95

# ============================================================
# Face detection
# ============================================================

FACE_IMAGE_SIZE = 299
FACE_MARGIN = 20
FACE_DETECTION_MIN_PROBABILITY = 0.90

# CPU is used on this laptop.
DEVICE = "cpu"

# ============================================================
# Sequence configuration for CNN-Transformer
# ============================================================

SEQUENCE_LENGTH = 10

# ============================================================
# Training configuration
# ============================================================

BATCH_SIZE = 8
NUM_WORKERS = 0
NUM_EPOCHS = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# ============================================================
# Manifest paths
# ============================================================

FFPP_MANIFEST_PATH = FFPP_MANIFESTS_ROOT / "ffpp_manifest.csv"
FFPP_SPLIT_MANIFEST_PATH = FFPP_MANIFESTS_ROOT / "ffpp_split_manifest.csv"
FFPP_PREPROCESSING_LOG_PATH = (
    FFPP_MANIFESTS_ROOT / "ffpp_preprocessing_log.csv"
)

# ============================================================
# Utility functions
# ============================================================

def create_output_directories() -> None:
    """Create all required project output directories."""

    directories = [
        FFPP_FRAMES_ROOT,
        FFPP_FACES_ROOT,
        FFPP_MANIFESTS_ROOT,
        CHECKPOINTS_ROOT,
        RESULTS_ROOT,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def validate_configuration() -> None:
    """Validate important configuration values."""

    split_total = TRAIN_RATIO + VAL_RATIO + TEST_RATIO

    if abs(split_total - 1.0) > 1e-9:
        raise ValueError(
            "TRAIN_RATIO, VAL_RATIO and TEST_RATIO must add up to 1.0."
        )

    if MAX_REAL_VIDEOS <= 0:
        raise ValueError("MAX_REAL_VIDEOS must be greater than 0.")

    if MAX_FAKE_VIDEOS_PER_METHOD <= 0:
        raise ValueError(
            "MAX_FAKE_VIDEOS_PER_METHOD must be greater than 0."
        )

    if FRAMES_PER_VIDEO <= 0:
        raise ValueError("FRAMES_PER_VIDEO must be greater than 0.")

    if SEQUENCE_LENGTH <= 0:
        raise ValueError("SEQUENCE_LENGTH must be greater than 0.")

    if SEQUENCE_LENGTH > FRAMES_PER_VIDEO:
        raise ValueError(
            "SEQUENCE_LENGTH cannot be greater than FRAMES_PER_VIDEO."
        )

    if not 0.0 <= FACE_DETECTION_MIN_PROBABILITY <= 1.0:
        raise ValueError(
            "FACE_DETECTION_MIN_PROBABILITY must be between 0 and 1."
        )


if __name__ == "__main__":
    validate_configuration()
    create_output_directories()

    total_fake_videos = (
        MAX_FAKE_VIDEOS_PER_METHOD * len(FAKE_CLASS_NAMES)
    )
    total_videos = MAX_REAL_VIDEOS + total_fake_videos
    total_candidate_frames = total_videos * FRAMES_PER_VIDEO

    print("Configuration loaded successfully.")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"FaceForensics++ root: {FFPP_ROOT}")
    print(f"Device: {DEVICE}")

    print("\nDataset configuration")
    print(f"Real videos: {MAX_REAL_VIDEOS}")
    print(
        f"Fake videos per method: "
        f"{MAX_FAKE_VIDEOS_PER_METHOD}"
    )
    print(f"Total fake videos: {total_fake_videos}")
    print(f"Total videos: {total_videos}")

    print("\nPreprocessing configuration")
    print(f"Frames sampled per video: {FRAMES_PER_VIDEO}")
    print(f"Maximum candidate frames: {total_candidate_frames}")
    print(f"Face image size: {FACE_IMAGE_SIZE}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")