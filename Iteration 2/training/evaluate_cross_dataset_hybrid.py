from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


# ============================================================
# Project setup
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from configs.config import (
    DEVICE,
    FACE_IMAGE_SIZE,
    NUM_WORKERS,
    RESULTS_ROOT,
)

from models.hybrid_model import HybridDeepfakeModel


# ============================================================
# Configuration
# ============================================================

SEQUENCE_LENGTH = 10
BATCH_SIZE = 2

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "hybrid_ffpp_best.pth"
)

CELEBDF_MANIFEST_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "CelebDF"
    / "manifests"
    / "celebdf_balanced_test_manifest.csv"
)

RESULTS_DIR = (
    RESULTS_ROOT
    / "cross_dataset_celebdf_hybrid"
)


# ============================================================
# Output files
# ============================================================

REPORT_PATH = (
    RESULTS_DIR
    / "cross_dataset_hybrid_report.txt"
)

VIDEO_METRICS_PATH = (
    RESULTS_DIR
    / "video_level_metrics.csv"
)

VIDEO_PREDICTIONS_PATH = (
    RESULTS_DIR
    / "video_predictions.csv"
)

VIDEO_CONFUSION_MATRIX_CSV_PATH = (
    RESULTS_DIR
    / "video_confusion_matrix.csv"
)

VIDEO_CONFUSION_MATRIX_PATH = (
    RESULTS_DIR
    / "video_confusion_matrix.png"
)

VIDEO_CONFUSION_MATRIX_NORMALIZED_PATH = (
    RESULTS_DIR
    / "video_confusion_matrix_normalized.png"
)

VIDEO_ROC_CURVE_PATH = (
    RESULTS_DIR
    / "video_roc_curve.png"
)

SEQUENCE_METRICS_PATH = (
    RESULTS_DIR
    / "sequence_level_metrics.csv"
)

SEQUENCE_PREDICTIONS_PATH = (
    RESULTS_DIR
    / "sequence_predictions.csv"
)

SEQUENCE_CONFUSION_MATRIX_CSV_PATH = (
    RESULTS_DIR
    / "sequence_confusion_matrix.csv"
)

SEQUENCE_CONFUSION_MATRIX_PATH = (
    RESULTS_DIR
    / "sequence_confusion_matrix.png"
)

EVALUATION_SUMMARY_PATH = (
    RESULTS_DIR
    / "evaluation_summary.csv"
)


# ============================================================
# Labels
# ============================================================

LABEL_TO_NAME = {
    0: "Real",
    1: "Fake",
}


# ============================================================
# Evaluation transform
# Must match FF++ hybrid training preprocessing
# ============================================================

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(
            (
                FACE_IMAGE_SIZE,
                FACE_IMAGE_SIZE,
            )
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[
                0.5,
                0.5,
                0.5,
            ],
            std=[
                0.5,
                0.5,
                0.5,
            ],
        ),
    ]
)


# ============================================================
# Celeb-DF sequence dataset
# ============================================================

class CelebDFSequenceDataset(Dataset):

    def __init__(
        self,
        manifest_path: Path,
        sequence_length: int = 10,
    ) -> None:

        if not manifest_path.exists():

            raise FileNotFoundError(
                f"Manifest not found: "
                f"{manifest_path}"
            )

        dataframe = pd.read_csv(
            manifest_path
        )

        required_columns = {
            "label",
            "video_id",
            "face_path",
            "source_video",
            "method",
            "frame_index",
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

        self.sequence_length = sequence_length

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
                    "frame_index"
                )
                .reset_index(
                    drop=True
                )
            )

            labels = (
                video_dataframe[
                    "label"
                ]
                .astype(int)
                .unique()
            )

            if len(labels) != 1:

                raise RuntimeError(
                    f"Video {video_id} "
                    f"contains multiple labels."
                )

            label = int(
                labels[0]
            )

            number_of_frames = len(
                video_dataframe
            )

            if (
                number_of_frames
                < sequence_length
            ):

                skipped_videos += 1
                continue

            for start_index in range(
                0,
                number_of_frames
                - sequence_length
                + 1,
                sequence_length,
            ):

                end_index = (
                    start_index
                    + sequence_length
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
                            str(
                                video_id
                            ),

                        "source_video":
                            str(
                                video_dataframe[
                                    "source_video"
                                ]
                                .iloc[0]
                            ),

                        "method":
                            str(
                                video_dataframe[
                                    "method"
                                ]
                                .iloc[0]
                            ),

                        "label":
                            label,

                        "face_paths":
                            face_paths,

                        "start_index":
                            start_index,
                    }
                )

        if not self.sequences:

            raise RuntimeError(
                "No valid Celeb-DF sequences "
                "could be created."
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

        unique_videos = len(
            {
                sequence["video_id"]
                for sequence in self.sequences
            }
        )

        real_videos = len(
            {
                sequence["video_id"]
                for sequence in self.sequences
                if sequence["label"] == 0
            }
        )

        fake_videos = len(
            {
                sequence["video_id"]
                for sequence in self.sequences
                if sequence["label"] == 1
            }
        )

        print(
            "CELEB-DF HYBRID EXTERNAL DATASET LOADED"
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
            f"Total videos represented: "
            f"{unique_videos}"
        )

        print(
            f"Real videos represented: "
            f"{real_videos}"
        )

        print(
            f"Fake videos represented: "
            f"{fake_videos}"
        )

        print(
            f"Videos skipped "
            f"(< {sequence_length} crops): "
            f"{skipped_videos}"
        )


    def __len__(
        self,
    ) -> int:

        return len(
            self.sequences
        )


    def __getitem__(
        self,
        index: int,
    ):

        sequence = (
            self.sequences[
                index
            ]
        )

        frame_tensors = []

        for face_path_string in (
            sequence[
                "face_paths"
            ]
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

                image = (
                    EVAL_TRANSFORM(
                        image
                    )
                )

            frame_tensors.append(
                image
            )

        frames = torch.stack(
            frame_tensors,
            dim=0,
        )

        label = torch.tensor(
            sequence[
                "label"
            ],
            dtype=torch.long,
        )

        return (
            frames,
            label,
            index,
        )


# ============================================================
# Metrics helper
# ============================================================

def calculate_metrics(
    labels,
    predictions,
    fake_probabilities,
):

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            labels,
            predictions,
        )
    )

    precision_real = (
        precision_score(
            labels,
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    recall_real = (
        recall_score(
            labels,
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    f1_real = (
        f1_score(
            labels,
            predictions,
            pos_label=0,
            zero_division=0,
        )
    )

    precision_fake = (
        precision_score(
            labels,
            predictions,
            pos_label=1,
            zero_division=0,
        )
    )

    recall_fake = (
        recall_score(
            labels,
            predictions,
            pos_label=1,
            zero_division=0,
        )
    )

    f1_fake = (
        f1_score(
            labels,
            predictions,
            pos_label=1,
            zero_division=0,
        )
    )

    roc_auc = roc_auc_score(
        labels,
        fake_probabilities,
    )

    return {
        "accuracy":
            accuracy,

        "balanced_accuracy":
            balanced_accuracy,

        "precision_real":
            precision_real,

        "recall_real":
            recall_real,

        "f1_real":
            f1_real,

        "precision_fake":
            precision_fake,

        "recall_fake":
            recall_fake,

        "f1_fake":
            f1_fake,

        "roc_auc":
            roc_auc,
    }


# ============================================================
# Main
# ============================================================

def main() -> None:

    device = torch.device(
        DEVICE
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "CROSS-DATASET HYBRID EVALUATION"
    )

    print(
        "FF++-TRAINED EFFICIENTNET + TRANSFORMER"
    )

    print(
        "→ CELEB-DF V2 BALANCED EXTERNAL TEST SET"
    )

    print(
        "=" * 75
    )

    print(
        f"Device: {device}"
    )

    print(
        f"Checkpoint: "
        f"{CHECKPOINT_PATH}"
    )

    print(
        f"Celeb-DF manifest: "
        f"{CELEBDF_MANIFEST_PATH}"
    )

    print(
        f"Sequence length: "
        f"{SEQUENCE_LENGTH}"
    )

    print(
        "\nIMPORTANT:"
    )

    print(
        "No Celeb-DF samples are used "
        "for training or fine-tuning."
    )


    # ========================================================
    # Validate paths
    # ========================================================

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{CHECKPOINT_PATH}"
        )

    if not CELEBDF_MANIFEST_PATH.exists():

        raise FileNotFoundError(
            f"Celeb-DF manifest not found: "
            f"{CELEBDF_MANIFEST_PATH}"
        )


    # ========================================================
    # Results directory
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # Dataset
    # ========================================================

    print(
        "\nLoading Celeb-DF sequences..."
    )

    test_dataset = (
        CelebDFSequenceDataset(
            manifest_path=(
                CELEBDF_MANIFEST_PATH
            ),
            sequence_length=(
                SEQUENCE_LENGTH
            ),
        )
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    print(
        f"\nTest batches: "
        f"{len(test_loader)}"
    )


    # ========================================================
    # Load hybrid model
    # ========================================================

    print(
        "\nLoading FF++-trained hybrid model..."
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

    model = HybridDeepfakeModel(
        sequence_length=(
            SEQUENCE_LENGTH
        ),
        feature_dim=1280,
        transformer_dim=256,
        num_heads=8,
        num_layers=2,
        dim_feedforward=512,
        transformer_dropout=0.1,
        classifier_dropout=0.3,
        freeze_cnn=True,
    ).to(
        device
    )

    if (
        isinstance(
            checkpoint,
            dict,
        )
        and
        "model_state_dict"
        in checkpoint
    ):

        state_dict = checkpoint[
            "model_state_dict"
        ]

    else:

        state_dict = checkpoint


    model.load_state_dict(
        state_dict
    )

    model.eval()


    checkpoint_epoch = (
        checkpoint.get(
            "epoch",
            "Unknown",
        )
        if isinstance(
            checkpoint,
            dict,
        )
        else "Unknown"
    )

    checkpoint_val_accuracy = (
        checkpoint.get(
            "val_accuracy",
            None,
        )
        if isinstance(
            checkpoint,
            dict,
        )
        else None
    )


    print(
        f"Checkpoint epoch: "
        f"{checkpoint_epoch}"
    )

    if (
        checkpoint_val_accuracy
        is not None
    ):

        print(
            "FF++ hybrid validation accuracy: "
            f"{checkpoint_val_accuracy:.2f}%"
        )


    # ========================================================
    # Sequence-level inference
    # ========================================================

    all_labels = []

    all_predictions = []

    all_real_probabilities = []

    all_fake_probabilities = []

    all_indices = []


    print(
        "\nRunning hybrid Celeb-DF inference..."
    )

    progress_bar = tqdm(
        test_loader,
        desc="Testing sequences",
        unit="batch",
    )


    with torch.no_grad():

        for (
            sequences,
            labels,
            indices,
        ) in progress_bar:

            sequences = sequences.to(
                device
            )

            labels = labels.to(
                device
            )

            outputs = model(
                sequences
            )

            probabilities = (
                torch.softmax(
                    outputs,
                    dim=1,
                )
            )

            predictions = (
                torch.argmax(
                    probabilities,
                    dim=1,
                )
            )

            real_probabilities = (
                probabilities[:, 0]
            )

            fake_probabilities = (
                probabilities[:, 1]
            )


            all_labels.extend(
                labels
                .cpu()
                .tolist()
            )

            all_predictions.extend(
                predictions
                .cpu()
                .tolist()
            )

            all_real_probabilities.extend(
                real_probabilities
                .cpu()
                .tolist()
            )

            all_fake_probabilities.extend(
                fake_probabilities
                .cpu()
                .tolist()
            )

            all_indices.extend(
                indices.tolist()
            )


    # ========================================================
    # Build sequence prediction dataframe
    # ========================================================

    sequence_rows = []

    for (
        dataset_index,
        true_label,
        predicted_label,
        real_probability,
        fake_probability,
    ) in zip(
        all_indices,
        all_labels,
        all_predictions,
        all_real_probabilities,
        all_fake_probabilities,
    ):

        sequence_info = (
            test_dataset
            .sequences[
                dataset_index
            ]
        )

        sequence_rows.append(
            {
                "video_id":
                    sequence_info[
                        "video_id"
                    ],

                "source_video":
                    sequence_info[
                        "source_video"
                    ],

                "method":
                    sequence_info[
                        "method"
                    ],

                "start_index":
                    sequence_info[
                        "start_index"
                    ],

                "sequence_length":
                    SEQUENCE_LENGTH,

                "actual_label":
                    LABEL_TO_NAME[
                        int(
                            true_label
                        )
                    ],

                "predicted_label":
                    LABEL_TO_NAME[
                        int(
                            predicted_label
                        )
                    ],

                "correct":
                    (
                        "TRUE"
                        if (
                            int(
                                true_label
                            )
                            ==
                            int(
                                predicted_label
                            )
                        )
                        else "FALSE"
                    ),

                "real_probability":
                    float(
                        real_probability
                    ),

                "fake_probability":
                    float(
                        fake_probability
                    ),
            }
        )


    sequence_dataframe = (
        pd.DataFrame(
            sequence_rows
        )
    )

    sequence_dataframe.to_csv(
        SEQUENCE_PREDICTIONS_PATH,
        index=False,
    )


    # ========================================================
    # Sequence-level metrics
    # ========================================================

    sequence_metrics = calculate_metrics(
        all_labels,
        all_predictions,
        all_fake_probabilities,
    )

    sequence_confusion = (
        confusion_matrix(
            all_labels,
            all_predictions,
            labels=[
                0,
                1,
            ],
        )
    )


    # ========================================================
    # VIDEO-LEVEL aggregation
    # ========================================================

    print(
        "\nAggregating sequence predictions "
        "into video-level predictions..."
    )


    video_dataframe = (
        sequence_dataframe
        .groupby(
            "video_id",
            as_index=False,
        )
        .agg(
            {
                "source_video":
                    "first",

                "method":
                    "first",

                "actual_label":
                    "first",

                "real_probability":
                    "mean",

                "fake_probability":
                    "mean",

                "start_index":
                    "count",
            }
        )
    )


    video_dataframe = (
        video_dataframe.rename(
            columns={
                "start_index":
                    "number_of_sequences"
            }
        )
    )


    video_dataframe[
        "predicted_label"
    ] = video_dataframe[
        "fake_probability"
    ].apply(
        lambda probability:
        "Fake"
        if probability >= 0.5
        else "Real"
    )


    video_dataframe[
        "correct"
    ] = (
        video_dataframe[
            "actual_label"
        ]
        ==
        video_dataframe[
            "predicted_label"
        ]
    ).map(
        {
            True:
                "TRUE",

            False:
                "FALSE",
        }
    )


    video_dataframe.to_csv(
        VIDEO_PREDICTIONS_PATH,
        index=False,
    )


    # ========================================================
    # Numeric video labels
    # ========================================================

    video_labels = (
        video_dataframe[
            "actual_label"
        ]
        .map(
            {
                "Real": 0,
                "Fake": 1,
            }
        )
        .astype(int)
        .tolist()
    )

    video_predictions = (
        video_dataframe[
            "predicted_label"
        ]
        .map(
            {
                "Real": 0,
                "Fake": 1,
            }
        )
        .astype(int)
        .tolist()
    )

    video_fake_probabilities = (
        video_dataframe[
            "fake_probability"
        ]
        .astype(float)
        .tolist()
    )


    # ========================================================
    # Video-level metrics
    # ========================================================

    video_metrics = calculate_metrics(
        video_labels,
        video_predictions,
        video_fake_probabilities,
    )


    video_confusion = confusion_matrix(
        video_labels,
        video_predictions,
        labels=[
            0,
            1,
        ],
    )


    true_real = int(
        video_confusion[
            0,
            0
        ]
    )

    real_predicted_fake = int(
        video_confusion[
            0,
            1
        ]
    )

    fake_predicted_real = int(
        video_confusion[
            1,
            0
        ]
    )

    true_fake = int(
        video_confusion[
            1,
            1
        ]
    )


    total_real = (
        true_real
        +
        real_predicted_fake
    )

    total_fake = (
        true_fake
        +
        fake_predicted_real
    )

    total_correct = (
        true_real
        +
        true_fake
    )

    total_incorrect = (
        real_predicted_fake
        +
        fake_predicted_real
    )


    # ========================================================
    # Classification reports
    # ========================================================

    video_report_text = (
        classification_report(
            video_labels,
            video_predictions,
            labels=[
                0,
                1,
            ],
            target_names=[
                "Real",
                "Fake",
            ],
            digits=4,
            zero_division=0,
        )
    )

    sequence_report_text = (
        classification_report(
            all_labels,
            all_predictions,
            labels=[
                0,
                1,
            ],
            target_names=[
                "Real",
                "Fake",
            ],
            digits=4,
            zero_division=0,
        )
    )


    # ========================================================
    # Terminal output
    # ========================================================

    print(
        "\n"
        + "=" * 75
    )

    print(
        "PRIMARY HYBRID CROSS-DATASET RESULT"
    )

    print(
        "VIDEO-LEVEL EVALUATION"
    )

    print(
        "=" * 75
    )


    print(
        f"\nTotal videos: "
        f"{len(video_labels)}"
    )

    print(
        f"Real videos: "
        f"{total_real}"
    )

    print(
        f"Fake videos: "
        f"{total_fake}"
    )


    print(
        "\nOVERALL PERFORMANCE"
    )

    print(
        "-" * 60
    )

    print(
        f"Accuracy:             "
        f"{video_metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Balanced Accuracy:    "
        f"{video_metrics['balanced_accuracy'] * 100:.2f}%"
    )

    print(
        f"ROC-AUC:              "
        f"{video_metrics['roc_auc'] * 100:.2f}%"
    )


    print(
        "\nREAL CLASS METRICS"
    )

    print(
        "-" * 60
    )

    print(
        f"Precision:            "
        f"{video_metrics['precision_real'] * 100:.2f}%"
    )

    print(
        f"Recall:               "
        f"{video_metrics['recall_real'] * 100:.2f}%"
    )

    print(
        f"F1-score:             "
        f"{video_metrics['f1_real'] * 100:.2f}%"
    )


    print(
        "\nFAKE CLASS METRICS"
    )

    print(
        "-" * 60
    )

    print(
        f"Precision:            "
        f"{video_metrics['precision_fake'] * 100:.2f}%"
    )

    print(
        f"Recall:               "
        f"{video_metrics['recall_fake'] * 100:.2f}%"
    )

    print(
        f"F1-score:             "
        f"{video_metrics['f1_fake'] * 100:.2f}%"
    )


    print(
        "\nPREDICTION SUMMARY"
    )

    print(
        "-" * 60
    )

    print(
        f"Correct videos:       "
        f"{total_correct} / "
        f"{len(video_labels)}"
    )

    print(
        f"Incorrect videos:     "
        f"{total_incorrect} / "
        f"{len(video_labels)}"
    )


    print(
        "\nCONFUSION MATRIX"
    )

    print(
        "-" * 60
    )

    print(
        "                    Predicted"
    )

    print(
        "                 Real       Fake"
    )

    print(
        f"Actual Real      "
        f"{true_real:<10}"
        f"{real_predicted_fake}"
    )

    print(
        f"Actual Fake      "
        f"{fake_predicted_real:<10}"
        f"{true_fake}"
    )


    print(
        "\nVIDEO CLASSIFICATION REPORT"
    )

    print(
        "-" * 60
    )

    print(
        video_report_text
    )


    # ========================================================
    # Save video metrics
    # ========================================================

    video_metrics_dataframe = pd.DataFrame(
        [
            {
                "Metric": "Accuracy",
                "Value":
                    video_metrics[
                        "accuracy"
                    ],
                "Percentage":
                    video_metrics[
                        "accuracy"
                    ] * 100,
            },
            {
                "Metric":
                    "Balanced_Accuracy",
                "Value":
                    video_metrics[
                        "balanced_accuracy"
                    ],
                "Percentage":
                    video_metrics[
                        "balanced_accuracy"
                    ] * 100,
            },
            {
                "Metric":
                    "ROC_AUC",
                "Value":
                    video_metrics[
                        "roc_auc"
                    ],
                "Percentage":
                    video_metrics[
                        "roc_auc"
                    ] * 100,
            },
            {
                "Metric":
                    "Precision_Real",
                "Value":
                    video_metrics[
                        "precision_real"
                    ],
                "Percentage":
                    video_metrics[
                        "precision_real"
                    ] * 100,
            },
            {
                "Metric":
                    "Recall_Real",
                "Value":
                    video_metrics[
                        "recall_real"
                    ],
                "Percentage":
                    video_metrics[
                        "recall_real"
                    ] * 100,
            },
            {
                "Metric":
                    "F1_Real",
                "Value":
                    video_metrics[
                        "f1_real"
                    ],
                "Percentage":
                    video_metrics[
                        "f1_real"
                    ] * 100,
            },
            {
                "Metric":
                    "Precision_Fake",
                "Value":
                    video_metrics[
                        "precision_fake"
                    ],
                "Percentage":
                    video_metrics[
                        "precision_fake"
                    ] * 100,
            },
            {
                "Metric":
                    "Recall_Fake",
                "Value":
                    video_metrics[
                        "recall_fake"
                    ],
                "Percentage":
                    video_metrics[
                        "recall_fake"
                    ] * 100,
            },
            {
                "Metric":
                    "F1_Fake",
                "Value":
                    video_metrics[
                        "f1_fake"
                    ],
                "Percentage":
                    video_metrics[
                        "f1_fake"
                    ] * 100,
            },
        ]
    )


    video_metrics_dataframe.to_csv(
        VIDEO_METRICS_PATH,
        index=False,
    )


    # ========================================================
    # Save sequence metrics
    # ========================================================

    sequence_metrics_dataframe = pd.DataFrame(
        [
            {
                "Metric":
                    "Accuracy",
                "Value":
                    sequence_metrics[
                        "accuracy"
                    ],
                "Percentage":
                    sequence_metrics[
                        "accuracy"
                    ] * 100,
            },
            {
                "Metric":
                    "Balanced_Accuracy",
                "Value":
                    sequence_metrics[
                        "balanced_accuracy"
                    ],
                "Percentage":
                    sequence_metrics[
                        "balanced_accuracy"
                    ] * 100,
            },
            {
                "Metric":
                    "ROC_AUC",
                "Value":
                    sequence_metrics[
                        "roc_auc"
                    ],
                "Percentage":
                    sequence_metrics[
                        "roc_auc"
                    ] * 100,
            },
            {
                "Metric":
                    "Precision_Real",
                "Value":
                    sequence_metrics[
                        "precision_real"
                    ],
                "Percentage":
                    sequence_metrics[
                        "precision_real"
                    ] * 100,
            },
            {
                "Metric":
                    "Recall_Real",
                "Value":
                    sequence_metrics[
                        "recall_real"
                    ],
                "Percentage":
                    sequence_metrics[
                        "recall_real"
                    ] * 100,
            },
            {
                "Metric":
                    "F1_Real",
                "Value":
                    sequence_metrics[
                        "f1_real"
                    ],
                "Percentage":
                    sequence_metrics[
                        "f1_real"
                    ] * 100,
            },
            {
                "Metric":
                    "Precision_Fake",
                "Value":
                    sequence_metrics[
                        "precision_fake"
                    ],
                "Percentage":
                    sequence_metrics[
                        "precision_fake"
                    ] * 100,
            },
            {
                "Metric":
                    "Recall_Fake",
                "Value":
                    sequence_metrics[
                        "recall_fake"
                    ],
                "Percentage":
                    sequence_metrics[
                        "recall_fake"
                    ] * 100,
            },
            {
                "Metric":
                    "F1_Fake",
                "Value":
                    sequence_metrics[
                        "f1_fake"
                    ],
                "Percentage":
                    sequence_metrics[
                        "f1_fake"
                    ] * 100,
            },
        ]
    )


    sequence_metrics_dataframe.to_csv(
        SEQUENCE_METRICS_PATH,
        index=False,
    )


    # ========================================================
    # Confusion matrix CSVs
    # ========================================================

    video_confusion_dataframe = pd.DataFrame(
        video_confusion,
        index=[
            "Actual_Real",
            "Actual_Fake",
        ],
        columns=[
            "Predicted_Real",
            "Predicted_Fake",
        ],
    )

    video_confusion_dataframe.to_csv(
        VIDEO_CONFUSION_MATRIX_CSV_PATH
    )


    sequence_confusion_dataframe = (
        pd.DataFrame(
            sequence_confusion,
            index=[
                "Actual_Real",
                "Actual_Fake",
            ],
            columns=[
                "Predicted_Real",
                "Predicted_Fake",
            ],
        )
    )

    sequence_confusion_dataframe.to_csv(
        SEQUENCE_CONFUSION_MATRIX_CSV_PATH
    )


    # ========================================================
    # Video confusion matrix image
    # ========================================================

    display = ConfusionMatrixDisplay(
        confusion_matrix=video_confusion,
        display_labels=[
            "Real",
            "Fake",
        ],
    )

    display.plot(
        values_format="d",
    )

    plt.title(
        "FF++-Trained Hybrid Model\n"
        "Celeb-DF Video-Level Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        VIDEO_CONFUSION_MATRIX_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # ========================================================
    # Normalized video confusion matrix
    # ========================================================

    normalized_video_confusion = (
        video_confusion.astype(float)
        /
        video_confusion.sum(
            axis=1,
            keepdims=True,
        )
    )


    normalized_display = (
        ConfusionMatrixDisplay(
            confusion_matrix=(
                normalized_video_confusion
            ),
            display_labels=[
                "Real",
                "Fake",
            ],
        )
    )

    normalized_display.plot(
        values_format=".2%",
    )

    plt.title(
        "FF++-Trained Hybrid Model\n"
        "Celeb-DF Normalized Video Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        VIDEO_CONFUSION_MATRIX_NORMALIZED_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # ========================================================
    # Sequence confusion matrix image
    # ========================================================

    sequence_display = (
        ConfusionMatrixDisplay(
            confusion_matrix=(
                sequence_confusion
            ),
            display_labels=[
                "Real",
                "Fake",
            ],
        )
    )

    sequence_display.plot(
        values_format="d",
    )

    plt.title(
        "FF++-Trained Hybrid Model\n"
        "Celeb-DF Sequence-Level Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        SEQUENCE_CONFUSION_MATRIX_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # ========================================================
    # Video ROC curve
    # ========================================================

    (
        false_positive_rate,
        true_positive_rate,
        _,
    ) = roc_curve(
        video_labels,
        video_fake_probabilities,
    )


    plt.figure(
        figsize=(
            7,
            6,
        )
    )

    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=(
            "Hybrid "
            f"(AUC = "
            f"{video_metrics['roc_auc']:.4f})"
        ),
    )

    plt.plot(
        [
            0,
            1,
        ],
        [
            0,
            1,
        ],
        linestyle="--",
        label="Random classifier",
    )

    plt.xlabel(
        "False Positive Rate"
    )

    plt.ylabel(
        "True Positive Rate"
    )

    plt.title(
        "FF++ → Celeb-DF "
        "Hybrid Video-Level ROC Curve"
    )

    plt.legend(
        loc="lower right"
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        VIDEO_ROC_CURVE_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # ========================================================
    # Evaluation summary
    # ========================================================

    evaluation_summary = pd.DataFrame(
        [
            {
                "training_dataset":
                    "FaceForensics++ C23",

                "external_test_dataset":
                    "Celeb-DF v2 balanced subset",

                "model":
                    "EfficientNet-B0 + Transformer",

                "checkpoint":
                    CHECKPOINT_PATH.name,

                "checkpoint_epoch":
                    checkpoint_epoch,

                "ffpp_validation_accuracy":
                    checkpoint_val_accuracy,

                "sequence_length":
                    SEQUENCE_LENGTH,

                "external_test_videos":
                    len(
                        video_labels
                    ),

                "real_videos":
                    total_real,

                "fake_videos":
                    total_fake,

                "external_test_sequences":
                    len(
                        all_labels
                    ),

                "video_accuracy":
                    video_metrics[
                        "accuracy"
                    ],

                "video_accuracy_percent":
                    video_metrics[
                        "accuracy"
                    ] * 100,

                "video_balanced_accuracy":
                    video_metrics[
                        "balanced_accuracy"
                    ],

                "video_roc_auc":
                    video_metrics[
                        "roc_auc"
                    ],

                "video_precision_real":
                    video_metrics[
                        "precision_real"
                    ],

                "video_recall_real":
                    video_metrics[
                        "recall_real"
                    ],

                "video_f1_real":
                    video_metrics[
                        "f1_real"
                    ],

                "video_precision_fake":
                    video_metrics[
                        "precision_fake"
                    ],

                "video_recall_fake":
                    video_metrics[
                        "recall_fake"
                    ],

                "video_f1_fake":
                    video_metrics[
                        "f1_fake"
                    ],

                "sequence_accuracy":
                    sequence_metrics[
                        "accuracy"
                    ],

                "sequence_roc_auc":
                    sequence_metrics[
                        "roc_auc"
                    ],
            }
        ]
    )


    evaluation_summary.to_csv(
        EVALUATION_SUMMARY_PATH,
        index=False,
    )


    # ========================================================
    # Human-readable report
    # ========================================================

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "HYBRID CROSS-DATASET EVALUATION REPORT\n"
        )

        file.write(
            "=" * 65
            + "\n\n"
        )

        file.write(
            "Training dataset: "
            "FaceForensics++ C23\n"
        )

        file.write(
            "External test dataset: "
            "Celeb-DF v2 balanced subset\n"
        )

        file.write(
            "Model: EfficientNet-B0 + "
            "Temporal Transformer\n"
        )

        file.write(
            "Retraining on Celeb-DF: NO\n"
        )

        file.write(
            f"Sequence length: "
            f"{SEQUENCE_LENGTH}\n"
        )

        file.write(
            f"Checkpoint: "
            f"{CHECKPOINT_PATH.name}\n"
        )

        file.write(
            f"Checkpoint epoch: "
            f"{checkpoint_epoch}\n"
        )

        file.write(
            f"External test videos: "
            f"{len(video_labels)}\n"
        )

        file.write(
            f"Real videos: "
            f"{total_real}\n"
        )

        file.write(
            f"Fake videos: "
            f"{total_fake}\n"
        )

        file.write(
            f"Sequences evaluated: "
            f"{len(all_labels)}\n\n"
        )


        file.write(
            "PRIMARY RESULT — VIDEO LEVEL\n"
        )

        file.write(
            "-" * 65
            + "\n"
        )

        file.write(
            f"Accuracy: "
            f"{video_metrics['accuracy'] * 100:.2f}%\n"
        )

        file.write(
            "Balanced Accuracy: "
            f"{video_metrics['balanced_accuracy'] * 100:.2f}%\n"
        )

        file.write(
            f"ROC-AUC: "
            f"{video_metrics['roc_auc'] * 100:.2f}%\n\n"
        )


        file.write(
            "REAL CLASS METRICS\n"
        )

        file.write(
            f"Precision: "
            f"{video_metrics['precision_real'] * 100:.2f}%\n"
        )

        file.write(
            f"Recall: "
            f"{video_metrics['recall_real'] * 100:.2f}%\n"
        )

        file.write(
            f"F1-score: "
            f"{video_metrics['f1_real'] * 100:.2f}%\n\n"
        )


        file.write(
            "FAKE CLASS METRICS\n"
        )

        file.write(
            f"Precision: "
            f"{video_metrics['precision_fake'] * 100:.2f}%\n"
        )

        file.write(
            f"Recall: "
            f"{video_metrics['recall_fake'] * 100:.2f}%\n"
        )

        file.write(
            f"F1-score: "
            f"{video_metrics['f1_fake'] * 100:.2f}%\n\n"
        )


        file.write(
            "VIDEO CONFUSION MATRIX\n"
        )

        file.write(
            "-" * 65
            + "\n"
        )

        file.write(
            "                         Predicted\n"
        )

        file.write(
            "                    Real        Fake\n"
        )

        file.write(
            f"Actual Real         "
            f"{true_real:<12}"
            f"{real_predicted_fake}\n"
        )

        file.write(
            f"Actual Fake         "
            f"{fake_predicted_real:<12}"
            f"{true_fake}\n\n"
        )


        file.write(
            "VIDEO CLASSIFICATION REPORT\n"
        )

        file.write(
            "-" * 65
            + "\n"
        )

        file.write(
            video_report_text
        )


        file.write(
            "\n\nSECONDARY RESULT — "
            "SEQUENCE LEVEL\n"
        )

        file.write(
            "-" * 65
            + "\n"
        )

        file.write(
            f"Sequence Accuracy: "
            f"{sequence_metrics['accuracy'] * 100:.2f}%\n"
        )

        file.write(
            "Sequence Balanced Accuracy: "
            f"{sequence_metrics['balanced_accuracy'] * 100:.2f}%\n"
        )

        file.write(
            f"Sequence ROC-AUC: "
            f"{sequence_metrics['roc_auc'] * 100:.2f}%\n\n"
        )

        file.write(
            sequence_report_text
        )


        file.write(
            "\n\nINTERPRETATION\n"
        )

        file.write(
            "-" * 65
            + "\n"
        )

        file.write(
            "This experiment measures "
            "cross-dataset generalisation. "
            "The hybrid model was trained "
            "only on FaceForensics++ C23 and "
            "evaluated on unseen Celeb-DF v2 "
            "videos without retraining or "
            "fine-tuning.\n"
        )

        file.write(
            "Sequence predictions are averaged "
            "within each source video to produce "
            "one final video-level prediction. "
            "Video-level metrics are treated as "
            "the primary cross-dataset result.\n"
        )


    # ========================================================
    # Final summary
    # ========================================================

    print(
        "\n"
        + "=" * 75
    )

    print(
        "HYBRID CROSS-DATASET EVALUATION COMPLETE"
    )

    print(
        "=" * 75
    )

    print(
        f"Results folder:\n"
        f"{RESULTS_DIR}"
    )

    print(
        "\nGenerated files:"
    )

    print(
        "- cross_dataset_hybrid_report.txt"
    )

    print(
        "- video_level_metrics.csv"
    )

    print(
        "- video_predictions.csv"
    )

    print(
        "- video_confusion_matrix.csv"
    )

    print(
        "- video_confusion_matrix.png"
    )

    print(
        "- video_confusion_matrix_normalized.png"
    )

    print(
        "- video_roc_curve.png"
    )

    print(
        "- sequence_level_metrics.csv"
    )

    print(
        "- sequence_predictions.csv"
    )

    print(
        "- sequence_confusion_matrix.csv"
    )

    print(
        "- sequence_confusion_matrix.png"
    )

    print(
        "- evaluation_summary.csv"
    )


if __name__ == "__main__":

    main()