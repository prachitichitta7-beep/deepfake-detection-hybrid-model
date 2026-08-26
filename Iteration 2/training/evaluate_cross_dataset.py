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
    BATCH_SIZE,
    DEVICE,
    FACE_IMAGE_SIZE,
    NUM_WORKERS,
    RESULTS_ROOT,
)

from models.efficientnet import EfficientNetBaseline


# ============================================================
# Paths
# ============================================================

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "efficientnet_ffpp_best.pth"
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
    / "cross_dataset_celebdf_cnn"
)


# ============================================================
# Output files
# ============================================================

REPORT_PATH = (
    RESULTS_DIR
    / "cross_dataset_report.txt"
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

CROP_METRICS_PATH = (
    RESULTS_DIR
    / "crop_level_metrics.csv"
)

CROP_PREDICTIONS_PATH = (
    RESULTS_DIR
    / "crop_predictions.csv"
)

CROP_CONFUSION_MATRIX_CSV_PATH = (
    RESULTS_DIR
    / "crop_confusion_matrix.csv"
)

CROP_CONFUSION_MATRIX_PATH = (
    RESULTS_DIR
    / "crop_confusion_matrix.png"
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

CLASS_NAMES = [
    "Real",
    "Fake",
]


# ============================================================
# IMPORTANT:
# Exact preprocessing used by FF++ CNN checkpoint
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
# Celeb-DF crop dataset
# ============================================================

class CelebDFExternalDataset(Dataset):

    def __init__(
        self,
        manifest_path: Path,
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
            "class_name",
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

        self.dataframe = (
            dataframe
            .reset_index(drop=True)
        )

        if self.dataframe.empty:

            raise RuntimeError(
                "Celeb-DF manifest is empty."
            )

        self.transform = EVAL_TRANSFORM

        real_crops = int(
            (
                self.dataframe["label"] == 0
            ).sum()
        )

        fake_crops = int(
            (
                self.dataframe["label"] == 1
            ).sum()
        )

        unique_videos = (
            self.dataframe[
                "video_id"
            ]
            .nunique()
        )

        real_videos = (
            self.dataframe[
                self.dataframe["label"] == 0
            ]["video_id"]
            .nunique()
        )

        fake_videos = (
            self.dataframe[
                self.dataframe["label"] == 1
            ]["video_id"]
            .nunique()
        )

        print(
            "CELEB-DF BALANCED EXTERNAL DATASET LOADED"
        )

        print(
            f"Total face crops: "
            f"{len(self.dataframe)}"
        )

        print(
            f"Real face crops: "
            f"{real_crops}"
        )

        print(
            f"Fake face crops: "
            f"{fake_crops}"
        )

        print(
            f"Total videos: "
            f"{unique_videos}"
        )

        print(
            f"Real videos: "
            f"{real_videos}"
        )

        print(
            f"Fake videos: "
            f"{fake_videos}"
        )


    def __len__(
        self,
    ) -> int:

        return len(
            self.dataframe
        )


    def __getitem__(
        self,
        index: int,
    ):

        row = (
            self.dataframe
            .iloc[index]
        )

        face_path = Path(
            str(
                row["face_path"]
            )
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

            image = self.transform(
                image
            )

        label = torch.tensor(
            int(
                row["label"]
            ),
            dtype=torch.long,
        )

        return (
            image,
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

    precision_real = precision_score(
        labels,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    recall_real = recall_score(
        labels,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    f1_real = f1_score(
        labels,
        predictions,
        pos_label=0,
        zero_division=0,
    )

    precision_fake = precision_score(
        labels,
        predictions,
        pos_label=1,
        zero_division=0,
    )

    recall_fake = recall_score(
        labels,
        predictions,
        pos_label=1,
        zero_division=0,
    )

    f1_fake = f1_score(
        labels,
        predictions,
        pos_label=1,
        zero_division=0,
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
        "CROSS-DATASET EVALUATION"
    )

    print(
        "FF++-TRAINED EFFICIENTNET-B0"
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
    # Results folder
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # Load dataset
    # ========================================================

    print(
        "\nLoading Celeb-DF external dataset..."
    )

    test_dataset = (
        CelebDFExternalDataset(
            CELEBDF_MANIFEST_PATH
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
    # Load FF++-trained model
    # ========================================================

    print(
        "\nLoading FF++-trained EfficientNet-B0..."
    )

    model = EfficientNetBaseline(
        num_classes=2,
        pretrained=False,
        dropout=0.3,
        unfreeze_last_blocks=True,
    ).to(
        device
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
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
            "FF++ validation accuracy: "
            f"{checkpoint_val_accuracy:.2f}%"
        )


    # ========================================================
    # Crop-level inference
    # ========================================================

    all_labels = []

    all_predictions = []

    all_real_probabilities = []

    all_fake_probabilities = []

    all_indices = []


    print(
        "\nRunning Celeb-DF inference..."
    )

    progress_bar = tqdm(
        test_loader,
        desc="Testing crops",
        unit="batch",
    )


    with torch.no_grad():

        for (
            images,
            labels,
            indices,
        ) in progress_bar:

            images = images.to(
                device
            )

            labels = labels.to(
                device
            )

            outputs = model(
                images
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
    # Build crop prediction dataframe
    # ========================================================

    crop_rows = []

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

        row = (
            test_dataset
            .dataframe
            .iloc[
                dataset_index
            ]
        )

        crop_rows.append(
            {
                "dataset":
                    row["dataset"],

                "video_id":
                    row["video_id"],

                "source_video":
                    row["source_video"],

                "method":
                    row["method"],

                "face_path":
                    row["face_path"],

                "frame_index":
                    row["frame_index"],

                "actual_label":
                    LABEL_TO_NAME[
                        int(true_label)
                    ],

                "predicted_label":
                    LABEL_TO_NAME[
                        int(predicted_label)
                    ],

                "correct":
                    (
                        "TRUE"
                        if (
                            int(true_label)
                            ==
                            int(predicted_label)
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

    crop_dataframe = pd.DataFrame(
        crop_rows
    )

    crop_dataframe.to_csv(
        CROP_PREDICTIONS_PATH,
        index=False,
    )


    # ========================================================
    # Crop-level metrics
    # ========================================================

    crop_metrics = calculate_metrics(
        all_labels,
        all_predictions,
        all_fake_probabilities,
    )


    crop_confusion = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[
            0,
            1,
        ],
    )


    # ========================================================
    # VIDEO-LEVEL AGGREGATION
    # ========================================================

    print(
        "\nAggregating crop predictions "
        "into video-level predictions..."
    )

    video_dataframe = (
        crop_dataframe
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

                "face_path":
                    "count",
            }
        )
    )

    video_dataframe = (
        video_dataframe.rename(
            columns={
                "face_path":
                    "number_of_face_crops"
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
    # Convert video labels to numeric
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
        video_confusion[0, 0]
    )

    real_predicted_fake = int(
        video_confusion[0, 1]
    )

    fake_predicted_real = int(
        video_confusion[1, 0]
    )

    true_fake = int(
        video_confusion[1, 1]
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

    crop_report_text = (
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
        "PRIMARY CROSS-DATASET RESULT"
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
    # Save video metrics CSV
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
    # Crop metrics CSV
    # ========================================================

    crop_metrics_dataframe = pd.DataFrame(
        [
            {
                "Metric":
                    "Accuracy",
                "Value":
                    crop_metrics[
                        "accuracy"
                    ],
                "Percentage":
                    crop_metrics[
                        "accuracy"
                    ] * 100,
            },
            {
                "Metric":
                    "Balanced_Accuracy",
                "Value":
                    crop_metrics[
                        "balanced_accuracy"
                    ],
                "Percentage":
                    crop_metrics[
                        "balanced_accuracy"
                    ] * 100,
            },
            {
                "Metric":
                    "ROC_AUC",
                "Value":
                    crop_metrics[
                        "roc_auc"
                    ],
                "Percentage":
                    crop_metrics[
                        "roc_auc"
                    ] * 100,
            },
            {
                "Metric":
                    "Precision_Real",
                "Value":
                    crop_metrics[
                        "precision_real"
                    ],
                "Percentage":
                    crop_metrics[
                        "precision_real"
                    ] * 100,
            },
            {
                "Metric":
                    "Recall_Real",
                "Value":
                    crop_metrics[
                        "recall_real"
                    ],
                "Percentage":
                    crop_metrics[
                        "recall_real"
                    ] * 100,
            },
            {
                "Metric":
                    "F1_Real",
                "Value":
                    crop_metrics[
                        "f1_real"
                    ],
                "Percentage":
                    crop_metrics[
                        "f1_real"
                    ] * 100,
            },
            {
                "Metric":
                    "Precision_Fake",
                "Value":
                    crop_metrics[
                        "precision_fake"
                    ],
                "Percentage":
                    crop_metrics[
                        "precision_fake"
                    ] * 100,
            },
            {
                "Metric":
                    "Recall_Fake",
                "Value":
                    crop_metrics[
                        "recall_fake"
                    ],
                "Percentage":
                    crop_metrics[
                        "recall_fake"
                    ] * 100,
            },
            {
                "Metric":
                    "F1_Fake",
                "Value":
                    crop_metrics[
                        "f1_fake"
                    ],
                "Percentage":
                    crop_metrics[
                        "f1_fake"
                    ] * 100,
            },
        ]
    )

    crop_metrics_dataframe.to_csv(
        CROP_METRICS_PATH,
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


    crop_confusion_dataframe = pd.DataFrame(
        crop_confusion,
        index=[
            "Actual_Real",
            "Actual_Fake",
        ],
        columns=[
            "Predicted_Real",
            "Predicted_Fake",
        ],
    )

    crop_confusion_dataframe.to_csv(
        CROP_CONFUSION_MATRIX_CSV_PATH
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
        "FF++-Trained EfficientNet-B0\n"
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
        "FF++-Trained EfficientNet-B0\n"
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
    # Crop confusion matrix image
    # ========================================================

    crop_display = ConfusionMatrixDisplay(
        confusion_matrix=crop_confusion,
        display_labels=[
            "Real",
            "Fake",
        ],
    )

    crop_display.plot(
        values_format="d",
    )

    plt.title(
        "FF++-Trained EfficientNet-B0\n"
        "Celeb-DF Crop-Level Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        CROP_CONFUSION_MATRIX_PATH,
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
            "EfficientNet-B0 "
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
        "Video-Level ROC Curve"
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
                    "EfficientNet-B0 CNN",

                "checkpoint":
                    CHECKPOINT_PATH.name,

                "checkpoint_epoch":
                    checkpoint_epoch,

                "ffpp_validation_accuracy":
                    checkpoint_val_accuracy,

                "external_test_videos":
                    len(video_labels),

                "real_videos":
                    total_real,

                "fake_videos":
                    total_fake,

                "external_test_face_crops":
                    len(all_labels),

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

                "crop_accuracy":
                    crop_metrics[
                        "accuracy"
                    ],

                "crop_roc_auc":
                    crop_metrics[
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
            "CROSS-DATASET EVALUATION REPORT\n"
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
            "Model: EfficientNet-B0 CNN\n"
        )

        file.write(
            "Retraining on Celeb-DF: NO\n"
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
            f"Face crops evaluated: "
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
            "\n\nSECONDARY RESULT — CROP LEVEL\n"
        )

        file.write(
            "-" * 65
            + "\n"
        )

        file.write(
            f"Crop Accuracy: "
            f"{crop_metrics['accuracy'] * 100:.2f}%\n"
        )

        file.write(
            f"Crop Balanced Accuracy: "
            f"{crop_metrics['balanced_accuracy'] * 100:.2f}%\n"
        )

        file.write(
            f"Crop ROC-AUC: "
            f"{crop_metrics['roc_auc'] * 100:.2f}%\n\n"
        )

        file.write(
            crop_report_text
        )

        file.write(
            "\n\nINTERPRETATION\n"
        )

        file.write(
            "-" * 65
            + "\n"
        )

        file.write(
            "This experiment evaluates "
            "cross-dataset generalisation. "
            "The EfficientNet-B0 model was trained "
            "only on FaceForensics++ C23 and was "
            "evaluated on Celeb-DF v2 without "
            "retraining or fine-tuning.\n"
        )

        file.write(
            "Video-level metrics are treated as "
            "the primary result because multiple "
            "face crops originate from the same "
            "source video and should not be treated "
            "as fully independent test samples.\n"
        )


    # ========================================================
    # Final summary
    # ========================================================

    print(
        "\n"
        + "=" * 75
    )

    print(
        "CROSS-DATASET EVALUATION COMPLETE"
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
        "- cross_dataset_report.txt"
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
        "- crop_level_metrics.csv"
    )

    print(
        "- crop_predictions.csv"
    )

    print(
        "- crop_confusion_matrix.csv"
    )

    print(
        "- crop_confusion_matrix.png"
    )

    print(
        "- evaluation_summary.csv"
    )


if __name__ == "__main__":

    main()