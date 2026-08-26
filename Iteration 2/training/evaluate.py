from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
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
    FFPP_SPLIT_MANIFEST_PATH,
    NUM_WORKERS,
    RESULTS_ROOT,
)

from models.efficientnet import EfficientNetBaseline


# ============================================================
# Evaluation configuration
# ============================================================

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "efficientnet_ffpp_best.pth"
)

RESULTS_DIR = (
    RESULTS_ROOT
    / "baseline_ffpp"
)


# ============================================================
# Output files
# ============================================================

REPORT_PATH = (
    RESULTS_DIR
    / "classification_report.txt"
)

TEST_METRICS_PATH = (
    RESULTS_DIR
    / "test_metrics.csv"
)

PREDICTIONS_PATH = (
    RESULTS_DIR
    / "test_predictions.csv"
)

PER_CLASS_METRICS_PATH = (
    RESULTS_DIR
    / "per_class_metrics.csv"
)

CONFUSION_MATRIX_CSV_PATH = (
    RESULTS_DIR
    / "confusion_matrix.csv"
)

CONFUSION_MATRIX_PATH = (
    RESULTS_DIR
    / "confusion_matrix.png"
)

NORMALIZED_CONFUSION_MATRIX_PATH = (
    RESULTS_DIR
    / "confusion_matrix_normalized.png"
)

ROC_CURVE_PATH = (
    RESULTS_DIR
    / "roc_curve.png"
)

EVALUATION_SUMMARY_PATH = (
    RESULTS_DIR
    / "evaluation_summary.csv"
)


# ============================================================
# IMPORTANT:
# Preprocessing used by original 77.05% checkpoint
# ============================================================

ORIGINAL_EVAL_TRANSFORM = transforms.Compose(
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
# Test dataset
# ============================================================

class FFPPTestDataset(Dataset):
    """
    Held-out FaceForensics++ test dataset.

    Uses the exact preprocessing expected by the original
    EfficientNet checkpoint.
    """

    def __init__(
        self,
        manifest_path: Path,
    ) -> None:

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found: {manifest_path}"
            )

        dataframe = pd.read_csv(
            manifest_path
        )

        required_columns = {
            "split",
            "label",
            "face_path",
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
            dataframe[
                dataframe["split"] == "test"
            ]
            .reset_index(drop=True)
        )

        if self.dataframe.empty:
            raise RuntimeError(
                "No test samples found in manifest."
            )

        self.transform = ORIGINAL_EVAL_TRANSFORM

        real_count = int(
            (
                self.dataframe["label"] == 0
            ).sum()
        )

        fake_count = int(
            (
                self.dataframe["label"] == 1
            ).sum()
        )

        print("TEST dataset loaded")
        print(
            f"Total face crops: "
            f"{len(self.dataframe)}"
        )
        print(
            f"Real: {real_count}"
        )
        print(
            f"Fake: {fake_count}"
        )
        print(
            "Evaluation preprocessing: "
            "original checkpoint normalization"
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
                f"Image not found: {image_path}"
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
# Utility
# ============================================================

def safe_value(
    row: pd.Series,
    column: str,
    default: str = "",
):

    if column not in row.index:
        return default

    value = row[column]

    if pd.isna(value):
        return default

    return value


# ============================================================
# Main evaluation
# ============================================================

def main() -> None:

    device = torch.device(
        DEVICE
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FACEFORENSICS++ "
        "EFFICIENTNET-B0 BASELINE EVALUATION"
    )

    print(
        "=" * 70
    )

    print(
        f"Device: {device}"
    )

    print(
        f"Checkpoint: "
        f"{CHECKPOINT_PATH}"
    )


    # ========================================================
    # Validate checkpoint
    # ========================================================

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: "
            f"{CHECKPOINT_PATH}"
        )


    # ========================================================
    # Results directory
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # Load test dataset
    # ========================================================

    print(
        "\nLoading held-out FF++ test split..."
    )

    test_dataset = FFPPTestDataset(
        FFPP_SPLIT_MANIFEST_PATH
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
        f"\nTest samples: "
        f"{len(test_dataset)}"
    )

    print(
        f"Test batches: "
        f"{len(test_loader)}"
    )


    # ========================================================
    # Load model
    # ========================================================

    print(
        "\nLoading EfficientNet-B0..."
    )

    model = EfficientNetBaseline(
        num_classes=2,
        pretrained=False,
        dropout=0.3,
        unfreeze_last_blocks=True,
    ).to(
        device
    )


    # ========================================================
    # Load checkpoint
    # ========================================================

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
            "Checkpoint validation accuracy: "
            f"{checkpoint_val_accuracy:.2f}%"
        )


    # ========================================================
    # Prediction storage
    # ========================================================

    all_labels = []
    all_predictions = []

    all_real_probabilities = []
    all_fake_probabilities = []

    all_indices = []


    # ========================================================
    # Run test evaluation
    # ========================================================

    print(
        "\nRunning held-out test evaluation..."
    )

    progress_bar = tqdm(
        test_loader,
        desc="Testing",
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
                probabilities[
                    :,
                    0
                ]
            )

            fake_probabilities = (
                probabilities[
                    :,
                    1
                ]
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
    # Overall metrics
    # ========================================================

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    precision_fake = precision_score(
        all_labels,
        all_predictions,
        pos_label=1,
        zero_division=0,
    )

    recall_fake = recall_score(
        all_labels,
        all_predictions,
        pos_label=1,
        zero_division=0,
    )

    f1_fake = f1_score(
        all_labels,
        all_predictions,
        pos_label=1,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        all_labels,
        all_fake_probabilities,
    )


    # ========================================================
    # Confusion matrix
    # ========================================================

    confusion = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[
            0,
            1,
        ],
    )


    true_real = int(
        confusion[0, 0]
    )

    real_predicted_fake = int(
        confusion[0, 1]
    )

    fake_predicted_real = int(
        confusion[1, 0]
    )

    true_fake = int(
        confusion[1, 1]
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


    real_accuracy = (
        true_real
        / total_real
        if total_real > 0
        else 0.0
    )

    fake_accuracy = (
        true_fake
        / total_fake
        if total_fake > 0
        else 0.0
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
    # Classification report
    # ========================================================

    report_text = classification_report(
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


    report_dict = classification_report(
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
        output_dict=True,
        zero_division=0,
    )


    # ========================================================
    # Terminal output
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FINAL TEST RESULTS"
    )

    print(
        "=" * 70
    )


    print(
        "\nOVERALL PERFORMANCE"
    )

    print(
        "-" * 50
    )

    print(
        f"Accuracy:          "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"Precision (Fake):  "
        f"{precision_fake * 100:.2f}%"
    )

    print(
        f"Recall (Fake):     "
        f"{recall_fake * 100:.2f}%"
    )

    print(
        f"F1-score (Fake):   "
        f"{f1_fake * 100:.2f}%"
    )

    print(
        f"ROC-AUC:           "
        f"{roc_auc * 100:.2f}%"
    )


    print(
        "\nPREDICTION SUMMARY"
    )

    print(
        "-" * 50
    )

    print(
        f"Correct predictions: "
        f"{total_correct} / "
        f"{len(all_labels)}"
    )

    print(
        f"Incorrect predictions: "
        f"{total_incorrect} / "
        f"{len(all_labels)}"
    )


    print(
        "\nREAL CLASS RESULTS"
    )

    print(
        "-" * 50
    )

    print(
        f"Total Real samples: "
        f"{total_real}"
    )

    print(
        "Correctly predicted as Real: "
        f"{true_real}"
    )

    print(
        "Incorrectly predicted as Fake: "
        f"{real_predicted_fake}"
    )

    print(
        f"Real-class accuracy: "
        f"{real_accuracy * 100:.2f}%"
    )


    print(
        "\nFAKE CLASS RESULTS"
    )

    print(
        "-" * 50
    )

    print(
        f"Total Fake samples: "
        f"{total_fake}"
    )

    print(
        "Correctly predicted as Fake: "
        f"{true_fake}"
    )

    print(
        "Incorrectly predicted as Real: "
        f"{fake_predicted_real}"
    )

    print(
        f"Fake-class accuracy: "
        f"{fake_accuracy * 100:.2f}%"
    )


    print(
        "\nCONFUSION MATRIX"
    )

    print(
        "-" * 50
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
        "\nCLASSIFICATION REPORT"
    )

    print(
        "-" * 50
    )

    print(
        report_text
    )


    # ========================================================
    # Save main metrics CSV
    # ========================================================

    metrics_dataframe = pd.DataFrame(
        [
            {
                "Metric": "Accuracy",
                "Value": accuracy,
                "Percentage": accuracy * 100,
            },
            {
                "Metric": "Precision_Fake",
                "Value": precision_fake,
                "Percentage": precision_fake * 100,
            },
            {
                "Metric": "Recall_Fake",
                "Value": recall_fake,
                "Percentage": recall_fake * 100,
            },
            {
                "Metric": "F1_Fake",
                "Value": f1_fake,
                "Percentage": f1_fake * 100,
            },
            {
                "Metric": "ROC_AUC",
                "Value": roc_auc,
                "Percentage": roc_auc * 100,
            },
            {
                "Metric": "Real_Class_Accuracy",
                "Value": real_accuracy,
                "Percentage": real_accuracy * 100,
            },
            {
                "Metric": "Fake_Class_Accuracy",
                "Value": fake_accuracy,
                "Percentage": fake_accuracy * 100,
            },
        ]
    )


    metrics_dataframe.to_csv(
        TEST_METRICS_PATH,
        index=False,
    )


    # ========================================================
    # Save per-class metrics CSV
    # ========================================================

    per_class_dataframe = pd.DataFrame(
        report_dict
    ).transpose()


    per_class_dataframe.to_csv(
        PER_CLASS_METRICS_PATH,
        index=True,
    )


    # ========================================================
    # Save detailed predictions CSV
    # ========================================================

    prediction_rows = []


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

        actual_name = (
            LABEL_TO_NAME[
                int(true_label)
            ]
        )

        predicted_name = (
            LABEL_TO_NAME[
                int(predicted_label)
            ]
        )

        is_correct = (
            int(true_label)
            ==
            int(predicted_label)
        )


        prediction_rows.append(
            {
                "dataset":
                    safe_value(
                        row,
                        "dataset",
                    ),

                "method":
                    safe_value(
                        row,
                        "method",
                    ),

                "video_id":
                    safe_value(
                        row,
                        "video_id",
                    ),

                "source_video":
                    safe_value(
                        row,
                        "source_video",
                    ),

                "face_path":
                    safe_value(
                        row,
                        "face_path",
                    ),

                "sample_number":
                    safe_value(
                        row,
                        "sample_number",
                    ),

                "frame_index":
                    safe_value(
                        row,
                        "frame_index",
                    ),

                "actual_label":
                    actual_name,

                "predicted_label":
                    predicted_name,

                "correct":
                    (
                        "TRUE"
                        if is_correct
                        else "FALSE"
                    ),

                "real_probability":
                    round(
                        float(
                            real_probability
                        ),
                        6,
                    ),

                "fake_probability":
                    round(
                        float(
                            fake_probability
                        ),
                        6,
                    ),
            }
        )


    predictions_dataframe = pd.DataFrame(
        prediction_rows
    )


    predictions_dataframe.to_csv(
        PREDICTIONS_PATH,
        index=False,
    )


    # ========================================================
    # Save confusion matrix CSV
    # ========================================================

    confusion_dataframe = pd.DataFrame(
        confusion,
        index=[
            "Actual_Real",
            "Actual_Fake",
        ],
        columns=[
            "Predicted_Real",
            "Predicted_Fake",
        ],
    )


    confusion_dataframe.to_csv(
        CONFUSION_MATRIX_CSV_PATH
    )


    # ========================================================
    # Save evaluation summary CSV
    # ========================================================

    evaluation_summary = pd.DataFrame(
        [
            {
                "dataset":
                    "FaceForensics++ C23",

                "model":
                    "EfficientNet-B0 CNN baseline",

                "checkpoint":
                    CHECKPOINT_PATH.name,

                "checkpoint_epoch":
                    checkpoint_epoch,

                "checkpoint_validation_accuracy":
                    checkpoint_val_accuracy,

                "test_samples":
                    len(all_labels),

                "real_samples":
                    total_real,

                "fake_samples":
                    total_fake,

                "correct_predictions":
                    total_correct,

                "incorrect_predictions":
                    total_incorrect,

                "accuracy":
                    accuracy,

                "accuracy_percent":
                    accuracy * 100,

                "precision_fake":
                    precision_fake,

                "precision_fake_percent":
                    precision_fake * 100,

                "recall_fake":
                    recall_fake,

                "recall_fake_percent":
                    recall_fake * 100,

                "f1_fake":
                    f1_fake,

                "f1_fake_percent":
                    f1_fake * 100,

                "roc_auc":
                    roc_auc,

                "roc_auc_percent":
                    roc_auc * 100,

                "real_correct":
                    true_real,

                "real_incorrect":
                    real_predicted_fake,

                "real_class_accuracy":
                    real_accuracy,

                "fake_correct":
                    true_fake,

                "fake_incorrect":
                    fake_predicted_real,

                "fake_class_accuracy":
                    fake_accuracy,
            }
        ]
    )


    evaluation_summary.to_csv(
        EVALUATION_SUMMARY_PATH,
        index=False,
    )


    # ========================================================
    # Save human-readable report
    # ========================================================

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "FACEFORENSICS++ CNN BASELINE "
            "EVALUATION REPORT\n"
        )

        file.write(
            "=" * 60
            + "\n\n"
        )


        file.write(
            "Dataset: FaceForensics++ C23 "
            "held-out test split\n"
        )

        file.write(
            "Model: EfficientNet-B0 CNN baseline\n"
        )

        file.write(
            f"Checkpoint: "
            f"{CHECKPOINT_PATH.name}\n"
        )

        file.write(
            f"Checkpoint epoch: "
            f"{checkpoint_epoch}\n"
        )

        if (
            checkpoint_val_accuracy
            is not None
        ):

            file.write(
                "Checkpoint validation accuracy: "
                f"{checkpoint_val_accuracy:.2f}%\n"
            )


        file.write(
            f"Total test samples: "
            f"{len(all_labels)}\n\n"
        )


        file.write(
            "LABEL DEFINITIONS\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            "Real = authentic, non-manipulated "
            "face crop\n"
        )

        file.write(
            "Fake = manipulated/deepfake "
            "face crop\n\n"
        )


        file.write(
            "OVERALL RESULTS\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            f"Accuracy:          "
            f"{accuracy * 100:.2f}%\n"
        )

        file.write(
            f"Precision (Fake):  "
            f"{precision_fake * 100:.2f}%\n"
        )

        file.write(
            f"Recall (Fake):     "
            f"{recall_fake * 100:.2f}%\n"
        )

        file.write(
            f"F1-score (Fake):   "
            f"{f1_fake * 100:.2f}%\n"
        )

        file.write(
            f"ROC-AUC:           "
            f"{roc_auc * 100:.2f}%\n\n"
        )


        file.write(
            "PREDICTION SUMMARY\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            f"Correct predictions:   "
            f"{total_correct} / "
            f"{len(all_labels)}\n"
        )

        file.write(
            f"Incorrect predictions: "
            f"{total_incorrect} / "
            f"{len(all_labels)}\n\n"
        )


        file.write(
            "REAL CLASS RESULTS\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            f"Total Real samples: "
            f"{total_real}\n"
        )

        file.write(
            "Correctly predicted as Real: "
            f"{true_real}\n"
        )

        file.write(
            "Incorrectly predicted as Fake: "
            f"{real_predicted_fake}\n"
        )

        file.write(
            f"Real-class accuracy: "
            f"{real_accuracy * 100:.2f}%\n\n"
        )


        file.write(
            "FAKE CLASS RESULTS\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            f"Total Fake samples: "
            f"{total_fake}\n"
        )

        file.write(
            "Correctly predicted as Fake: "
            f"{true_fake}\n"
        )

        file.write(
            "Incorrectly predicted as Real: "
            f"{fake_predicted_real}\n"
        )

        file.write(
            f"Fake-class accuracy: "
            f"{fake_accuracy * 100:.2f}%\n\n"
        )


        file.write(
            "CONFUSION MATRIX\n"
        )

        file.write(
            "-" * 60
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
            "INTERPRETATION\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            f"The model correctly classified "
            f"{total_correct} of "
            f"{len(all_labels)} test face crops, "
            f"resulting in an overall accuracy "
            f"of {accuracy * 100:.2f}%.\n"
        )

        file.write(
            f"Of the {total_real} authentic "
            f"face crops, {true_real} were "
            f"correctly identified as Real and "
            f"{real_predicted_fake} were "
            f"incorrectly classified as Fake.\n"
        )

        file.write(
            f"Of the {total_fake} manipulated "
            f"face crops, {true_fake} were "
            f"correctly detected as Fake and "
            f"{fake_predicted_real} were "
            f"incorrectly classified as Real.\n"
        )

        file.write(
            f"The model achieved an ROC-AUC "
            f"of {roc_auc * 100:.2f}%.\n\n"
        )


        file.write(
            "CLASSIFICATION REPORT\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            report_text
        )


    # ========================================================
    # Confusion matrix image
    # ========================================================

    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion,
        display_labels=[
            "Real",
            "Fake",
        ],
    )


    display.plot(
        values_format="d",
    )


    plt.title(
        "EfficientNet-B0\n"
        "FaceForensics++ Test Confusion Matrix"
    )


    plt.tight_layout()


    plt.savefig(
        CONFUSION_MATRIX_PATH,
        dpi=300,
        bbox_inches="tight",
    )


    plt.close()


    # ========================================================
    # Normalized confusion matrix image
    # ========================================================

    normalized_confusion = (
        confusion.astype(float)
        / confusion.sum(
            axis=1,
            keepdims=True,
        )
    )


    normalized_display = ConfusionMatrixDisplay(
        confusion_matrix=normalized_confusion,
        display_labels=[
            "Real",
            "Fake",
        ],
    )


    normalized_display.plot(
        values_format=".2%",
    )


    plt.title(
        "EfficientNet-B0\n"
        "FaceForensics++ Normalized Confusion Matrix"
    )


    plt.tight_layout()


    plt.savefig(
        NORMALIZED_CONFUSION_MATRIX_PATH,
        dpi=300,
        bbox_inches="tight",
    )


    plt.close()


    # ========================================================
    # ROC curve
    # ========================================================

    (
        false_positive_rate,
        true_positive_rate,
        _,
    ) = roc_curve(
        all_labels,
        all_fake_probabilities,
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
            f"(AUC = {roc_auc:.4f})"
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
        "EfficientNet-B0 "
        "FaceForensics++ ROC Curve"
    )


    plt.legend(
        loc="lower right"
    )


    plt.grid(
        alpha=0.3
    )


    plt.tight_layout()


    plt.savefig(
        ROC_CURVE_PATH,
        dpi=300,
        bbox_inches="tight",
    )


    plt.close()


    # ========================================================
    # Final summary
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "EVALUATION COMPLETE"
    )

    print(
        "=" * 70
    )


    print(
        f"Results folder:\n"
        f"{RESULTS_DIR}"
    )


    print(
        "\nGenerated files:"
    )

    print(
        "- classification_report.txt"
    )

    print(
        "- test_metrics.csv"
    )

    print(
        "- test_predictions.csv"
    )

    print(
        "- per_class_metrics.csv"
    )

    print(
        "- confusion_matrix.csv"
    )

    print(
        "- confusion_matrix.png"
    )

    print(
        "- confusion_matrix_normalized.png"
    )

    print(
        "- roc_curve.png"
    )

    print(
        "- evaluation_summary.csv"
    )


if __name__ == "__main__":

    main()