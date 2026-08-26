from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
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
from torch.utils.data import DataLoader
from tqdm import tqdm


# ============================================================
# Project setup
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from configs.config import (
    DEVICE,
    NUM_WORKERS,
    RESULTS_ROOT,
)

from models.hybrid_model import (
    HybridDeepfakeModel,
)

from training.sequence_dataset import (
    FFPPSequenceDataset,
)


# ============================================================
# Configuration
# ============================================================

SEQUENCE_LENGTH = 10

HYBRID_BATCH_SIZE = 2

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "hybrid_ffpp_best.pth"
)

RESULTS_DIR = (
    RESULTS_ROOT
    / "hybrid_ffpp"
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
# Utility
# ============================================================

def safe_value(
    value,
    default="",
):

    if value is None:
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
        "EFFICIENTNET + TRANSFORMER "
        "HYBRID EVALUATION"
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
    # Results folder
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # Test dataset
    # ========================================================

    print(
        "\nLoading FF++ sequence test dataset..."
    )

    test_dataset = FFPPSequenceDataset(
        split="test",
        sequence_length=SEQUENCE_LENGTH,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=HYBRID_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    print(
        f"\nTest sequences: "
        f"{len(test_dataset)}"
    )

    print(
        f"Test batches: "
        f"{len(test_loader)}"
    )


    # ========================================================
    # Load checkpoint metadata
    # ========================================================

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
    )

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


    # ========================================================
    # Load hybrid model
    # ========================================================

    print(
        "\nLoading hybrid model..."
    )

    model = HybridDeepfakeModel(
        sequence_length=SEQUENCE_LENGTH,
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

    all_sequence_indices = []


    # ========================================================
    # Test loop
    # ========================================================

    print(
        "\nRunning hybrid test evaluation..."
    )

    progress_bar = tqdm(
        test_loader,
        desc="Testing",
        unit="batch",
    )

    sequence_counter = 0

    with torch.no_grad():

        for sequences, labels in progress_bar:

            sequences = sequences.to(
                device
            )

            labels = labels.to(
                device
            )

            outputs = model(
                sequences
            )

            probabilities = torch.softmax(
                outputs,
                dim=1,
            )

            predictions = torch.argmax(
                probabilities,
                dim=1,
            )

            real_probabilities = (
                probabilities[:, 0]
            )

            fake_probabilities = (
                probabilities[:, 1]
            )

            batch_size = labels.size(0)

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

            all_sequence_indices.extend(
                range(
                    sequence_counter,
                    sequence_counter
                    + batch_size,
                )
            )

            sequence_counter += batch_size


    # ========================================================
    # Overall metrics
    # ========================================================

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )


    # ========================================================
    # REAL class metrics
    # ========================================================

    precision_real = precision_score(
        all_labels,
        all_predictions,
        pos_label=0,
        zero_division=0,
    )

    recall_real = recall_score(
        all_labels,
        all_predictions,
        pos_label=0,
        zero_division=0,
    )

    f1_real = f1_score(
        all_labels,
        all_predictions,
        pos_label=0,
        zero_division=0,
    )


    # ========================================================
    # FAKE class metrics
    # ========================================================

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


    # ========================================================
    # ROC-AUC
    # ========================================================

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
        "FINAL HYBRID TEST RESULTS"
    )

    print(
        "=" * 70
    )


    print(
        "\nOVERALL PERFORMANCE"
    )

    print(
        "-" * 60
    )

    print(
        f"Accuracy:             "
        f"{accuracy * 100:.2f}%"
    )

    print(
        f"ROC-AUC:              "
        f"{roc_auc * 100:.2f}%"
    )


    print(
        "\nREAL CLASS METRICS"
    )

    print(
        "-" * 60
    )

    print(
        f"Precision (Real):     "
        f"{precision_real * 100:.2f}%"
    )

    print(
        f"Recall (Real):        "
        f"{recall_real * 100:.2f}%"
    )

    print(
        f"F1-score (Real):      "
        f"{f1_real * 100:.2f}%"
    )


    print(
        "\nFAKE CLASS METRICS"
    )

    print(
        "-" * 60
    )

    print(
        f"Precision (Fake):     "
        f"{precision_fake * 100:.2f}%"
    )

    print(
        f"Recall (Fake):        "
        f"{recall_fake * 100:.2f}%"
    )

    print(
        f"F1-score (Fake):      "
        f"{f1_fake * 100:.2f}%"
    )


    print(
        "\nPREDICTION SUMMARY"
    )

    print(
        "-" * 60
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
        "-" * 60
    )

    print(
        f"Total Real sequences: "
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
        "-" * 60
    )

    print(
        f"Total Fake sequences: "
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
        "\nCLASSIFICATION REPORT"
    )

    print(
        "-" * 60
    )

    print(
        report_text
    )


    # ========================================================
    # test_metrics.csv
    # ========================================================

    metrics_dataframe = pd.DataFrame(
        [
            {
                "Metric": "Accuracy",
                "Value": accuracy,
                "Percentage": accuracy * 100,
            },
            {
                "Metric": "ROC_AUC",
                "Value": roc_auc,
                "Percentage": roc_auc * 100,
            },

            {
                "Metric": "Precision_Real",
                "Value": precision_real,
                "Percentage": precision_real * 100,
            },
            {
                "Metric": "Recall_Real",
                "Value": recall_real,
                "Percentage": recall_real * 100,
            },
            {
                "Metric": "F1_Real",
                "Value": f1_real,
                "Percentage": f1_real * 100,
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
    # per_class_metrics.csv
    # ========================================================

    per_class_dataframe = (
        pd.DataFrame(
            report_dict
        )
        .transpose()
    )

    per_class_dataframe.to_csv(
        PER_CLASS_METRICS_PATH,
        index=True,
    )


    # ========================================================
    # test_predictions.csv
    # ========================================================

    prediction_rows = []

    for (
        sequence_index,
        true_label,
        predicted_label,
        real_probability,
        fake_probability,
    ) in zip(
        all_sequence_indices,
        all_labels,
        all_predictions,
        all_real_probabilities,
        all_fake_probabilities,
    ):

        sequence_info = (
            test_dataset
            .sequences[
                sequence_index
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
                "sequence_index":
                    sequence_index,

                "video_id":
                    safe_value(
                        sequence_info.get(
                            "video_id"
                        )
                    ),

                "start_index":
                    safe_value(
                        sequence_info.get(
                            "start_index"
                        )
                    ),

                "sequence_length":
                    SEQUENCE_LENGTH,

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
    # confusion_matrix.csv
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
    # evaluation_summary.csv
    # ========================================================

    evaluation_summary = pd.DataFrame(
        [
            {
                "dataset":
                    "FaceForensics++ C23",

                "model":
                    "EfficientNet-B0 + Transformer",

                "checkpoint":
                    CHECKPOINT_PATH.name,

                "checkpoint_epoch":
                    checkpoint_epoch,

                "checkpoint_validation_accuracy":
                    checkpoint_val_accuracy,

                "sequence_length":
                    SEQUENCE_LENGTH,

                "test_sequences":
                    len(all_labels),

                "real_sequences":
                    total_real,

                "fake_sequences":
                    total_fake,

                "correct_predictions":
                    total_correct,

                "incorrect_predictions":
                    total_incorrect,

                "accuracy":
                    accuracy,

                "accuracy_percent":
                    accuracy * 100,

                "roc_auc":
                    roc_auc,

                "roc_auc_percent":
                    roc_auc * 100,

                "precision_real":
                    precision_real,

                "precision_real_percent":
                    precision_real * 100,

                "recall_real":
                    recall_real,

                "recall_real_percent":
                    recall_real * 100,

                "f1_real":
                    f1_real,

                "f1_real_percent":
                    f1_real * 100,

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
    # Human-readable report
    # ========================================================

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "FACEFORENSICS++ HYBRID MODEL "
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
            "Model: EfficientNet-B0 + "
            "Temporal Transformer\n"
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
            f"Sequence length: "
            f"{SEQUENCE_LENGTH}\n"
        )

        file.write(
            f"Total test sequences: "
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
            "Real = sequence from authentic "
            "FaceForensics++ video\n"
        )

        file.write(
            "Fake = sequence from manipulated/"
            "deepfake FaceForensics++ video\n\n"
        )


        file.write(
            "OVERALL RESULTS\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            f"Accuracy:             "
            f"{accuracy * 100:.2f}%\n"
        )

        file.write(
            f"ROC-AUC:              "
            f"{roc_auc * 100:.2f}%\n\n"
        )


        file.write(
            "REAL CLASS METRICS\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            f"Precision (Real):     "
            f"{precision_real * 100:.2f}%\n"
        )

        file.write(
            f"Recall (Real):        "
            f"{recall_real * 100:.2f}%\n"
        )

        file.write(
            f"F1-score (Real):      "
            f"{f1_real * 100:.2f}%\n\n"
        )


        file.write(
            "FAKE CLASS METRICS\n"
        )

        file.write(
            "-" * 60
            + "\n"
        )

        file.write(
            f"Precision (Fake):     "
            f"{precision_fake * 100:.2f}%\n"
        )

        file.write(
            f"Recall (Fake):        "
            f"{recall_fake * 100:.2f}%\n"
        )

        file.write(
            f"F1-score (Fake):      "
            f"{f1_fake * 100:.2f}%\n\n"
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
            f"Total Real sequences: "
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
            f"Total Fake sequences: "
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
            f"The hybrid model correctly classified "
            f"{total_correct} of "
            f"{len(all_labels)} held-out "
            f"FaceForensics++ sequences, "
            f"resulting in an overall accuracy "
            f"of {accuracy * 100:.2f}%.\n"
        )

        file.write(
            f"For the Real class, precision was "
            f"{precision_real * 100:.2f}%, "
            f"recall was "
            f"{recall_real * 100:.2f}%, "
            f"and F1-score was "
            f"{f1_real * 100:.2f}%.\n"
        )

        file.write(
            f"For the Fake class, precision was "
            f"{precision_fake * 100:.2f}%, "
            f"recall was "
            f"{recall_fake * 100:.2f}%, "
            f"and F1-score was "
            f"{f1_fake * 100:.2f}%.\n"
        )

        file.write(
            f"Of the {total_real} authentic "
            f"sequences, {true_real} were "
            f"correctly classified as Real and "
            f"{real_predicted_fake} were "
            f"incorrectly classified as Fake.\n"
        )

        file.write(
            f"Of the {total_fake} manipulated "
            f"sequences, {true_fake} were "
            f"correctly classified as Fake and "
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
        "EfficientNet-B0 + Transformer\n"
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
        "EfficientNet-B0 + Transformer\n"
        "Normalized Confusion Matrix"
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
            "EfficientNet-B0 + Transformer "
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
        "Hybrid FaceForensics++ ROC Curve"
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
        "HYBRID EVALUATION COMPLETE"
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