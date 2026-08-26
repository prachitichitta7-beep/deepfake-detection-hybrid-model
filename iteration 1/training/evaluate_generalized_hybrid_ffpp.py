import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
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


# ============================================================
# Project setup
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from training.sequence_dataset import DeepfakeSequenceDataset
#from models.hybrid_model import HybridDeepfakeDetector

from models.generalized_hybrid_model import (
    GeneralizedHybridDeepfakeDetector,
)


# ============================================================
# Configuration
# ============================================================
#TEST_DIR = PROJECT_ROOT / "datasets/Celeb-DF/processed/test"
TEST_DIR = PROJECT_ROOT / "datasets/FaceForensics++/processed/test"

#CHECKPOINT_PATH = (
#   PROJECT_ROOT
#   / "training/checkpoints/hybrid_expanded_best.pth"
#)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "training/checkpoints/generalized_hybrid_best.pth"
)

BASELINE_CHECKPOINT = (
    PROJECT_ROOT
    / "training/checkpoints/cnn_baseline_expanded_best.pth"
)

#RESULTS_DIR = PROJECT_ROOT / "results/hybrid_expanded"
#RESULTS_DIR = PROJECT_ROOT / "results/hybrid_ffpp"
RESULTS_DIR = (
    PROJECT_ROOT
    / "results/generalized_hybrid_ffpp"
)

METRICS_PATH = RESULTS_DIR / "test_metrics.csv"
PREDICTIONS_PATH = RESULTS_DIR / "test_predictions.csv"
REPORT_PATH = RESULTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = RESULTS_DIR / "roc_curve.png"

SEQUENCE_LENGTH = 10
BATCH_SIZE = 1
NUM_WORKERS = 0

CLASS_NAMES = ["REAL", "FAKE"]


# ============================================================
# Device
# ============================================================
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
#print("HYBRID CNN-TRANSFORMER TEST EVALUATION")
print("GENERALIZED HYBRID TEST EVALUATION")
print("=" * 70)
print(f"Using device: {device}")
print(f"Hybrid checkpoint: {CHECKPOINT_PATH}")
print(f"Test directory: {TEST_DIR}")
print("=" * 70)


# ============================================================
# Validate paths
# ============================================================
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Hybrid checkpoint not found: {CHECKPOINT_PATH}"
    )

if not BASELINE_CHECKPOINT.exists():
    raise FileNotFoundError(
        f"Baseline checkpoint not found: {BASELINE_CHECKPOINT}"
    )

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_DIR}"
    )

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Load test dataset
# ============================================================
test_dataset = DeepfakeSequenceDataset(
    TEST_DIR,
    sequence_length=SEQUENCE_LENGTH,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)

print("\nTest dataset summary")
print(f"Test videos: {len(test_dataset)}")
print(f"Sequence length: {SEQUENCE_LENGTH}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Test batches: {len(test_loader)}")


# ============================================================
# Load hybrid model
# ============================================================
#model = HybridDeepfakeDetector(
#    num_classes=2,
#    baseline_checkpoint=BASELINE_CHECKPOINT,
#    freeze_cnn=True,
#).to(device)

model = GeneralizedHybridDeepfakeDetector(
    num_classes=2,
    baseline_checkpoint=BASELINE_CHECKPOINT,
    unfreeze_last_blocks=True,
).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
)

if "model_state_dict" in checkpoint:
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
else:
    model.load_state_dict(checkpoint)

saved_epoch = checkpoint.get("epoch", "unknown")
saved_val_accuracy = checkpoint.get(
    "val_accuracy",
    "unknown",
)

print("\nCheckpoint information")
print(f"Saved epoch: {saved_epoch}")

if isinstance(saved_val_accuracy, (int, float)):
    print(
        f"Saved validation accuracy: "
        f"{saved_val_accuracy:.2f}%"
    )
else:
    print(
        f"Saved validation accuracy: "
        f"{saved_val_accuracy}"
    )

model.eval()


# ============================================================
# Evaluation
# ============================================================
all_labels = []
all_predictions = []
all_fake_probabilities = []
all_video_names = []

with torch.no_grad():
    for batch_index, (sequences, labels) in enumerate(
        test_loader,
        start=1,
    ):
        sequences = sequences.to(device)
        labels = labels.to(device)

        outputs = model(sequences)

        probabilities = torch.softmax(
            outputs,
            dim=1,
        )

        fake_probabilities = probabilities[:, 1]
        predictions = outputs.argmax(dim=1)

        all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_fake_probabilities.extend(
            fake_probabilities.cpu().numpy().tolist()
        )

        sample_index = batch_index - 1

        if sample_index < len(test_dataset.samples):
            video_name = test_dataset.samples[
                sample_index
            ]["video_folder"].name
        else:
            video_name = f"video_{sample_index}"

        all_video_names.append(video_name)

        if (
            batch_index % 25 == 0
            or batch_index == len(test_loader)
        ):
            print(
                f"Evaluated batch "
                f"{batch_index}/{len(test_loader)}"
            )


# ============================================================
# Metrics
# ============================================================
accuracy = accuracy_score(
    all_labels,
    all_predictions,
)

precision = precision_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0,
)

recall = recall_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0,
)

f1 = f1_score(
    all_labels,
    all_predictions,
    pos_label=1,
    zero_division=0,
)

roc_auc = roc_auc_score(
    all_labels,
    all_fake_probabilities,
)

cm = confusion_matrix(
    all_labels,
    all_predictions,
)

report = classification_report(
    all_labels,
    all_predictions,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
)


# ============================================================
# Print results
# ============================================================
print("\n" + "=" * 70)
#print("HYBRID MODEL TEST RESULTS")
print("GENERALIZED HYBRID TEST RESULTS")
print("=" * 70)
print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")
print(f"ROC-AUC:   {roc_auc * 100:.2f}%")

print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")
print(report)


# ============================================================
# Save metrics
# ============================================================
with METRICS_PATH.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.writer(file)

    writer.writerow(["metric", "value"])
    writer.writerow(["accuracy", accuracy])
    writer.writerow(["precision_fake", precision])
    writer.writerow(["recall_fake", recall])
    writer.writerow(["f1_fake", f1])
    writer.writerow(["roc_auc", roc_auc])

    writer.writerow(
        ["true_real_pred_real", int(cm[0, 0])]
    )

    writer.writerow(
        ["true_real_pred_fake", int(cm[0, 1])]
    )

    writer.writerow(
        ["true_fake_pred_real", int(cm[1, 0])]
    )

    writer.writerow(
        ["true_fake_pred_fake", int(cm[1, 1])]
    )


# ============================================================
# Save video-level predictions
# ============================================================
with PREDICTIONS_PATH.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.writer(file)

    writer.writerow(
        [
            "video_name",
            "true_numeric_label",
            "true_class",
            "predicted_numeric_label",
            "predicted_class",
            "fake_probability",
            "correct",
        ]
    )

    for (
        video_name,
        true_label,
        predicted_label,
        fake_probability,
    ) in zip(
        all_video_names,
        all_labels,
        all_predictions,
        all_fake_probabilities,
    ):
        writer.writerow(
            [
                video_name,
                true_label,
                CLASS_NAMES[true_label],
                predicted_label,
                CLASS_NAMES[predicted_label],
                round(fake_probability, 6),
                true_label == predicted_label,
            ]
        )


# ============================================================
# Save classification report
# ============================================================
with REPORT_PATH.open(
    "w",
    encoding="utf-8",
) as file:
    file.write(
        "Hybrid CNN-Transformer Classification Report\n"
    )

    file.write("=" * 45 + "\n\n")
    file.write(report)


# ============================================================
# Confusion matrix figure
# ============================================================
plt.figure(figsize=(6, 5))

plt.imshow(
    cm,
    interpolation="nearest",
)

plt.title(
    "Hybrid CNN-Transformer Confusion Matrix"
)

plt.colorbar()

tick_marks = np.arange(
    len(CLASS_NAMES)
)

plt.xticks(
    tick_marks,
    CLASS_NAMES,
)

plt.yticks(
    tick_marks,
    CLASS_NAMES,
)

for row_index in range(cm.shape[0]):
    for column_index in range(cm.shape[1]):
        plt.text(
            column_index,
            row_index,
            str(cm[row_index, column_index]),
            horizontalalignment="center",
            verticalalignment="center",
        )

plt.ylabel("Actual class")
plt.xlabel("Predicted class")
plt.tight_layout()

plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=300,
)

plt.close()


# ============================================================
# ROC curve figure
# ============================================================
false_positive_rate, true_positive_rate, _ = roc_curve(
    all_labels,
    all_fake_probabilities,
)

plt.figure(figsize=(6, 5))

plt.plot(
    false_positive_rate,
    true_positive_rate,
    label=f"Hybrid AUC = {roc_auc:.4f}",
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier",
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Hybrid CNN-Transformer ROC Curve")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    ROC_CURVE_PATH,
    dpi=300,
)

plt.close()


# ============================================================
# Final output
# ============================================================
print("\n" + "=" * 70)
#print("HYBRID EVALUATION COMPLETE")
print("GENERALIZED HYBRID EVALUATION COMPLETE")
print("=" * 70)
print(f"Metrics: {METRICS_PATH}")
print(f"Predictions: {PREDICTIONS_PATH}")
print(f"Classification report: {REPORT_PATH}")
print(f"Confusion matrix: {CONFUSION_MATRIX_PATH}")
print(f"ROC curve: {ROC_CURVE_PATH}")
print("=" * 70)