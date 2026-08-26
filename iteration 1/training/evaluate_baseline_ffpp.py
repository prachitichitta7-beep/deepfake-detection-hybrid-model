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

from training.dataset import DeepfakeDataset
from models.xception_baseline import XceptionBaseline


# ============================================================
# Configuration
# ============================================================
#TEST_DIR = PROJECT_ROOT / "datasets/Celeb-DF/processed/test"
TEST_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "FaceForensics++"
    / "processed"
    / "test"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "training/checkpoints/cnn_baseline_expanded_best.pth"
)

#RESULTS_DIR = PROJECT_ROOT / "results/baseline_expanded"
RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "baseline_ffpp"
)

METRICS_PATH = RESULTS_DIR / "test_metrics.csv"
PREDICTIONS_PATH = RESULTS_DIR / "test_predictions.csv"
REPORT_PATH = RESULTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = RESULTS_DIR / "roc_curve.png"

BATCH_SIZE = 8
NUM_WORKERS = 0

CLASS_NAMES = ["REAL", "FAKE"]


# ============================================================
# Device
# ============================================================
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("CNN BASELINE TEST EVALUATION")
print("=" * 70)
print(f"Using device: {device}")
print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"Test directory: {TEST_DIR}")
print("=" * 70)


# ============================================================
# Validate paths
# ============================================================
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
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
test_dataset = DeepfakeDataset(TEST_DIR)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=device.type == "cuda",
)

print("\nTest dataset summary")
print(f"Test images: {len(test_dataset)}")
print(f"Test batches: {len(test_loader)}")
print(f"Batch size: {BATCH_SIZE}")


# ============================================================
# Load model
# ============================================================
model = XceptionBaseline(
    num_classes=2
).to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
)

# The new training script stores a checkpoint dictionary.
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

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

else:
    # Compatibility with an older raw state-dict checkpoint.
    model.load_state_dict(checkpoint)

model.eval()


# ============================================================
# Evaluation
# ============================================================
all_labels = []
all_predictions = []
all_fake_probabilities = []
all_image_paths = []

processed_images = 0

with torch.no_grad():
    for batch_index, (images, labels) in enumerate(
        test_loader,
        start=1,
    ):
        images = images.to(
            device,
            non_blocking=device.type == "cuda",
        )

        labels = labels.to(
            device,
            non_blocking=device.type == "cuda",
        )

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1,
        )

        fake_probabilities = probabilities[:, 1]
        predictions = outputs.argmax(dim=1)

        batch_size = labels.size(0)

        start_index = processed_images
        end_index = processed_images + batch_size

        batch_paths = test_dataset.images[
            start_index:end_index
        ]

        all_image_paths.extend(
            str(path.relative_to(PROJECT_ROOT))
            for path in batch_paths
        )

        all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_fake_probabilities.extend(
            fake_probabilities.cpu().numpy().tolist()
        )

        processed_images += batch_size

        if (
            batch_index % 100 == 0
            or batch_index == len(test_loader)
        ):
            print(
                f"Evaluated batch "
                f"{batch_index}/{len(test_loader)}"
            )


# ============================================================
# Calculate metrics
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
print("CNN BASELINE TEST RESULTS")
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
# Save summary metrics
# ============================================================
with METRICS_PATH.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.writer(file)

    writer.writerow(
        [
            "metric",
            "value",
        ]
    )

    writer.writerow(
        ["accuracy", accuracy]
    )

    writer.writerow(
        ["precision_fake", precision]
    )

    writer.writerow(
        ["recall_fake", recall]
    )

    writer.writerow(
        ["f1_fake", f1]
    )

    writer.writerow(
        ["roc_auc", roc_auc]
    )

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
# Save image-level predictions
# ============================================================
with PREDICTIONS_PATH.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.writer(file)

    writer.writerow(
        [
            "image_path",
            "true_numeric_label",
            "true_class",
            "predicted_numeric_label",
            "predicted_class",
            "fake_probability",
            "correct",
        ]
    )

    for (
        image_path,
        true_label,
        predicted_label,
        fake_probability,
    ) in zip(
        all_image_paths,
        all_labels,
        all_predictions,
        all_fake_probabilities,
    ):
        writer.writerow(
            [
                image_path,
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
        "CNN Baseline Classification Report\n"
    )

    file.write(
        "=" * 40 + "\n\n"
    )

    file.write(report)


# ============================================================
# Save confusion matrix figure
# ============================================================
plt.figure(
    figsize=(6, 5)
)

plt.imshow(
    cm,
    interpolation="nearest",
)

plt.title(
    "CNN Baseline Confusion Matrix"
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

threshold = cm.max() / 2.0

for row_index in range(
    cm.shape[0]
):
    for column_index in range(
        cm.shape[1]
    ):
        plt.text(
            column_index,
            row_index,
            str(cm[row_index, column_index]),
            horizontalalignment="center",
            verticalalignment="center",
        )

plt.ylabel(
    "Actual class"
)

plt.xlabel(
    "Predicted class"
)

plt.tight_layout()

plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=300,
)

plt.close()


# ============================================================
# Save ROC curve figure
# ============================================================
false_positive_rate, true_positive_rate, _ = roc_curve(
    all_labels,
    all_fake_probabilities,
)

plt.figure(
    figsize=(6, 5)
)

plt.plot(
    false_positive_rate,
    true_positive_rate,
    label=f"CNN Baseline AUC = {roc_auc:.4f}",
)

plt.plot(
    [0, 1],
    [0, 1],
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
    "CNN Baseline ROC Curve"
)

plt.legend(
    loc="lower right"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    ROC_CURVE_PATH,
    dpi=300,
)

plt.close()


# ============================================================
# Final output paths
# ============================================================
print("\n" + "=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)
print(f"Metrics: {METRICS_PATH}")
print(f"Predictions: {PREDICTIONS_PATH}")
print(f"Classification report: {REPORT_PATH}")
print(f"Confusion matrix: {CONFUSION_MATRIX_PATH}")
print(f"ROC curve: {ROC_CURVE_PATH}")
print("=" * 70)