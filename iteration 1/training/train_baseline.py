import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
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
TRAIN_DIR = PROJECT_ROOT / "datasets/Celeb-DF/processed/train"
VAL_DIR = PROJECT_ROOT / "datasets/Celeb-DF/processed/val"

CHECKPOINT_DIR = PROJECT_ROOT / "training/checkpoints"

BEST_MODEL_PATH = CHECKPOINT_DIR / "cnn_baseline_expanded_best.pth"
LATEST_MODEL_PATH = CHECKPOINT_DIR / "cnn_baseline_expanded_latest.pth"
LOG_PATH = CHECKPOINT_DIR / "cnn_baseline_expanded_training_log.csv"

BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

NUM_WORKERS = 0
EARLY_STOPPING_PATIENCE = 3
RANDOM_SEED = 42


# ============================================================
# Reproducibility
# ============================================================
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# Device
# ============================================================
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("XCEPTION BASELINE TRAINING")
print("=" * 70)
print(f"Using device: {device}")

if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("CUDA is not available. Training will use the CPU.")

print("=" * 70)


# ============================================================
# Load datasets
# ============================================================
train_dataset = DeepfakeDataset(TRAIN_DIR)
val_dataset = DeepfakeDataset(VAL_DIR)

pin_memory = device.type == "cuda"

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=pin_memory,
)

print("\nDataset summary")
print(f"Training images: {len(train_dataset)}")
print(f"Validation images: {len(val_dataset)}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")


# ============================================================
# Model, loss and optimiser
# ============================================================
model = XceptionBaseline(
    num_classes=2
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=1,
)


# ============================================================
# Checkpoint and CSV setup
# ============================================================
CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

with LOG_PATH.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.writer(file)

    writer.writerow(
        [
            "epoch",
            "train_loss",
            "train_accuracy",
            "validation_loss",
            "validation_accuracy",
            "learning_rate",
            "epoch_seconds",
        ]
    )


# ============================================================
# Training state
# ============================================================
best_val_accuracy = 0.0
best_val_loss = float("inf")
epochs_without_improvement = 0


# ============================================================
# Training loop
# ============================================================
for epoch in range(EPOCHS):
    epoch_start_time = time.perf_counter()

    print("\n" + "=" * 70)
    print(f"Epoch {epoch + 1}/{EPOCHS}")
    print("=" * 70)

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------
    model.train()

    train_running_loss = 0.0
    train_correct = 0
    train_total = 0

    for batch_index, (images, labels) in enumerate(
        train_loader,
        start=1,
    ):
        images = images.to(
            device,
            non_blocking=pin_memory,
        )

        labels = labels.to(
            device,
            non_blocking=pin_memory,
        )

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_total += labels.size(0)

        train_correct += (
            predictions == labels
        ).sum().item()

        if (
            batch_index % 100 == 0
            or batch_index == len(train_loader)
        ):
            current_accuracy = (
                100.0 * train_correct / train_total
            )

            print(
                f"Training batch "
                f"{batch_index}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f} | "
                f"Running Acc: {current_accuracy:.2f}%"
            )

    train_loss = (
        train_running_loss / len(train_loader)
    )

    train_accuracy = (
        100.0 * train_correct / train_total
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------
    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(
                device,
                non_blocking=pin_memory,
            )

            labels = labels.to(
                device,
                non_blocking=pin_memory,
            )

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_total += labels.size(0)

            val_correct += (
                predictions == labels
            ).sum().item()

    val_loss = (
        val_running_loss / len(val_loader)
    )

    val_accuracy = (
        100.0 * val_correct / val_total
    )

    scheduler.step(val_loss)

    current_learning_rate = (
        optimizer.param_groups[0]["lr"]
    )

    epoch_seconds = (
        time.perf_counter() - epoch_start_time
    )

    # --------------------------------------------------------
    # Print epoch results
    # --------------------------------------------------------
    print("\nEpoch results")
    print(f"Train loss: {train_loss:.4f}")
    print(f"Train accuracy: {train_accuracy:.2f}%")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_accuracy:.2f}%")
    print(f"Learning rate: {current_learning_rate:.8f}")
    print(f"Epoch duration: {epoch_seconds / 60:.2f} minutes")

    # --------------------------------------------------------
    # Save latest checkpoint
    # --------------------------------------------------------
    latest_checkpoint = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "best_val_accuracy": best_val_accuracy,
    }

    torch.save(
        latest_checkpoint,
        LATEST_MODEL_PATH,
    )

    # --------------------------------------------------------
    # Save best checkpoint
    # --------------------------------------------------------
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_val_loss = val_loss
        epochs_without_improvement = 0

        best_checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }

        torch.save(
            best_checkpoint,
            BEST_MODEL_PATH,
        )

        print(f"New best model saved: {BEST_MODEL_PATH}")

    else:
        epochs_without_improvement += 1

        print(
            "Validation accuracy did not improve. "
            f"Early stopping counter: "
            f"{epochs_without_improvement}/"
            f"{EARLY_STOPPING_PATIENCE}"
        )

    # --------------------------------------------------------
    # Save epoch results to CSV
    # --------------------------------------------------------
    with LOG_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                epoch + 1,
                round(train_loss, 6),
                round(train_accuracy, 4),
                round(val_loss, 6),
                round(val_accuracy, 4),
                current_learning_rate,
                round(epoch_seconds, 2),
            ]
        )

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------
    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):
        print(
            "\nEarly stopping triggered because validation "
            "accuracy stopped improving."
        )
        break


# ============================================================
# Final summary
# ============================================================
print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)
print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
print(f"Best validation loss: {best_val_loss:.4f}")
print(f"Best model: {BEST_MODEL_PATH}")
print(f"Latest model: {LATEST_MODEL_PATH}")
print(f"Training log: {LOG_PATH}")
print("=" * 70)