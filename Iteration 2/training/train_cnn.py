from __future__ import annotations

import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm


# ============================================================
# Project setup
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from configs.config import (
    BATCH_SIZE,
    CHECKPOINTS_ROOT,
    DEVICE,
    LEARNING_RATE,
    NUM_EPOCHS,
    NUM_WORKERS,
    RANDOM_SEED,
    RESULTS_ROOT,
    WEIGHT_DECAY,
)

from models.efficientnet import EfficientNetBaseline
from training.dataset import FFPPDataset


# ============================================================
# Training configuration
# ============================================================

EARLY_STOPPING_PATIENCE = 3


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Training one epoch
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        loader,
        desc="Training",
        unit="batch",
    )

    for images, labels in progress_bar:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels,
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        running_accuracy = (
            100.0
            * correct
            / total
        )

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{running_accuracy:.2f}%",
        )

    epoch_loss = (
        running_loss
        / total
    )

    epoch_accuracy = (
        100.0
        * correct
        / total
    )

    return (
        epoch_loss,
        epoch_accuracy,
    )


# ============================================================
# Validation
# ============================================================

def validate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        loader,
        desc="Validation",
        unit="batch",
    )

    with torch.no_grad():

        for images, labels in progress_bar:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels,
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            running_accuracy = (
                100.0
                * correct
                / total
            )

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{running_accuracy:.2f}%",
            )

    epoch_loss = (
        running_loss
        / total
    )

    epoch_accuracy = (
        100.0
        * correct
        / total
    )

    return (
        epoch_loss,
        epoch_accuracy,
    )


# ============================================================
# Save CSV history
# ============================================================

def save_history(
    history,
    output_path: Path,
):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "learning_rate",
                "epoch_minutes",
            ],
        )

        writer.writeheader()
        writer.writerows(
            history
        )


# ============================================================
# Main
# ============================================================

def main():

    set_seed(
        RANDOM_SEED
    )

    device = torch.device(
        DEVICE
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FACEFORENSICS++ "
        "EFFICIENTNET-B0 BASELINE TRAINING"
    )

    print(
        "=" * 70
    )

    print(
        f"Device: {device}"
    )

    print(
        f"Batch size: "
        f"{BATCH_SIZE}"
    )

    print(
        f"Epochs: "
        f"{NUM_EPOCHS}"
    )

    print(
        f"Learning rate: "
        f"{LEARNING_RATE}"
    )

    print(
        f"Weight decay: "
        f"{WEIGHT_DECAY}"
    )

    # ========================================================
    # Datasets
    # ========================================================

    print(
        "\nLoading datasets..."
    )

    train_dataset = FFPPDataset(
        split="train"
    )

    val_dataset = FFPPDataset(
        split="val"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    print(
        f"\nTrain images: "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation images: "
        f"{len(val_dataset)}"
    )

    print(
        f"Train batches: "
        f"{len(train_loader)}"
    )

    print(
        f"Validation batches: "
        f"{len(val_loader)}"
    )

    # ========================================================
    # Model
    # ========================================================

    print(
        "\nLoading pretrained "
        "EfficientNet-B0..."
    )

    model = EfficientNetBaseline(
        num_classes=2,
        pretrained=True,
        dropout=0.3,
        unfreeze_last_blocks=True,
    ).to(
        device
    )

    total_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter
        in model.parameters()
        if parameter.requires_grad
    )

    print(
        f"Total parameters: "
        f"{total_parameters:,}"
    )

    print(
        f"Trainable parameters: "
        f"{trainable_parameters:,}"
    )

    print(
        "Trainable percentage: "
        f"{100 * trainable_parameters / total_parameters:.2f}%"
    )

    # ========================================================
    # Loss
    # ========================================================

    criterion = (
        nn.CrossEntropyLoss()
    )

    # ========================================================
    # Optimizer
    # ========================================================

    optimizer = optim.AdamW(
        filter(
            lambda parameter:
            parameter.requires_grad,
            model.parameters(),
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ========================================================
    # Scheduler
    # ========================================================

    scheduler = (
        optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=1,
        )
    )

    # ========================================================
    # Output paths
    # ========================================================

    CHECKPOINTS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_checkpoint_path = (
        CHECKPOINTS_ROOT
        / "efficientnet_ffpp_simple_best.pth"
    )

    latest_checkpoint_path = (
        CHECKPOINTS_ROOT
        / "efficientnet_ffpp_simple_latest.pth"
    )

    history_path = (
        RESULTS_ROOT
        / "efficientnet_ffpp_simple_history.csv"
    )

    # ========================================================
    # Training state
    # ========================================================

    best_val_accuracy = 0.0

    best_val_loss = float(
        "inf"
    )

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    print(
        "\nStarting training..."
    )

    # ========================================================
    # Epoch loop
    # ========================================================

    for epoch in range(
        1,
        NUM_EPOCHS + 1,
    ):

        print(
            "\n"
            + "=" * 70
        )

        print(
            f"EPOCH "
            f"{epoch}/"
            f"{NUM_EPOCHS}"
        )

        print(
            "=" * 70
        )

        epoch_start = (
            time.time()
        )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        (
            train_loss,
            train_accuracy,
        ) = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        # ----------------------------------------------------
        # Validate
        # ----------------------------------------------------

        (
            val_loss,
            val_accuracy,
        ) = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step(
            val_loss
        )

        current_learning_rate = (
            optimizer
            .param_groups[0]["lr"]
        )

        epoch_minutes = (
            time.time()
            - epoch_start
        ) / 60

        # ----------------------------------------------------
        # Print results
        # ----------------------------------------------------

        print(
            "\nEpoch results"
        )

        print(
            f"Train loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Train accuracy: "
            f"{train_accuracy:.2f}%"
        )

        print(
            f"Validation loss: "
            f"{val_loss:.4f}"
        )

        print(
            f"Validation accuracy: "
            f"{val_accuracy:.2f}%"
        )

        print(
            f"Learning rate: "
            f"{current_learning_rate:.8f}"
        )

        print(
            f"Epoch time: "
            f"{epoch_minutes:.2f} minutes"
        )

        # ----------------------------------------------------
        # Save history
        # ----------------------------------------------------

        history.append(
            {
                "epoch":
                    epoch,

                "train_loss":
                    train_loss,

                "train_accuracy":
                    train_accuracy,

                "val_loss":
                    val_loss,

                "val_accuracy":
                    val_accuracy,

                "learning_rate":
                    current_learning_rate,

                "epoch_minutes":
                    epoch_minutes,
            }
        )

        save_history(
            history,
            history_path,
        )

        # ----------------------------------------------------
        # Latest checkpoint
        # ----------------------------------------------------

        torch.save(
            {
                "epoch":
                    epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "train_loss":
                    train_loss,

                "train_accuracy":
                    train_accuracy,

                "val_loss":
                    val_loss,

                "val_accuracy":
                    val_accuracy,
            },
            latest_checkpoint_path,
        )

        # ----------------------------------------------------
        # Best checkpoint
        # ----------------------------------------------------

        if (
            val_accuracy
            > best_val_accuracy
        ):

            best_val_accuracy = (
                val_accuracy
            )

            best_val_loss = (
                val_loss
            )

            best_epoch = (
                epoch
            )

            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch":
                        epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "train_loss":
                        train_loss,

                    "train_accuracy":
                        train_accuracy,

                    "val_loss":
                        val_loss,

                    "val_accuracy":
                        val_accuracy,

                    "trainable_parameters":
                        trainable_parameters,
                },
                best_checkpoint_path,
            )

            print(
                "\n✓ NEW BEST MODEL SAVED"
            )

            print(
                f"Validation accuracy: "
                f"{val_accuracy:.2f}%"
            )

            print(
                f"Checkpoint: "
                f"{best_checkpoint_path}"
            )

        else:

            epochs_without_improvement += 1

            print(
                "\nValidation accuracy "
                "did not improve."
            )

            print(
                f"Early stopping: "
                f"{epochs_without_improvement}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                "\nEARLY STOPPING TRIGGERED"
            )

            break

    # ========================================================
    # Final summary
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"Best epoch: "
        f"{best_epoch}"
    )

    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print(
        f"Best validation loss: "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Best checkpoint: "
        f"{best_checkpoint_path}"
    )

    print(
        f"Latest checkpoint: "
        f"{latest_checkpoint_path}"
    )

    print(
        f"Training history: "
        f"{history_path}"
    )


if __name__ == "__main__":
    main()