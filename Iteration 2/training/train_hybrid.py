from __future__ import annotations

import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
    RANDOM_SEED,
    CHECKPOINTS_ROOT,
    RESULTS_ROOT,
)

from models.hybrid_model import (
    HybridDeepfakeModel,
    DEFAULT_CNN_CHECKPOINT,
)

from training.sequence_dataset import (
    FFPPSequenceDataset,
)


# ============================================================
# Hybrid training configuration
# ============================================================

SEQUENCE_LENGTH = 10

# IMPORTANT:
# One sequence = 10 full face crops.
# Batch size 2 therefore processes 20 images at once.
HYBRID_BATCH_SIZE = 2

NUM_HYBRID_EPOCHS = 5

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

EARLY_STOPPING_PATIENCE = 3


# ============================================================
# Reproducibility
# ============================================================

def set_seed(
    seed: int,
) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )


# ============================================================
# Keep frozen CNN truly frozen
# ============================================================

def keep_cnn_frozen(
    model: HybridDeepfakeModel,
) -> None:
    """
    model.train() would normally put the entire model,
    including EfficientNet BatchNorm layers, into training
    mode.

    Because the CNN is frozen, keep its feature extractor
    in evaluation mode so its running BatchNorm statistics
    are not modified during Transformer training.
    """

    if model.freeze_cnn:

        model.cnn_features.eval()

        model.cnn_avgpool.eval()


# ============================================================
# Train one epoch
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    model.train()

    # Keep frozen EfficientNet stable.
    keep_cnn_frozen(
        model
    )

    running_loss = 0.0

    correct = 0

    total = 0

    progress_bar = tqdm(
        loader,
        desc="Training",
        unit="batch",
    )

    for sequences, labels in progress_bar:

        # ----------------------------------------------------
        # sequences:
        #
        # [batch, 10, 3, 299, 299]
        # ----------------------------------------------------

        sequences = sequences.to(
            device
        )

        labels = labels.to(
            device
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        outputs = model(
            sequences
        )

        loss = criterion(
            outputs,
            labels,
        )

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        running_loss += (
            loss.item()
            * batch_size
        )

        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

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

            loss = criterion(
                outputs,
                labels,
            )

            batch_size = labels.size(0)

            running_loss += (
                loss.item()
                * batch_size
            )

            predictions = outputs.argmax(
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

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
    path: Path,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "learning_rate",
        "epoch_minutes",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            history
        )


# ============================================================
# Main
# ============================================================

def main() -> None:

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
        "EFFICIENTNET + TRANSFORMER "
        "HYBRID TRAINING"
    )

    print(
        "=" * 70
    )

    print(
        f"Device: "
        f"{device}"
    )

    print(
        f"Sequence length: "
        f"{SEQUENCE_LENGTH}"
    )

    print(
        f"Hybrid batch size: "
        f"{HYBRID_BATCH_SIZE}"
    )

    print(
        f"Epochs: "
        f"{NUM_HYBRID_EPOCHS}"
    )

    print(
        f"Learning rate: "
        f"{LEARNING_RATE}"
    )

    print(
        f"Weight decay: "
        f"{WEIGHT_DECAY}"
    )

    print(
        f"CNN checkpoint: "
        f"{DEFAULT_CNN_CHECKPOINT}"
    )


    # ========================================================
    # Datasets
    # ========================================================

    print(
        "\nLoading sequence datasets..."
    )

    train_dataset = FFPPSequenceDataset(
        split="train",
        sequence_length=SEQUENCE_LENGTH,
    )

    val_dataset = FFPPSequenceDataset(
        split="val",
        sequence_length=SEQUENCE_LENGTH,
    )


    # ========================================================
    # DataLoaders
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=HYBRID_BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=HYBRID_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    print(
        "\nSequence summary"
    )

    print(
        "-" * 50
    )

    print(
        f"Training sequences: "
        f"{len(train_dataset)}"
    )

    print(
        f"Validation sequences: "
        f"{len(val_dataset)}"
    )

    print(
        f"Training batches: "
        f"{len(train_loader)}"
    )

    print(
        f"Validation batches: "
        f"{len(val_loader)}"
    )


    # ========================================================
    # Hybrid model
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
        cnn_checkpoint_path=DEFAULT_CNN_CHECKPOINT,
    ).to(
        device
    )


    # ========================================================
    # Parameter counts
    # ========================================================

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    frozen_parameters = (
        total_parameters
        - trainable_parameters
    )

    print(
        "\nModel parameters"
    )

    print(
        "-" * 50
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
        f"Frozen parameters: "
        f"{frozen_parameters:,}"
    )

    print(
        "Trainable percentage: "
        f"{100 * trainable_parameters / total_parameters:.2f}%"
    )


    # ========================================================
    # Loss
    # ========================================================

    criterion = nn.CrossEntropyLoss()


    # ========================================================
    # Optimizer
    #
    # ONLY Transformer + classifier parameters
    # ========================================================

    optimizer = torch.optim.AdamW(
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
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=1,
            min_lr=1e-6,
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
        / "hybrid_ffpp_best.pth"
    )

    latest_checkpoint_path = (
        CHECKPOINTS_ROOT
        / "hybrid_ffpp_latest.pth"
    )

    history_path = (
        RESULTS_ROOT
        / "hybrid_ffpp_training_history.csv"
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


    # ========================================================
    # Training
    # ========================================================

    print(
        "\nStarting hybrid training..."
    )

    for epoch in range(
        1,
        NUM_HYBRID_EPOCHS + 1,
    ):

        print(
            "\n"
            + "=" * 70
        )

        print(
            f"EPOCH "
            f"{epoch}/"
            f"{NUM_HYBRID_EPOCHS}"
        )

        print(
            "=" * 70
        )

        epoch_start = time.time()


        # ----------------------------------------------------
        # Training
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
        # Validation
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


        current_lr = (
            optimizer
            .param_groups[0]["lr"]
        )


        epoch_minutes = (
            time.time()
            - epoch_start
        ) / 60


        # ----------------------------------------------------
        # Results
        # ----------------------------------------------------

        print(
            "\nEpoch results"
        )

        print(
            "-" * 50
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
            f"{current_lr:.8f}"
        )

        print(
            f"Epoch time: "
            f"{epoch_minutes:.2f} minutes"
        )


        # ----------------------------------------------------
        # History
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
                    current_lr,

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

                "learning_rate":
                    current_lr,

                "sequence_length":
                    SEQUENCE_LENGTH,

                "cnn_checkpoint":
                    str(
                        DEFAULT_CNN_CHECKPOINT
                    ),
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

                    "learning_rate":
                        current_lr,

                    "sequence_length":
                        SEQUENCE_LENGTH,

                    "cnn_checkpoint":
                        str(
                            DEFAULT_CNN_CHECKPOINT
                        ),

                    "trainable_parameters":
                        trainable_parameters,
                },
                best_checkpoint_path,
            )

            print(
                "\n✓ NEW BEST HYBRID MODEL SAVED"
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
        "HYBRID TRAINING COMPLETE"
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