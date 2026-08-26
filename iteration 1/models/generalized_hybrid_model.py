from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from models.transformer import TransformerBranch


class GeneralizedHybridDeepfakeDetector(nn.Module):
    def __init__(
        self,
        num_classes=2,
        baseline_checkpoint=None,
        unfreeze_last_blocks=True,
    ):
        super().__init__()

        # -------------------------------------------------
        # 1. EfficientNet-B0 visual encoder
        # -------------------------------------------------
        self.cnn = models.efficientnet_b0(weights=None)

        self.feature_dim = self.cnn.classifier[1].in_features

        # Remove the original EfficientNet classifier.
        self.cnn.classifier = nn.Identity()

        # -------------------------------------------------
        # 2. Load weights from the trained CNN baseline
        # -------------------------------------------------
        if baseline_checkpoint is not None:
            self.load_baseline_weights(baseline_checkpoint)

        # -------------------------------------------------
        # 3. Freeze the complete CNN first
        # -------------------------------------------------
        for parameter in self.cnn.parameters():
            parameter.requires_grad = False

        # -------------------------------------------------
        # 4. Unfreeze only the final EfficientNet blocks
        # -------------------------------------------------
        if unfreeze_last_blocks:
            self.unfreeze_final_blocks()

        # -------------------------------------------------
        # 5. Normalise frame-level CNN features
        # -------------------------------------------------
        self.feature_norm = nn.LayerNorm(self.feature_dim)

        # -------------------------------------------------
        # 6. Temporal Transformer branch
        # -------------------------------------------------
        self.transformer = TransformerBranch(
            input_dim=self.feature_dim,
            embed_dim=256,
            num_heads=8,
            num_layers=2,
        )

        # -------------------------------------------------
        # 7. Video-level classification head
        # -------------------------------------------------
        self.classifier = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def load_baseline_weights(self, checkpoint_path):
        checkpoint_path = Path(checkpoint_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        cnn_state_dict = {}

        for key, value in state_dict.items():
            if not key.startswith("backbone."):
                continue

            new_key = key.replace("backbone.", "", 1)

            # Skip the previous two-class CNN classifier.
            if new_key.startswith("classifier."):
                continue

            cnn_state_dict[new_key] = value

        missing_keys, unexpected_keys = self.cnn.load_state_dict(
            cnn_state_dict,
            strict=False,
        )

        print("Baseline CNN weights loaded.")
        print(f"Missing keys: {len(missing_keys)}")
        print(f"Unexpected keys: {len(unexpected_keys)}")

    def unfreeze_final_blocks(self):
        """
        Keep most of EfficientNet frozen, while allowing the final
        feature blocks to adapt during hybrid training.
        """

        # EfficientNet-B0 contains feature stages indexed from 0 to 8.
        # We unfreeze the last two feature stages.
        for parameter in self.cnn.features[-2:].parameters():
            parameter.requires_grad = True

        print("Final two EfficientNet feature blocks unfrozen.")

    def forward(self, x):
        """
        Expected input shape:
        [batch_size, sequence_length, channels, height, width]
        """

        batch_size, sequence_length, channels, height, width = x.shape

        # Combine the batch and temporal dimensions so each frame
        # can pass independently through EfficientNet.
        x = x.reshape(
            batch_size * sequence_length,
            channels,
            height,
            width,
        )

        frame_features = self.cnn(x)

        # Restore the temporal sequence.
        frame_features = frame_features.reshape(
            batch_size,
            sequence_length,
            self.feature_dim,
        )

        frame_features = self.feature_norm(frame_features)

        temporal_features = self.transformer(frame_features)

        logits = self.classifier(temporal_features)

        return logits

    def print_trainable_parameters(self):
        total_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        print(f"Total parameters: {total_parameters:,}")
        print(f"Trainable parameters: {trainable_parameters:,}")
        print(
            "Trainable percentage: "
            f"{100 * trainable_parameters / total_parameters:.2f}%"
        )


if __name__ == "__main__":
    checkpoint = (
        "training/checkpoints/"
        "cnn_baseline_expanded_best.pth"
    )

    model = GeneralizedHybridDeepfakeDetector(
        num_classes=2,
        baseline_checkpoint=checkpoint,
        unfreeze_last_blocks=True,
    )

    dummy_input = torch.randn(
        2,
        10,
        3,
        299,
        299,
    )

    output = model(dummy_input)

    print("\nGeneralized hybrid model created successfully.")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    model.print_trainable_parameters()   