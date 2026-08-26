from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from models.transformer import TransformerBranch


class HybridDeepfakeDetector(nn.Module):
    def __init__(
        self,
        num_classes=2,
        baseline_checkpoint=None,
        freeze_cnn=True,
    ):
        super().__init__()

        self.cnn = models.efficientnet_b0(weights=None)

        self.feature_dim = self.cnn.classifier[1].in_features
        self.cnn.classifier = nn.Identity()

        if baseline_checkpoint is not None:
            self.load_baseline_weights(baseline_checkpoint)

        if freeze_cnn:
            for parameter in self.cnn.parameters():
                parameter.requires_grad = False

        self.transformer = TransformerBranch(
            input_dim=self.feature_dim,
            embed_dim=256,
            num_heads=8,
            num_layers=2,
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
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

            # Do not copy the old two-class classifier.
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

    def forward(self, x):
        batch_size, sequence_length, channels, height, width = x.shape

        x = x.reshape(
            batch_size * sequence_length,
            channels,
            height,
            width,
        )

        features = self.cnn(x)

        features = features.reshape(
            batch_size,
            sequence_length,
            self.feature_dim,
        )

        temporal_features = self.transformer(features)

        return self.classifier(temporal_features)


if __name__ == "__main__":
    checkpoint = (
        "training/checkpoints/"
        "cnn_baseline_expanded_best.pth"
    )

    model = HybridDeepfakeDetector(
        num_classes=2,
        baseline_checkpoint=checkpoint,
        freeze_cnn=True,
    )

    dummy_input = torch.randn(
        2,
        10,
        3,
        299,
        299,
    )

    output = model(dummy_input)

    print("Hybrid model created successfully.")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)