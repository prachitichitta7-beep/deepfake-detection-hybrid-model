import torch
import torch.nn as nn
from torchvision import models


class XceptionBaseline(nn.Module):
    """
    Baseline CNN model for deepfake detection.

    This uses a pretrained CNN backbone to extract spatial features
    from face images and classify them as real or fake.
    """

    def __init__(self, num_classes=2):
        super(XceptionBaseline, self).__init__()

        self.backbone = models.efficientnet_b0(weights="DEFAULT")

        in_features = self.backbone.classifier[1].in_features

        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


if __name__ == "__main__":
    model = XceptionBaseline(num_classes=2)

    dummy_input = torch.randn(1, 3, 299, 299)
    output = model(dummy_input)

    print("Xception-style CNN baseline created successfully.")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print(model)