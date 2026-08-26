import torch
import torch.nn as nn
import torchvision.models as models


class FrameClassifier(nn.Module):
    def __init__(self, pretrained=True, dropout=0.3):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.feature_dim = backbone.classifier[1].in_features

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 1),
        )

    def extract_features(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        feats = self.extract_features(x)
        logits = self.classifier(feats).squeeze(1)
        return logits