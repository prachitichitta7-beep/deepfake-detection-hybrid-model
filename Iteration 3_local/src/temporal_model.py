import torch
import torch.nn as nn

from src.models import FrameClassifier


class TemporalTransformer(nn.Module):
    def __init__(self, frame_classifier_ckpt=None, freeze_backbone=True,
                 num_layers=2, num_heads=4, dropout=0.1):
        super().__init__()
        base = FrameClassifier(pretrained=(frame_classifier_ckpt is None))
        if frame_classifier_ckpt is not None:
            base.load_state_dict(torch.load(frame_classifier_ckpt, map_location="cpu"))

        self.backbone = base
        self.feature_dim = base.feature_dim
        self.freeze_backbone = freeze_backbone

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.feature_dim, nhead=num_heads,
            dim_feedforward=self.feature_dim * 2, dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.feature_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 1),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)

        if self.freeze_backbone:
            with torch.no_grad():
                feats = self.backbone.extract_features(x)
        else:
            feats = self.backbone.extract_features(x)

        feats = feats.view(B, T, -1)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls_tokens, feats], dim=1)

        encoded = self.transformer(seq)
        cls_out = encoded[:, 0, :]
        return self.classifier(cls_out).squeeze(1)