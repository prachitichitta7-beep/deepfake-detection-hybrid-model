import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    confusion_matrix, classification_report,
)

from src.sequence_dataset import MultiSequenceDataset
from src.transforms import get_eval_transform
from src.temporal_model import TemporalTransformer
from src.models import FrameClassifier

CELEBDF_ROOT = {
    "celebdf": "/kaggle/input/datasets/prachitichitta5/deepfake-gen-prepared-frames/dataset_prepared/celebdf",
}
SEQUENCE_LENGTH = 8
BATCH_SIZE = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FRAME_CKPT = "/kaggle/working/checkpoints/frame_best.pth"
HYBRID_CKPT = "/kaggle/working/checkpoints/hybrid_best.pth"


def run_eval(model, loader, model_kind="hybrid"):
    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for seqs, labels, _names in loader:
            seqs = seqs.to(DEVICE)
            if model_kind == "hybrid":
                probs = torch.sigmoid(model(seqs))
            else:
                B, T, C, H, W = seqs.shape
                flat = seqs.view(B * T, C, H, W)
                frame_logits = model(flat).view(B, T)
                probs = torch.sigmoid(frame_logits).mean(dim=1)
            all_probs.extend(probs.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
    return np.array(all_labels), np.array(all_probs)


def print_report(name, labels, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    print(f"\n{'='*60}")
    print(f"CROSS-DATASET EVALUATION -- {name}")
    print(f"{'='*60}")
    print(f"Video-level Accuracy:          {accuracy_score(labels, preds):.4f}")
    print(f"Video-level Balanced Accuracy: {balanced_accuracy_score(labels, preds):.4f}")
    print(f"Video-level ROC-AUC:           {roc_auc_score(labels, probs):.4f}")
    print("\nConfusion matrix ([[TN, FP], [FN, TP]]):")
    print(confusion_matrix(labels, preds))
    print("\nClassification report:")
    print(classification_report(labels, preds, target_names=["real", "fake"], digits=4))


def main():
    print(f"Using device: {DEVICE}")
    test_base = MultiSequenceDataset(CELEBDF_ROOT, split="test", sequence_length=SEQUENCE_LENGTH,
                                      transform=get_eval_transform(), deterministic=True)
    test_loader = DataLoader(test_base, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"Celeb-DF test videos: {len(test_base)}")

    if os.path.exists(HYBRID_CKPT):
        model = TemporalTransformer(frame_classifier_ckpt=FRAME_CKPT, freeze_backbone=True).to(DEVICE)
        model.load_state_dict(torch.load(HYBRID_CKPT, map_location=DEVICE))
        labels, probs = run_eval(model, test_loader, model_kind="hybrid")
        print_report("HYBRID CNN+TRANSFORMER (video-level)", labels, probs)
    else:
        print(f"No hybrid checkpoint yet at {HYBRID_CKPT} -- skipping.")

    if os.path.exists(FRAME_CKPT):
        frame_model = FrameClassifier(pretrained=False).to(DEVICE)
        frame_model.load_state_dict(torch.load(FRAME_CKPT, map_location=DEVICE))
        labels, probs = run_eval(frame_model, test_loader, model_kind="frame")
        print_report("FRAME-ONLY CNN BASELINE (avg over sequence)", labels, probs)
    else:
        print(f"No frame checkpoint yet at {FRAME_CKPT} -- skipping.")


if __name__ == "__main__":
    main()