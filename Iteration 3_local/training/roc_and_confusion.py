import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_curve, auc, roc_auc_score,
    confusion_matrix, balanced_accuracy_score, accuracy_score,
    classification_report,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.sequence_dataset import MultiSequenceDataset
from src.temporal_model import TemporalTransformer
from src.models import FrameClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CELEBDF_ROOT = "/kaggle/input/datasets/prachitichitta5/deepfake-gen-prepared-frames/dataset_prepared/celebdf"
FRAME_CKPT = "/kaggle/working/checkpoints/frame_best.pth"
HYBRID_CKPT = "/kaggle/working/checkpoints/hybrid_best.pth"
SEQUENCE_LENGTH = 8
BATCH_SIZE = 8
RESULTS_ROOT = "/kaggle/working/results"


def save_model_report(name, y_true, y_score, threshold=0.5):
    out_dir = os.path.join(RESULTS_ROOT, f"cross_dataset_celebdf_{name}")
    os.makedirs(out_dir, exist_ok=True)

    y_pred = (y_score >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    roc_auc_val = roc_auc_score(y_true, y_score)
    cm = confusion_matrix(y_true, y_pred)
    report_str = classification_report(y_true, y_pred, target_names=["real", "fake"], digits=4)

    # ---- predictions.csv ----
    np.savetxt(
        os.path.join(out_dir, "video_predictions.csv"),
        np.column_stack([np.arange(len(y_true)), y_true, y_score, y_pred]),
        delimiter=",", header="video_idx,y_true,y_score,y_pred", comments="",
    )

    # ---- confusion_matrix.csv ----
    np.savetxt(os.path.join(out_dir, "video_confusion_matrix.csv"), cm, delimiter=",", fmt="%d")

    # ---- level_metrics.csv ----
    with open(os.path.join(out_dir, "video_level_metrics.csv"), "w") as f:
        f.write("metric,value\n")
        f.write(f"accuracy,{acc:.4f}\n")
        f.write(f"balanced_accuracy,{bal_acc:.4f}\n")
        f.write(f"roc_auc,{roc_auc_val:.4f}\n")

    # ---- text report ----
    report_path = os.path.join(out_dir, f"cross_dataset_{name}_report.txt")
    with open(report_path, "w") as f:
        f.write(f"CROSS-DATASET EVALUATION -- {name.upper()} (video-level)\n")
        f.write("=" * 60 + "\n")
        f.write(f"Video-level Accuracy:          {acc:.4f}\n")
        f.write(f"Video-level Balanced Accuracy: {bal_acc:.4f}\n")
        f.write(f"Video-level ROC-AUC:           {roc_auc_val:.4f}\n\n")
        f.write("Confusion matrix ([[TN, FP], [FN, TP]]):\n")
        f.write(str(cm) + "\n\n")
        f.write("Classification report:\n")
        f.write(report_str + "\n")
    print(f"[{name}] wrote {report_path}")

    # ---- confusion matrix PNG ----
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["real", "fake"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["real", "fake"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{name} — Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "video_confusion_matrix.png"), dpi=200)
    plt.close(fig)

    # ---- ROC curve PNG ----
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc_curve = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_curve:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{name} — ROC Curve (Celeb-DF cross-dataset)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "video_roc_curve.png"), dpi=200)
    plt.close(fig)

    return {"accuracy": acc, "balanced_accuracy": bal_acc, "roc_auc": roc_auc_val}


def main():
    test_ds = MultiSequenceDataset(
        {"celebdf": CELEBDF_ROOT},
        split="test",
        sequence_length=SEQUENCE_LENGTH,
        deterministic=True,
    )
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    hybrid = TemporalTransformer(frame_ckpt_path=FRAME_CKPT, freeze_backbone=True).to(DEVICE)
    hybrid.load_state_dict(torch.load(HYBRID_CKPT, map_location=DEVICE))
    hybrid.eval()

    cnn = FrameClassifier().to(DEVICE)
    cnn.load_state_dict(torch.load(FRAME_CKPT, map_location=DEVICE))
    cnn.eval()

    y_true_all, hybrid_scores, cnn_scores = [], [], []

    with torch.no_grad():
        for seq, label, _ in test_loader:
            seq = seq.to(DEVICE)
            label = label.to(DEVICE)

            hybrid_probs = torch.sigmoid(hybrid(seq)).squeeze(-1)

            B, T, C, H, W = seq.shape
            cnn_logits = cnn(seq.view(B * T, C, H, W))
            cnn_probs = torch.sigmoid(cnn_logits).squeeze(-1).view(B, T).mean(dim=1)

            y_true_all.extend(label.cpu().numpy().tolist())
            hybrid_scores.extend(hybrid_probs.cpu().numpy().tolist())
            cnn_scores.extend(cnn_probs.cpu().numpy().tolist())

    y_true_all = np.array(y_true_all)
    hybrid_scores = np.array(hybrid_scores)
    cnn_scores = np.array(cnn_scores)

    hybrid_metrics = save_model_report("hybrid", y_true_all, hybrid_scores)
    cnn_metrics = save_model_report("cnn", y_true_all, cnn_scores)

    with open(os.path.join(RESULTS_ROOT, "evaluation_summary.csv"), "w") as f:
        f.write("model,accuracy,balanced_accuracy,roc_auc\n")
        f.write(f"cnn,{cnn_metrics['accuracy']:.4f},{cnn_metrics['balanced_accuracy']:.4f},{cnn_metrics['roc_auc']:.4f}\n")
        f.write(f"hybrid,{hybrid_metrics['accuracy']:.4f},{hybrid_metrics['balanced_accuracy']:.4f},{hybrid_metrics['roc_auc']:.4f}\n")

    print("Done. Sanity check against previously reported numbers:")
    print("  hybrid:", hybrid_metrics)
    print("  cnn:", cnn_metrics)


if __name__ == "__main__":
    main()