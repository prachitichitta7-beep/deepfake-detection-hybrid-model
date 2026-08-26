import os
import time

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from src.sequence_dataset import MultiSequenceDataset
from src.transforms import get_train_transform, get_eval_transform
from src.temporal_model import TemporalTransformer

import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DATASET_ROOTS = {
    "ffpp": "/kaggle/input/datasets/prachitichitta5/deepfake-gen-prepared-frames/dataset_prepared/ffpp",
    "dfdc": "/kaggle/input/datasets/prachitichitta5/deepfake-gen-prepared-frames/dataset_prepared/dfdc",
}
SEQUENCE_LENGTH = 8
BATCH_SIZE = 8
NUM_WORKERS = 2
LR = 1e-4
WEIGHT_DECAY = 1e-5
EPOCHS = 15
PATIENCE = 3
FREEZE_BACKBONE = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FRAME_CKPT = "/kaggle/working/checkpoints/frame_best.pth"
CHECKPOINT_DIR = "/kaggle/working/checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "hybrid_best.pth")
DEBUG_MAX_BATCHES = None


def build_dataloaders():
    train_base = MultiSequenceDataset(DATASET_ROOTS, split="train", sequence_length=SEQUENCE_LENGTH,
                                       transform=get_train_transform())
    train_sampler = train_base.make_balanced_sampler()
    train_loader = DataLoader(train_base, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=NUM_WORKERS)

    val_base = MultiSequenceDataset(DATASET_ROOTS, split="val", sequence_length=SEQUENCE_LENGTH,
                                     transform=get_eval_transform(), deterministic=True)
    val_loader = DataLoader(val_base, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    return train_loader, val_loader


def build_model_and_optimizer():
    if not os.path.exists(FRAME_CKPT):
        raise FileNotFoundError(f"{FRAME_CKPT} not found -- Stage 1 must finish first.")
    model = TemporalTransformer(frame_classifier_ckpt=FRAME_CKPT, freeze_backbone=FREEZE_BACKBONE).to(DEVICE)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    return model, optimizer, criterion


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, n_seen = 0.0, 0
    for batch_idx, (seqs, labels, _names) in enumerate(tqdm(loader, desc="train", leave=False)):
        if DEBUG_MAX_BATCHES is not None and batch_idx >= DEBUG_MAX_BATCHES:
            break
        seqs, labels = seqs.to(DEVICE), labels.float().to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(seqs), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * seqs.size(0)
        n_seen += seqs.size(0)
    return total_loss / max(n_seen, 1)


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, n_seen = 0.0, 0
    all_labels, all_probs = [], []
    for batch_idx, (seqs, labels, _names) in enumerate(tqdm(loader, desc="val", leave=False)):
        if DEBUG_MAX_BATCHES is not None and batch_idx >= DEBUG_MAX_BATCHES:
            break
        seqs = seqs.to(DEVICE)
        labels_f = labels.float().to(DEVICE)
        logits = model(seqs)
        total_loss += criterion(logits, labels_f).item() * seqs.size(0)
        n_seen += seqs.size(0)
        all_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
    avg_loss = total_loss / max(n_seen, 1)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) >= 2 else float("nan")
    return avg_loss, auc


def main():
    print(f"Using device: {DEVICE}")
    train_loader, val_loader = build_dataloaders()
    model, optimizer, criterion = build_model_and_optimizer()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    best_auc, epochs_without_improvement = 0.0, 0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_auc = evaluate(model, val_loader, criterion)
        print(f"Epoch {epoch}/{EPOCHS} - train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}  val_auc: {val_auc:.4f}  ({time.time()-start:.1f}s)")
        if val_auc > best_auc:
            best_auc, epochs_without_improvement = val_auc, 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"  New best val_auc: {best_auc:.4f} -- saved")
        else:
            epochs_without_improvement += 1
            print(f"  No improvement ({epochs_without_improvement}/{PATIENCE})")
            if epochs_without_improvement >= PATIENCE:
                print("Early stopping.")
                break
    print(f"Training finished. Best val_auc: {best_auc:.4f}")


if __name__ == "__main__":
    main()
