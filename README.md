# deepfake-detection-hybrid-model

# Deepfake Detection — Hybrid CNN + Transformer Model

Project: a hybrid CNN + Transformer approach to deepfake image/video detection,
developed and evaluated across three iterations, trained and evaluated on FaceForensics++,
DFDC, and Celeb-DF.

## Repository structure

- `iteration 1/` — Iteration 1: baseline CNN approach (Xception)
- `Iteration 2/` — Iteration 2: refined training pipeline (EfficientNet-B0 CNN)
- `Iteration 3_local/` — Iteration 3: code developed and run locally (CPU)
- `iteration_3_kaggle/` — Iteration 3: notebook and code run on Kaggle (GPU training)

Iteration 3 combines a frame-level CNN with a temporal Transformer, trained on FaceForensics++
and DFDC, and cross-dataset tested on Celeb-DF.

## Results summary (Hybrid model)

| Iteration | Accuracy | Balanced Accuracy | AUC |
|---|---|---|---|
| 1 | 61.00% | 61.00% | 79.47% |
| 2 | 61.80% | 61.80% | 66.60% |
| 3 | 74.52% | 73.76% | 82.03% |

Full methodology, ablations, and discussion are in the accompanying dissertation.

## Note on excluded files

Raw datasets (FaceForensics++, DFDC, Celeb-DF) and trained model checkpoint files are not
included in this repository due to GitHub's file size limits and dataset licensing/redistribution
terms. Datasets are publicly available from their official sources. Trained weights are available
on request.

## Setup

Each iteration folder includes its own `requirements.txt` (where present) for recreating the
Python environment used.
