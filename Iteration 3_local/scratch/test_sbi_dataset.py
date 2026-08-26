"""
Quick throwaway test for SBIAppliedDataset -- confirms a real sample gets
swapped for its SBI-blended version roughly sbi_prob of the time, and saves
one swapped example so you can look at it.

Run from the project root (deepfake-gen):
    python -m scratch.test_sbi_dataset
"""
import os
import random

from src.datasets import MultiFrameDataset
from src.sbi_dataset import SBIAppliedDataset

random.seed(0)

dataset_roots = {
    "ffpp": r"dataset_prepared\ffpp",
    "dfdc": r"dataset_prepared\dfdc",
}

train_base = MultiFrameDataset(dataset_roots, split="train")

# transform=None on purpose here -- we want img back as a PIL Image so we
# can just call .save() on it, not a normalized tensor.
train_dataset = SBIAppliedDataset(train_base, transform=None, sbi_prob=0.5)

# find the index of one REAL sample in the base dataset to repeatedly test
real_idx = next(i for i, (_, label, _) in enumerate(train_base.samples) if label == 0)
print(f"Testing with real sample index {real_idx}")

os.makedirs("scratch", exist_ok=True)
real_count = 0
fake_count = 0
saved_example = False
N = 200

for _ in range(N):
    img, label, dataset_name = train_dataset[real_idx]
    if label == 1:
        fake_count += 1
        if not saved_example:
            img.save("scratch/sbi_dataset_example.png")
            saved_example = True
    else:
        real_count += 1

print(f"Out of {N} draws of the same real sample:")
print(f"  Stayed real:     {real_count}")
print(f"  Swapped to fake: {fake_count}  (expect roughly {int(N * 0.5)} with sbi_prob=0.5)")
print("Saved one swapped example to scratch/sbi_dataset_example.png")