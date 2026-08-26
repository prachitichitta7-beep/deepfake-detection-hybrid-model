import json
import os
import random
import pandas as pd

DFDC_ROOT = r"dataset\DFDC"
N_PARTS = 5
VAL_FRAC, TEST_FRAC = 0.15, 0.15
SEED = 42
OUTPUT_MANIFEST = r"preprocessing\dfdc_manifest.csv"

random.seed(SEED)

all_meta = {}
for i in range(N_PARTS):
    part_name = f"dfdc_train_part_{i}"
    path = os.path.join(DFDC_ROOT, part_name, "metadata.json")
    with open(path) as f:
        data = json.load(f)
    for fname, info in data.items():
        all_meta[fname] = {**info, "part": part_name}

fakes_by_original = {}
for fname, info in all_meta.items():
    if info["label"] == "FAKE":
        fakes_by_original.setdefault(info["original"], []).append(fname)

real_files = [f for f, info in all_meta.items() if info["label"] == "REAL"]
print(f"Total real: {len(real_files)}")

random.shuffle(real_files)
n = len(real_files)
n_val = int(n * VAL_FRAC)
n_test = int(n * TEST_FRAC)
val_reals = set(real_files[:n_val])
test_reals = set(real_files[n_val:n_val + n_test])
print(f"Real split -> train: {n - n_val - n_test}, val: {n_val}, test: {n_test}")


def split_for(real_fname):
    if real_fname in val_reals:
        return "val"
    if real_fname in test_reals:
        return "test"
    return "train"


rows = []
skipped_no_fake = 0
for real_fname in real_files:
    split = split_for(real_fname)
    part = all_meta[real_fname]["part"]
    stem = os.path.splitext(real_fname)[0]
    rows.append({"file_path": f"{part}\\{real_fname}", "label": "real", "split": split,
                 "video_id": f"real_{stem}"})

    candidates = fakes_by_original.get(real_fname, [])
    if not candidates:
        skipped_no_fake += 1
        continue
    chosen_fake = random.choice(candidates)
    fpart = all_meta[chosen_fake]["part"]
    fstem = os.path.splitext(chosen_fake)[0]
    rows.append({"file_path": f"{fpart}\\{chosen_fake}", "label": "fake", "split": split,
                 "video_id": f"fake_{fstem}"})

manifest = pd.DataFrame(rows)
os.makedirs("preprocessing", exist_ok=True)
manifest.to_csv(OUTPUT_MANIFEST, index=False)

print(f"\n{skipped_no_fake} real videos had no associated fake, skipped for the fake side.")
print(f"Wrote {len(manifest)} rows to {OUTPUT_MANIFEST}")
print(manifest.groupby(["split", "label"]).size())