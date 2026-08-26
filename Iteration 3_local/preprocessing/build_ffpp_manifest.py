import pandas as pd
import random
import os

CSV_DIR = r"dataset\FaceForensics++_C23\csv"
FAKE_METHODS = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]
N_REAL = 1000
N_PER_FAKE_METHOD = 200      # 200 x 5 methods = 1000 fake, matching N_REAL
VAL_FRAC, TEST_FRAC = 0.15, 0.15
SEED = 42
OUTPUT_MANIFEST = r"preprocessing\ffpp_manifest.csv"


def video_id_from_path(file_path):
    # "original/000.mp4" -> "000"   |   "Deepfakes/000_003.mp4" -> "000" (target identity)
    stem = os.path.splitext(os.path.basename(file_path))[0]
    return stem.split("_")[0]


random.seed(SEED)

original_df = pd.read_csv(os.path.join(CSV_DIR, "original.csv"))
all_identities = sorted({video_id_from_path(p) for p in original_df["File Path"]})
print(f"Found {len(all_identities)} total identities")

# ONE canonical identity -> split decision, made once, reused for every category below
shuffled = all_identities[:]
random.shuffle(shuffled)
n = len(shuffled)
n_val = int(n * VAL_FRAC)
n_test = int(n * TEST_FRAC)
val_ids = set(shuffled[:n_val])
test_ids = set(shuffled[n_val:n_val + n_test])


def split_for(identity):
    if identity in val_ids:
        return "val"
    if identity in test_ids:
        return "test"
    return "train"


rows = []

real_paths = original_df["File Path"].tolist()
random.shuffle(real_paths)
for p in real_paths[:N_REAL]:
    identity = video_id_from_path(p)
    rows.append({"file_path": p, "label": "real", "split": split_for(identity), "method": "original"})

for method in FAKE_METHODS:
    df = pd.read_csv(os.path.join(CSV_DIR, f"{method}.csv"))
    paths = df["File Path"].tolist()
    random.shuffle(paths)
    for p in paths[:N_PER_FAKE_METHOD]:
        identity = video_id_from_path(p)
        rows.append({"file_path": p, "label": "fake", "split": split_for(identity), "method": method})

os.makedirs("preprocessing", exist_ok=True)
manifest = pd.DataFrame(rows)
manifest.to_csv(OUTPUT_MANIFEST, index=False)

print(f"\nWrote {len(manifest)} rows to {OUTPUT_MANIFEST}")
print(manifest.groupby(["split", "label"]).size())
print(manifest.groupby(["method"]).size())
print(f"\nIdentity counts -> train: {n - n_val - n_test}, val: {n_val}, test: {n_test}")