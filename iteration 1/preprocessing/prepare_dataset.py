from pathlib import Path
import shutil
import random
from tqdm import tqdm

REAL_DIR = Path("datasets/Celeb-DF/faces/Celeb-real")
FAKE_DIR = Path("datasets/Celeb-DF/faces/Celeb-synthesis")
OUTPUT_DIR = Path("datasets/Celeb-DF/processed")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
random.seed(42)

def collect_images(root_dir):
    return list(root_dir.glob("*/*.jpg"))

def split_images(images):
    random.shuffle(images)
    train_end = int(len(images) * TRAIN_RATIO)
    val_end = train_end + int(len(images) * VAL_RATIO)

    return {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

def copy_images(images, split, label):
    out_dir = OUTPUT_DIR / split / label
    out_dir.mkdir(parents=True, exist_ok=True)

    for img in tqdm(images, desc=f"Copying {split}/{label}"):
        new_name = f"{img.parent.name}_{img.name}"
        shutil.copy(img, out_dir / new_name)

real_images = collect_images(REAL_DIR)
fake_images = collect_images(FAKE_DIR)

print(f"Real images found: {len(real_images)}")
print(f"Fake images found: {len(fake_images)}")

real_splits = split_images(real_images)
fake_splits = split_images(fake_images)

for split in ["train", "val", "test"]:
    copy_images(real_splits[split], split, "real")
    copy_images(fake_splits[split], split, "fake")

print("\nDataset preparation complete.")
for split in ["train", "val", "test"]:
    real_count = len(list((OUTPUT_DIR / split / "real").glob("*.jpg")))
    fake_count = len(list((OUTPUT_DIR / split / "fake").glob("*.jpg")))
    print(f"{split}: real={real_count}, fake={fake_count}")