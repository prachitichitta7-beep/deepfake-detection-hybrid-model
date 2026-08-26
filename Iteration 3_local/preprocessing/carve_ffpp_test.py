import os
import random
import shutil

FFPP_ROOT = r"dataset_prepared\ffpp"
SEED = 42
TEST_FRACTION_OF_VAL = 0.5  # half of current val becomes a true held-out test set

random.seed(SEED)

for label in ("real", "fake"):
    val_dir = os.path.join(FFPP_ROOT, "val", label)
    test_dir = os.path.join(FFPP_ROOT, "test", label)
    os.makedirs(test_dir, exist_ok=True)

    video_ids = os.listdir(val_dir)
    random.shuffle(video_ids)
    n_test = int(len(video_ids) * TEST_FRACTION_OF_VAL)
    test_ids = video_ids[:n_test]

    for vid in test_ids:
        shutil.move(os.path.join(val_dir, vid), os.path.join(test_dir, vid))

    print(f"{label}: moved {len(test_ids)} folders to test/, {len(video_ids) - len(test_ids)} remain in val/")