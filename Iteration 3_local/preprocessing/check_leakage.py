import os
import re

FFPP_ROOT = r"dataset_prepared\ffpp"


def list_video_ids(split):
    ids = set()
    for label in ("real", "fake"):
        d = os.path.join(FFPP_ROOT, split, label)
        if os.path.isdir(d):
            ids.update(os.listdir(d))
    return ids


def extract_identity(video_id):
    parts = video_id.split("_")
    nums = [p for p in parts if re.fullmatch(r"\d+", p)]
    return nums[0] if nums else None


def report(name_a, ids_a, name_b, ids_b):
    overlap = ids_a & ids_b
    print(f"\nStructural leakage ({name_a} vs {name_b}, same video in both): {len(overlap)}")

    identities_a = {extract_identity(v) for v in ids_a} - {None}
    identities_b = {extract_identity(v) for v in ids_b} - {None}
    identity_overlap = identities_a & identities_b
    print(f"Identities in {name_a}: {len(identities_a)}, in {name_b}: {len(identities_b)}")
    print(f"Identities in BOTH (soft leakage): {len(identity_overlap)} "
          f"({100*len(identity_overlap)/max(len(identities_b),1):.1f}% of {name_b} identities)")


train_ids = list_video_ids("train")
val_ids = list_video_ids("val")
test_ids = list_video_ids("test")

report("train", train_ids, "val", val_ids)
report("train", train_ids, "test", test_ids)