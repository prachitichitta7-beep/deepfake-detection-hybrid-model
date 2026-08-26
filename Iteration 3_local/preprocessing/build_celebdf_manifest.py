import pandas as pd
import os

LIST_PATH = r"dataset\Celebdf\List_of_testing_videos.txt"
OUTPUT_MANIFEST = r"preprocessing\celebdf_manifest.csv"

rows = []
with open(LIST_PATH) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        label_num, rel_path = line.split(" ", 1)
        label = "real" if label_num == "1" else "fake"
        # rel_path like "YouTube-real/00170.mp4" or "Celeb-synthesis/id0_id1_0003.mp4"
        stem = os.path.splitext(os.path.basename(rel_path))[0]
        category = rel_path.split("/")[0]  # YouTube-real, Celeb-real, or Celeb-synthesis
        video_id = f"{category}_{stem}"
        rows.append({"file_path": rel_path.replace("/", "\\"), "label": label,
                     "split": "test", "video_id": video_id})

manifest = pd.DataFrame(rows)
os.makedirs("preprocessing", exist_ok=True)
manifest.to_csv(OUTPUT_MANIFEST, index=False)

print(f"Wrote {len(manifest)} rows to {OUTPUT_MANIFEST}")
print(manifest.groupby("label").size())