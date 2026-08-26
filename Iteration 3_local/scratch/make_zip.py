"""
Zips dataset_prepared/ with forward-slash path separators inside the
archive, since Windows' Compress-Archive uses backslashes which Kaggle's
(Linux-based) upload handler rejects as invalid filenames.
"""
import os
import zipfile

SRC_DIR = "dataset_prepared"
ZIP_PATH = "dataset_prepared.zip"

with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    file_count = 0
    for root, dirs, files in os.walk(SRC_DIR):
        for f in files:
            full_path = os.path.join(root, f)
            arcname = os.path.relpath(full_path, start=".").replace("\\", "/")
            zf.write(full_path, arcname)
            file_count += 1
            if file_count % 5000 == 0:
                print(f"Zipped {file_count} files so far...")

print(f"Done. Zipped {file_count} files into {ZIP_PATH}")