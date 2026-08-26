import os
import sys
import traceback
import cv2
import pandas as pd
from tqdm import tqdm

PROTOTXT = "assets/deploy.prototxt"
MODEL = "assets/res10_300x300_ssd_iter_140000.caffemodel"
MARGIN = 0.4
FRAMES_PER_VIDEO = 16
MIN_CONF = 0.5

VIDEO_ROOT = r"dataset\Celebdf"
MANIFEST_PATH = r"preprocessing\celebdf_manifest.csv"
OUTPUT_ROOT = r"dataset_prepared\celebdf"

LIMIT = None


def detect_face_box(net, frame):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()
    best_conf, best_box = 0, None
    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf > best_conf:
            best_conf = conf
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            best_box = box.astype(int)
    return best_conf, best_box, (w, h)


def crop_with_margin(frame, box, frame_size, margin=MARGIN):
    x1, y1, x2, y2 = box
    w, h = frame_size
    box_w, box_h = x2 - x1, y2 - y1
    mx, my = int(box_w * margin), int(box_h * margin)
    cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
    cx2, cy2 = min(w, x2 + mx), min(h, y2 + my)
    return frame[cy1:cy2, cx1:cx2].copy()


def extract_faces_from_video(video_path, out_dir, net, frames_per_video=FRAMES_PER_VIDEO):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0
    step = max(1, total // frames_per_video)
    targets = set(range(0, total, step))
    os.makedirs(out_dir, exist_ok=True)
    saved, idx = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in targets:
            conf, box, frame_size = detect_face_box(net, frame)
            if conf > MIN_CONF:
                crop = crop_with_margin(frame, box, frame_size)
                if crop.size > 0:
                    cv2.imwrite(os.path.join(out_dir, f"frame_{saved:04d}.jpg"), crop)
                    saved += 1
        idx += 1
    cap.release()
    return saved


print("Script starting...", flush=True)

try:
    print("Loading face detector model...", flush=True)
    net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
    print("Model loaded.", flush=True)

    print(f"Reading manifest: {MANIFEST_PATH}", flush=True)
    manifest = pd.read_csv(MANIFEST_PATH)
    print(f"Manifest has {len(manifest)} rows.", flush=True)

    if LIMIT:
        manifest = manifest.head(LIMIT)
        print(f"Limiting to first {LIMIT} rows.", flush=True)

    total_saved, failures = 0, []
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), file=sys.stdout):
        video_path = os.path.join(VIDEO_ROOT, row["file_path"])
        out_dir = os.path.join(OUTPUT_ROOT, row["split"], row["label"], row["video_id"])
        if not os.path.exists(video_path):
            failures.append(row["file_path"])
            continue
        saved = extract_faces_from_video(video_path, out_dir, net)
        total_saved += saved
        if saved == 0:
            failures.append(row["file_path"])

    print(f"\nDone. Saved crops for {len(manifest) - len(failures)}/{len(manifest)} videos, {total_saved} total frames.", flush=True)
    if failures:
        print(f"{len(failures)} videos produced zero crops:", flush=True)
        for f in failures[:10]:
            print(f"  {f}", flush=True)

except Exception:
    print("SCRIPT CRASHED WITH AN ERROR:", flush=True)
    traceback.print_exc()