import cv2
import os

PROTOTXT = "assets/deploy.prototxt"
MODEL = "assets/res10_300x300_ssd_iter_140000.caffemodel"
MARGIN = 0.4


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


def extract_faces_from_video(video_path, out_dir, net, frames_per_video=16, min_conf=0.5):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        print(f"  WARNING: couldn't read frame count for {video_path}")
        return 0

    # Evenly spaced frame indices across the whole video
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
            if conf > min_conf:
                crop = crop_with_margin(frame, box, frame_size)
                if crop.size > 0:
                    out_path = os.path.join(out_dir, f"frame_{saved:04d}.jpg")
                    cv2.imwrite(out_path, crop)
                    saved += 1
        idx += 1
    cap.release()
    return saved


if __name__ == "__main__":
    net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
    video_path = r"dataset\Celebdf\Celeb-real\id0_0000.mp4"
    out_dir = r"scratch\id0_0000"
    saved = extract_faces_from_video(video_path, out_dir, net, frames_per_video=16)
    print(f"Saved {saved} face crops to {out_dir}")