import random
import cv2
import numpy as np


def build_mask(h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2 + random.randint(-10, 10), h // 2 + random.randint(-10, 10))
    axes = (int(w * random.uniform(0.30, 0.42)), int(h * random.uniform(0.38, 0.48)))
    angle = random.uniform(-10, 10)
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
    sigma = random.choice([5, 9, 13, 17])
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)
    return (mask.astype(np.float32) / 255.0)[..., None]


def color_jitter(img_bgr):
    out = img_bgr.astype(np.float32)
    gamma = random.uniform(0.8, 1.2)
    out = 255.0 * ((out / 255.0) ** gamma)
    contrast = random.uniform(0.85, 1.15)
    mean = out.mean()
    out = (out - mean) * contrast + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def resolution_mismatch(img_bgr):
    if random.random() < 0.5:
        return img_bgr
    h, w = img_bgr.shape[:2]
    scale = random.uniform(0.5, 0.9)
    small = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
    return cv2.resize(small, (w, h))


def generate_sbi(img_rgb):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    mask = build_mask(h, w)
    source = color_jitter(img_bgr.copy())
    source = resolution_mismatch(source)
    target = color_jitter(img_bgr.copy())
    blended = mask * source.astype(np.float32) + (1 - mask) * target.astype(np.float32)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)