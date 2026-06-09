"""
Stage 1: Extract MediaPipe hand landmark features from LeapGestRecog dataset.
Saves to gesture_training_data.npz
"""
import os, sys, glob, time, random, warnings
import cv2
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, RunningMode,
)
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "leapGestRecog")
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
OUTPUT_PATH = os.path.join(BASE_DIR, "gesture_training_data.npz")

SAMPLES_PER_CLASS = 800

GESTURE_LABELS = {
    "01_palm": "open_palm",
    "02_l": "l_shape",
    "03_fist": "fist",
    "04_fist_moved": "fist",
    "05_thumb": "thumbs_up",
    "06_index": "pointing",
    "07_ok": "ok",
    "08_palm_moved": "open_palm",
    "09_c": "cup",
    "10_down": "pointing",
}


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def extract_features(lm, h, w):
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    wrist = pts[0]
    hand_sz = _dist(pts[0], pts[9])
    if hand_sz < 1:
        hand_sz = 1
    feat = []
    for p in pts:
        feat.append((p[0] - wrist[0]) / hand_sz)
        feat.append((p[1] - wrist[1]) / hand_sz)
    for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
        d_tip = _dist(pts[tip], pts[mcp])
        d_pip = _dist(pts[pip], pts[mcp])
        feat.append(d_tip / (d_pip + 1e-6))
    for tip in [4, 8, 12, 16, 20]:
        feat.append(_dist(pts[tip], wrist) / hand_sz)
    return np.array(feat, dtype=np.float32)


def main():
    print("=" * 50)
    print("Stage 1: Feature Extraction")
    print("=" * 50)

    train_dir = os.path.join(DATASET_DIR, "leapGestRecog")
    if not os.path.isdir(train_dir):
        train_dir = DATASET_DIR

    all_images = []
    for root, dirs, files in os.walk(train_dir):
        for f in files:
            if f.endswith(".png"):
                all_images.append(os.path.join(root, f))

    images_by_label = {}
    for p in all_images:
        parts = p.replace("\\", "/").split("/")
        for g_folder, g_name in GESTURE_LABELS.items():
            if g_folder in parts:
                images_by_label.setdefault(g_name, []).append(p)
                break

    samples, labels = [], []
    for label in sorted(images_by_label):
        imgs = images_by_label[label]
        random.shuffle(imgs)
        selected = imgs[:SAMPLES_PER_CLASS]
        samples.extend(selected)
        labels.extend([label] * len(selected))
        print(f"  {label}: {len(selected)}")

    unique = sorted(set(labels))
    label_to_id = {l: i for i, l in enumerate(unique)}
    id_to_label = {i: l for l, i in label_to_id.items()}
    print(f"\nTotal: {len(samples)} images, {len(unique)} classes: {unique}")

    print("\nInitializing MediaPipe...")
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
    )
    landmarker = HandLandmarker.create_from_options(options)

    X_list, y_list = [], []
    start = time.time()
    saved_checkpoint = 0

    for i, (p, lbl) in enumerate(zip(samples, labels)):
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        if result.hand_landmarks:
            for hand_lm in result.hand_landmarks:
                X_list.append(extract_features(hand_lm, h, w))
                y_list.append(label_to_id[lbl])

        if (i + 1) % 500 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            print(f"  [{i+1}/{len(samples)}] detected={len(X_list)} "
                  f"({rate:.1f} img/s, {100*(i+1)//len(samples)}%)")

    landmarker.close()

    X = np.array(X_list)
    y = np.array(y_list)

    np.savez(OUTPUT_PATH, X=X, y=y,
             label_to_id=str(label_to_id),
             id_to_label=str(id_to_label),
             classes=unique)
    print(f"\nSaved {len(X)} samples to {OUTPUT_PATH}")
    print(f"Feature dim: {X.shape[1]}")
    for cls in unique:
        count = sum(1 for yy in y if yy == label_to_id[cls])
        print(f"  {cls}: {count}")


if __name__ == "__main__":
    main()
