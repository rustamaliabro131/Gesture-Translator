"""
Process LeapGestRecog dataset: extract MediaPipe hand landmarks and train an ML model.
"""
import os, sys, glob, json, time, random, warnings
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
OUTPUT_PATH = os.path.join(BASE_DIR, "gesture_model")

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

SAMPLES_PER_CLASS = 500  # 500 x 7 unique gesture classes = 3,500 samples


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


def collect_samples():
    """Collect up to SAMPLES_PER_CLASS images per unique gesture label."""
    train_dir = os.path.join(DATASET_DIR, "leapGestRecog")
    if not os.path.isdir(train_dir):
        train_dir = DATASET_DIR

    all_images = []
    for root, dirs, files in os.walk(train_dir):
        for f in files:
            if f.endswith(".png"):
                all_images.append(os.path.join(root, f))

    # Map images to their gesture label
    images_by_label = {}
    for p in all_images:
        parts = p.replace("\\", "/").split("/")
        matched = None
        for g_folder, g_name in GESTURE_LABELS.items():
            if g_folder in parts:
                matched = g_name
                break
        if matched:
            images_by_label.setdefault(matched, []).append(p)

    # Balance: take up to SAMPLES_PER_CLASS per label
    samples = []
    labels = []
    for label, imgs in sorted(images_by_label.items()):
        random.shuffle(imgs)
        selected = imgs[:SAMPLES_PER_CLASS]
        samples.extend(selected)
        labels.extend([label] * len(selected))
        print(f"  {label}: {len(selected)} images")

    unique_labels = sorted(set(labels))
    print(f"\nTotal: {len(samples)} images across {len(unique_labels)} classes")
    return samples, labels, unique_labels


def extract_and_train():
    print("=" * 50)
    print("Hand Gesture ML Pipeline")
    print("=" * 50)

    samples, labels, unique_labels = collect_samples()

    label_to_id = {l: i for i, l in enumerate(unique_labels)}
    id_to_label = {i: l for l, i in label_to_id.items()}

    print("\nLoading MediaPipe hand landmarker...")
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.3,
    )
    landmarker = HandLandmarker.create_from_options(options)

    X_list, y_list = [], []
    start = time.time()

    for i, (img_path, lbl) in enumerate(zip(samples, labels)):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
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

        if (i + 1) % 200 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            print(f"  [{i+1}/{len(samples)}] detected={len(X_list)} "
                  f"({rate:.1f} img/s, {100*(i+1)//len(samples)}%)")

    landmarker.close()

    X = np.array(X_list)
    y = np.array(y_list)
    print(f"\nExtracted {len(X)} samples from {len(samples)} images.")

    if len(X) < 100:
        print("Not enough samples. Exiting.")
        return

    # Train Random Forest
    print("\nTraining Random Forest classifier...")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score

    model = RandomForestClassifier(n_estimators=200, max_depth=20,
                                   random_state=42, n_jobs=-1)
    model.fit(X, y)

    scores = cross_val_score(model, X, y, cv=5)
    print(f"Cross-validation accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")

    # Save model and metadata
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    from joblib import dump
    dump(model, os.path.join(OUTPUT_PATH, "model.joblib"))

    meta = {
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "feature_dim": X.shape[1],
        "samples": len(X),
        "accuracy": float(scores.mean()),
    }
    with open(os.path.join(OUTPUT_PATH, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nModel saved to {OUTPUT_PATH}/")
    print(f"Features: {X.shape[1]} dims, {len(unique_labels)} classes")
    print(f"Classes: {unique_labels}")


if __name__ == "__main__":
    extract_and_train()
