"""
Webcam-based gesture data recorder + ML trainer.
Records MediaPipe hand landmarks as you perform gestures,
then trains a Random Forest classifier for real-time recognition.

Usage:
  py -3.12 train_webcam.py

Follow the prompts to record gestures, then the model is saved automatically.
"""
import os, sys, json, time, warnings
import cv2
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

from hand_tracker import HandTracker
from gesture_classifier import get_ternary_state, get_finger_state, _dist

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "gesture_model")

# Gestures to record — initialized from LeapGestRecog classes
DEFAULT_GESTURES = [
    "open_palm",
    "fist",
    "l_shape",
    "thumbs_up",
    "pointing",
    "ok",
    "cup",
]

GESTURE_ALIASES = {
    "palm": "open_palm",
    "hello": "open_palm",
    "hand": "open_palm",
    "stop": "fist",
    "l": "l_shape",
    "thumb": "thumbs_up",
    "up": "thumbs_up",
    "like": "thumbs_up",
    "index": "pointing",
    "point": "pointing",
    "one": "pointing",
    "c": "cup",
    "call": "cup",
}


def extract_features_from_lm(pts):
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


def record_gesture(tracker, gesture_name, samples_needed=100):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam")
        return []

    recorded = []
    print(f"\n  Show '{gesture_name}' gesture to the camera.")
    print("  Press SPACE to start recording, ESC to skip.")
    print(f"  Will collect {samples_needed} samples.")

    collecting = False
    collected = 0

    while collected < samples_needed:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        frame = tracker.find_hands(frame)
        hands = tracker.get_landmarks(frame)

        if collecting:
            if hands:
                feat = extract_features_from_lm(hands[0][0])
                recorded.append(feat)
                collected += 1

            status = f"Recording: {collected}/{samples_needed}"
            color = (0, 255, 0)
        else:
            status = "Press SPACE to start recording"
            color = (0, 200, 255)

        cv2.putText(frame, f"Gesture: {gesture_name}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, status, (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        cv2.putText(frame, "SPACE=toggle  ESC=skip  Q=quit all",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.imshow("Record Gesture", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:
            collecting = not collecting
            if collecting:
                print(f"    Recording started...")
            else:
                print(f"    Paused ({collected} captured)")
        elif key == 27:
            break
        elif key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return None

    cap.release()
    cv2.destroyAllWindows()
    print(f"    Done! Captured {len(recorded)} samples.")
    return recorded


def main():
    print("=" * 50)
    print("  Gesture Model Trainer")
    print("=" * 50)
    print("  Record each gesture by showing it to the webcam.")
    print("  A Random Forest model will be trained from your recordings.")
    print("=" * 50)

    gestures = []
    print("\nAvailable gestures:")
    for i, g in enumerate(DEFAULT_GESTURES):
        print(f"  {i+1}. {g}")
    print("  Or type a custom gesture name.")

    tracker = HandTracker(max_hands=1)

    all_data = {}
    for g in DEFAULT_GESTURES:
        print(f"\n{'='*40}")
        samples = record_gesture(tracker, g, samples_needed=80)
        if samples is None:
            print("\nTraining cancelled.")
            tracker.release()
            return
        if len(samples) >= 10:
            all_data[g] = np.array(samples)
        else:
            print(f"  Skipping '{g}' — too few samples.")

    tracker.release()

    if len(all_data) < 2:
        print("Need at least 2 gestures with data.")
        return

    print(f"\n{'='*50}")
    print("  Training classifier...")
    print(f"  Gestures: {list(all_data.keys())}")

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    from joblib import dump

    X_list, y_list = [], []
    label_to_id = {}
    for i, (name, data) in enumerate(sorted(all_data.items())):
        label_to_id[name] = i
        X_list.append(data)
        y_list.append(np.full(len(data), i))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, max_depth=15,
                                   random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print(f"\n  Test accuracy: {acc:.3f} ({acc*100:.1f}%)")

    id_to_label = {i: l for l, i in label_to_id.items()}
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred,
                                target_names=[id_to_label[i] for i in range(len(label_to_id))],
                                zero_division=0))

    os.makedirs(MODEL_DIR, exist_ok=True)
    dump(model, os.path.join(MODEL_DIR, "model.joblib"))

    meta = {
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "feature_dim": X.shape[1],
        "samples": len(X),
        "accuracy": float(acc),
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Model saved to: {MODEL_DIR}/")
    print(f"  Features: {X.shape[1]} dims")
    print(f"  Training samples: {len(X)}")
    print(f"\n  Done! The model will be loaded automatically next time you run main.py")


if __name__ == "__main__":
    main()
