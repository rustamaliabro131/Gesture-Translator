"""
ML-based gesture classifier using scikit-learn Random Forest.
Trained on MediaPipe hand landmark features.
Falls back gracefully if model isn't available.
"""
import os, json, warnings
import numpy as np

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "gesture_model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
META_PATH = os.path.join(MODEL_DIR, "metadata.json")


def _dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def extract_features_from_lm(pts):
    """Convert MediaPipe landmarks (list of (x,y,z) tuples) to feature vector."""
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


class MLClassifier:
    def __init__(self):
        self.model = None
        self.metadata = None
        self.label_to_id = {}
        self.id_to_label = {}
        self._load()

    def _load(self):
        if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
            return
        try:
            from joblib import load
            self.model = load(MODEL_PATH)
            with open(META_PATH) as f:
                self.metadata = json.load(f)
            self.label_to_id = self.metadata.get("label_to_id", {})
            self.id_to_label = {int(k): v for k, v in
                                self.metadata.get("id_to_label", {}).items()}
        except Exception as e:
            print(f"[ML] Failed to load model: {e}")
            self.model = None

    def is_available(self):
        return self.model is not None and len(self.id_to_label) > 0

    def predict(self, landmarks):
        """Predict gesture from MediaPipe landmarks. Returns (name, confidence) or (None, 0)."""
        if not self.is_available() or not landmarks:
            return None, 0.0
        try:
            feat = extract_features_from_lm(landmarks).reshape(1, -1)
            probs = self.model.predict_proba(feat)[0]
            best_idx = int(np.argmax(probs))
            confidence = float(probs[best_idx])
            if confidence < 0.4:
                return None, confidence
            return self.id_to_label.get(best_idx), confidence
        except Exception as e:
            print(f"[ML] Predict error: {e}")
            return None, 0.0

    def get_gesture_text(self, gesture_name):
        """Return display text for a recognized gesture."""
        QUICK_ML_TEXT = {
            "open_palm": "Hello! *",
            "fist": "Stop! @",
            "l_shape": "L!",
            "thumbs_up": "Thumbs Up! +1",
            "pointing": "Pointing! >",
            "ok": "Okay! O",
            "cup": "Cup! U",
        }
        return QUICK_ML_TEXT.get(gesture_name, gesture_name.replace("_", " ").title() + "!")
