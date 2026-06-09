"""
Train Random Forest model from extracted features (.npz)
Saves to gesture_model/model.joblib + metadata.json
"""
import os, json, warnings
import numpy as np

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "gesture_model")
NPZ_PATH = os.path.join(BASE_DIR, "gesture_training_data.npz")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from joblib import dump

data = np.load(NPZ_PATH)
X, y = data["X"], data["y"]
classes = list(data["classes"])

label_to_id = {c: i for i, c in enumerate(classes)}
id_to_label = {i: c for c, i in label_to_id.items()}

print(f"Loaded {len(X)} samples, {len(classes)} classes: {classes}")
print(f"Feature dim: {X.shape[1]}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=300, max_depth=20,
                               random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print(f"\nTest accuracy: {acc:.4f} ({acc*100:.2f}%)")

y_pred = model.predict(X_test)
print("\nPer-class report:")
print(classification_report(y_test, y_pred, target_names=classes, zero_division=0))

os.makedirs(MODEL_DIR, exist_ok=True)
dump(model, os.path.join(MODEL_DIR, "model.joblib"))

meta = {
    "label_to_id": label_to_id,
    "id_to_label": id_to_label,
    "feature_dim": X.shape[1],
    "samples": int(len(X)),
    "accuracy": float(acc),
    "classes": classes,
}
with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nModel saved to {MODEL_DIR}/")
print("Ready. Run main.py to use the ML-enhanced classifier.")
