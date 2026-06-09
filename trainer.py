import json
import os

GESTURE_DB_PATH = os.path.join(os.path.dirname(__file__), "gesture_db.json")


def save_custom_gesture(pattern, text):
    db = {}
    if os.path.exists(GESTURE_DB_PATH):
        with open(GESTURE_DB_PATH) as f:
            db = json.load(f)
    if "patterns" not in db:
        db["patterns"] = {}
    idx = len(db["patterns"]) + 1
    db["patterns"][pattern] = {"text": text, "name": f"custom_{idx}"}
    with open(GESTURE_DB_PATH, "w") as f:
        json.dump(db, f, indent=2)


class Trainer:
    def __init__(self):
        self.active = False
        self.samples = []
        self.phase = "idle"
        self.sample_count = 0

    def start(self):
        self.active = True
        self.samples = []
        self.phase = "idle"
        self.sample_count = 0

    def stop(self):
        self.active = False
        self.samples = []
        self.phase = "idle"
        self.sample_count = 0

    def capture(self, pattern):
        if self.phase == "idle":
            self.samples = [pattern]
            self.sample_count = 1
            self.phase = "capturing"

        elif self.phase == "capturing":
            if pattern != self.samples[0]:
                self.phase = "inconsistent"
                self.samples = []
                self.sample_count = 0
                return
            self.samples.append(pattern)
            self.sample_count = len(self.samples)
            if self.sample_count >= 3:
                self.phase = "steady"

        elif self.phase == "inconsistent":
            self.samples = [pattern]
            self.sample_count = 1
            self.phase = "capturing"
