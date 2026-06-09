import cv2
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
from mediapipe.tasks.python.vision import drawing_utils, drawing_styles
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_PATH = "hand_landmarker.task"


class HandTracker:
    def __init__(self, model_path=MODEL_PATH, max_hands=2,
                 detection_confidence=0.5, tracking_confidence=0.5):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.frame_count = 0

    def find_hands(self, frame, draw=True):
        self.frame_count += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(self.frame_count * 33)
        self.result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if draw and self.result.hand_landmarks:
            for i, hand_landmarks in enumerate(self.result.hand_landmarks):
                drawing_utils.draw_landmarks(
                    frame,
                    hand_landmarks,
                    connections=HandLandmarksConnections.HAND_CONNECTIONS,
                    landmark_drawing_spec=drawing_styles.get_default_hand_landmarks_style(),
                    connection_drawing_spec=drawing_styles.get_default_hand_connections_style(),
                )
                if self.result.handedness:
                    label = self.result.handedness[i][0].category_name
                    h, w, _ = frame.shape
                    wrist = hand_landmarks[0]
                    cx, cy = int(wrist.x * w), int(wrist.y * h)
                    cv2.putText(frame, label, (cx - 20, cy - 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return frame

    def get_landmarks(self, frame):
        if not hasattr(self, "result") or not self.result.hand_landmarks:
            return []
        h, w, _ = frame.shape
        hands = []
        for i, hand_landmarks in enumerate(self.result.hand_landmarks):
            pts = [(int(lm.x * w), int(lm.y * h), lm.z) for lm in hand_landmarks]
            handedness = self.result.handedness[i][0].category_name if self.result.handedness else "Unknown"
            hands.append((pts, handedness))
        # Sort: right hand first, then left
        hands.sort(key=lambda x: (0 if x[1] == "Right" else 1))
        return hands

    def release(self):
        self.landmarker.close()
