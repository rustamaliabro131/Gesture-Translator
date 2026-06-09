"""
Real-time gesture diagnostic. Shows detected ternary pattern,
finger curl ratios, and classification result.
Press ESC to quit.
"""
import os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from hand_tracker import HandTracker
from gesture_classifier import (get_ternary_state, get_finger_state,
                                 TERNARY_ALL, QUICK_TEXT, classify_advanced,
                                 _descriptive_ternary_name, _finger_curl, _dist)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open webcam")
    exit(1)

tracker = HandTracker(max_hands=1)

print("=" * 50)
print("Gesture Diagnostic Tool")
print("Show each gesture and see what pattern is detected.")
print("Press ESC to quit.")
print("=" * 50)

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    frame = cv2.flip(frame, 1)
    frame = tracker.find_hands(frame)
    hands = tracker.get_landmarks(frame)

    overlay = frame.copy()
    y = 30

    if hands:
        lm, side = hands[0]
        state3 = get_ternary_state(lm)
        state2 = get_finger_state(lm)
        pat3 = "".join(str(b) for b in state3)
        pat2 = "".join(str(b) for b in state2)

        # Curl ratios
        ratios = []
        for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
            d_tip = _dist(lm[tip], lm[mcp])
            d_pip = _dist(lm[pip], lm[mcp])
            ratios.append(d_tip / (d_pip + 1e-6))

        # Thumb angle
        v1 = (lm[3][0] - lm[2][0], lm[3][1] - lm[2][1])
        v2 = (lm[4][0] - lm[3][0], lm[4][1] - lm[3][1])
        dot = v1[0]*v2[0] + v1[1]*v2[1]
        n1 = (v1[0]**2 + v1[1]**2)**0.5
        n2 = (v2[0]**2 + v2[1]**2)**0.5
        thumb_cos = dot / (n1 * n2 + 1e-6)

        # Classification
        name, text = classify_advanced(lm)

        cv2.putText(overlay, f"Hand: {side}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        y += 30
        cv2.putText(overlay, f"Ternary: {pat3}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        y += 30
        cv2.putText(overlay, f"Binary:  {pat2}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)
        y += 30
        cv2.putText(overlay, f"Thumb cos: {thumb_cos:.3f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
        y += 30
        finger_names = ["Index", "Mid", "Ring", "Pinky"]
        for i, r in enumerate(ratios):
            state = "C" if r <= 0.65 else ("S" if r <= 1.15 else "E")
            cv2.putText(overlay, f"{finger_names[i]}: {r:.3f} ({state})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
            y += 22
        y += 10

        if name:
            cv2.putText(overlay, f">> {text}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(overlay, "No hand detected", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.putText(overlay, "DIAGNOSTIC MODE - ESC to quit", (10, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

    cv2.imshow("Gesture Diagnostic", overlay)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
tracker.release()
print("Done.")
