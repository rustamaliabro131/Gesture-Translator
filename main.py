#! python3.12
import json, os
import cv2
import numpy as np

from hand_tracker import HandTracker
from gesture_classifier import classify, classify_advanced, classify_two_hands, get_finger_state, QUICK_TEXT
from overlay import draw_overlay, create_text_panel, PANEL_W
from trainer import Trainer, save_custom_gesture
from ai_translator import AITranslator
from movement_detector import MovementDetector


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        print("Make sure your camera is connected and not in use by another app.")
        input("Press ENTER to exit...")
        return

    # Load Gemini API key from config
    api_key = None
    cfg_path = os.path.join(os.path.dirname(__file__), "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        api_key = cfg.get("gemini_api_key", "")

    tracker = HandTracker(max_hands=2)
    trainer = Trainer()
    ai = AITranslator(api_key=api_key)
    mover = MovementDetector()
    if ai.is_available():
        print("  AI translation: ENABLED (Google Gemini)")
    else:
        print("  AI translation: disabled (Gemini API key missing/invalid)")

    steady_frames = 0
    last_name = None
    last_text = None
    last_state = None
    last_text_source = None
    last_second_name = None

    print("=" * 50)
    print("  Hand Gesture Translator")
    print("=" * 50)
    print("  Controls:")
    print("    q        - Quit")
    print("    t        - Toggle training mode")
    print("    SPACE    - Capture gesture (in training mode)")
    print("    ESC      - Quit")
    print("=" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("WARNING: Failed to grab frame. Retrying...")
            continue

        frame = cv2.flip(frame, 1)
        frame = tracker.find_hands(frame)

        hands = tracker.get_landmarks(frame)

        name = None
        text = None
        state = None
        second_name = None
        two_name = None

        # Always update movement tracker with primary hand
        if hands:
            mover.update(hands[0][0])

        if len(hands) >= 2:
            two_name, two_text = classify_two_hands(hands)
            state = get_finger_state(hands[0][0])
            if two_name:
                name, text = two_name, two_text
            else:
                lm1, _ = hands[0]
                lm2, _ = hands[1]
                n1, t1 = classify_advanced(lm1, ai)
                n2, t2 = classify_advanced(lm2, ai)
                name = n1 or n2
                text = t1 or t2
                second_name = n2 if n1 != n2 else None
        elif hands:
            name, text = classify_advanced(hands[0][0], ai)
            state = get_finger_state(hands[0][0])

        # Movement detection (single-hand gestures only)
        if name and not two_name and hands:
            mov_name, mov_text = mover.detect(name, hands[0][0])
            if mov_name:
                name, text = mov_name, mov_text

        if name:
            if name != last_name:
                steady_frames = 0
                last_name = name
                last_state = state
                last_second_name = second_name
                last_text_source = None

            steady_frames += 1

            last_text = text or QUICK_TEXT.get(name, name.replace("_", " ").title() + "!")
        else:
            steady_frames = 0
            last_name = None
            last_state = None
            last_text = None
            last_second_name = None
            last_text_source = None

        frame = draw_overlay(frame, last_state, trainer)

        h, w = frame.shape[:2]
        panel = create_text_panel(h, last_name, last_text, second_name=last_second_name)
        combined = np.hstack((frame, panel))

        cv2.imshow("Hand Gesture Translator", combined)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

        elif key == ord("t"):
            if not trainer.active:
                trainer.start()
                print("\n[TRAIN ON] Show gesture, press SPACE to capture (3x).")
            else:
                trainer.stop()
                print("[TRAIN OFF]")

        elif key == 32 and trainer.active:
            lm_for_train = None
            if hands:
                lm_for_train, _ = hands[0]
            if lm_for_train and state:
                pattern = "".join(str(b) for b in state)
                if len(pattern) != 5:
                    print(f"  Warning: unexpected state length {len(state)}, skipping")
                else:
                    trainer.capture(pattern)
                    s = trainer.sample_count
                    p = trainer.phase
                    if p == "capturing":
                        print(f"  Sample {s}/3 captured: {pattern}")
                    elif p == "steady":
                        print(f"  Sample 3/3 captured: {pattern}")
            else:
                print("  No hand detected. Show your gesture.")

        if trainer.phase == "steady":
            pattern = trainer.samples[0]
            print(f"\n  Gesture confirmed: {pattern}")
            cap.release()
            cv2.destroyAllWindows()
            label = input("  Enter label text for this gesture: ").strip()
            if label:
                save_custom_gesture(pattern, label)
                print(f"  Saved! '{pattern}' -> '{label}'")
            else:
                print("  Cancelled.")
            trainer.stop()
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("ERROR: Could not reopen webcam.")
                break
            tracker = HandTracker(max_hands=2)
            print("\n  [TRAIN OFF]")
            print("  Press t to train another gesture.")

    cap.release()
    cv2.destroyAllWindows()
    tracker.release()
    print("\nGoodbye!")


if __name__ == "__main__":
    main()
