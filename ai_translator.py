"""
AI translator using Google Gemini for hand gesture recognition.
Replaces OpenRouter — Gemini classifies gestures directly from landmarks.
"""
import json, os, time

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

GESTURE_LIST = [
    "thumbs_up", "thumbs_down", "open_palm", "fist", "pointing",
    "peace", "ok", "l_shape", "iloveyou", "rock_on", "call_me",
    "pinch", "claw", "cupped", "four_fingers", "middle_finger",
    "hang_loose", "spock", "three", "w_shape", "prayer",
    "wave", "thank_you", "please", "sorry", "heart", "crossed_fingers",
    "come_here", "time_out", "steepling", "deer", "spider",
    "gun", "shaka", "asl_a", "asl_b", "asl_c",
]


class AITranslator:
    def __init__(self, api_key=None):
        self.client = None
        self.model_name = "gemini-2.0-flash"
        self.enabled = False
        self.gesture_cache = {}
        self.text_cache = {}
        self._frame_count = 0
        self._last_classification = (None, None, 0.0)
        self._classify_every = 15

        if api_key:
            self._init_gemini(api_key)
        else:
            self._load_config()

    def _load_config(self):
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH) as f:
                cfg = json.load(f)
            key = cfg.get("gemini_api_key", "") or cfg.get("api_key", "")
            if key:
                self._init_gemini(key)

    def _init_gemini(self, api_key):
        try:
            from google import genai
            self.client = genai.Client(api_key=api_key)
            self.model_name = "gemini-2.0-flash"
            self.enabled = True
        except Exception as e:
            print(f"[Gemini] Init failed: {e}")

    def is_available(self):
        return self.enabled and self.client is not None

    def classify_landmarks(self, landmarks):
        """Classify hand gesture from MediaPipe landmarks using Gemini.
        Returns (gesture_name, confidence). Runs at most every N frames."""
        if not self.is_available() or not landmarks:
            return None, 0.0

        self._frame_count += 1
        if self._frame_count % self._classify_every != 0:
            return self._last_classification[0], self._last_classification[2]

        # Build a concise description of hand shape
        wrist = landmarks[0]
        pts = landmarks[:21]
        hand_sz = max(((pts[0][0]-pts[9][0])**2 + (pts[0][1]-pts[9][1])**2)**0.5, 1)

        finger_state = []
        for i, (name, tip, pip, mcp) in enumerate([
            ("Thumb", 4, 3, 2), ("Index", 8, 6, 5),
            ("Middle", 12, 10, 9), ("Ring", 16, 14, 13), ("Pinky", 20, 18, 17)
        ]):
            if i == 0:
                d_tip_w = ((pts[tip][0]-pts[0][0])**2 + (pts[tip][1]-pts[0][1])**2)**0.5
                d_ip_w = ((pts[pip][0]-pts[0][0])**2 + (pts[pip][1]-pts[0][1])**2)**0.5
                wr_ratio = d_tip_w / (d_ip_w + 1e-6)
                d_tip_idx = ((pts[4][0]-pts[5][0])**2 + (pts[4][1]-pts[5][1])**2)**0.5
                idx_ratio = d_tip_idx / hand_sz

                v1x = pts[3][0] - pts[2][0]
                v1y = pts[3][1] - pts[2][1]
                v2x = pts[4][0] - pts[3][0]
                v2y = pts[4][1] - pts[3][1]
                dot = v1x*v2x + v1y*v2y
                n1 = (v1x*v1x + v1y*v1y)**0.5
                n2 = (v2x*v2x + v2y*v2y)**0.5
                cos_a = dot / (n1 * n2 + 1e-6)

                ext = sum([cos_a > 0.5, wr_ratio > 1.15, idx_ratio > 0.35])
                curled = sum([cos_a < 0.0, wr_ratio < 0.85, idx_ratio < 0.20])

                if ext >= 2:
                    finger_state.append(f"{name}:extended")
                elif curled >= 2:
                    finger_state.append(f"{name}:curled")
                else:
                    finger_state.append(f"{name}:semi")
            else:
                d_tip = ((pts[tip][0]-pts[mcp][0])**2 + (pts[tip][1]-pts[mcp][1])**2)**0.5
                d_pip = ((pts[pip][0]-pts[mcp][0])**2 + (pts[pip][1]-pts[mcp][1])**2)**0.5
                ratio = d_tip / (d_pip + 1e-6)
                if ratio > 1.15:
                    finger_state.append(f"{name}:extended")
                elif ratio > 0.65:
                    finger_state.append(f"{name}:semi")
                else:
                    finger_state.append(f"{name}:curled")

        # Index-to-thumb distance for OK/pinch
        d_idx_thumb = ((pts[4][0]-pts[8][0])**2 + (pts[4][1]-pts[8][1])**2)**0.5
        tip_close = d_idx_thumb / hand_sz < 0.2

        desc = ", ".join(finger_state)
        if tip_close:
            desc += "; thumb+index tips close"

        prompt = (
            f"Gesture from finger states: {desc}\n"
            f"thumb+index tip close: {tip_close}\n"
            f"Options: {', '.join(GESTURE_LIST)}\n"
            "Reply with one word only (the gesture name):"
        )

        try:
            response = self.client.models.generate_content(model=self.model_name, contents=prompt)
            gesture = response.text.strip().lower().rstrip(".!")
            confidence = 0.85

            if gesture not in GESTURE_LIST:
                # Gemini may return variations — fuzzy match
                for g in GESTURE_LIST:
                    if g in gesture or gesture in g:
                        gesture = g
                        confidence = 0.7
                        break
                else:
                    self._last_classification = (None, None, 0.0)
                    return None, 0.0

            self._last_classification = (gesture, None, confidence)
            return gesture, confidence
        except Exception as e:
            print(f"[Gemini] classify error: {e}")
            self._last_classification = (None, None, 0.0)
            return None, 0.0

    def translate(self, gesture_name, builtin_text):
        if not self.is_available():
            return builtin_text
        if gesture_name in self.text_cache:
            return self.text_cache[gesture_name]

        prompt = (
            f"Convert this gesture name into a short natural English phrase (max 8 words): {gesture_name}\n\n"
            "Examples:\n"
            "thumbs_up -> Awesome work!\n"
            "open_palm -> Hello everyone!\n"
            "fist -> Stop right there\n"
            "pointing -> Look over there!\n"
            "peace -> Peace and love\n"
            "ok -> All good!\n"
            "iloveyou -> Love you!\n"
            "thumbs_down -> No way\n"
            "prayer -> Thank you / Namaste\n"
            "call_me -> Call me!\n"
            "rock_on -> Rock on!\n"
            "hang_loose -> Take it easy\n"
            "spock -> Live long\n\n"
            "Reply with ONLY the phrase, no quotes."
        )
        try:
            response = self.client.models.generate_content(model=self.model_name, contents=prompt)
            text = response.text.strip().strip('"\'')
            self.text_cache[gesture_name] = text
            return text
        except Exception as e:
            print(f"[Gemini] translate error: {e}")
            return builtin_text

    def classify_and_translate(self, landmarks):
        """One-stop: classify then translate. Returns (gesture_name, display_text)."""
        gname, conf = self.classify_landmarks(landmarks)
        if gname:
            from gesture_classifier import QUICK_TEXT
            text = QUICK_TEXT.get(gname, self.translate(gname, gname.replace("_", " ").title()))
            return gname, text
        return None, None

    def translate_advanced(self, gesture_id, description, orientation, curl_ratios):
        try:
            return self.translate(gesture_id, f"{description}!")
        except Exception:
            return f"{description}!"
