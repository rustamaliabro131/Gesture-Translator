import math


class MovementDetector:
    def __init__(self, window=45):
        self.history = []
        self.window = window
        self.cooldown = 0

    def update(self, landmarks):
        wrist = landmarks[0]
        self.history.append((wrist[0], wrist[1]))
        if len(self.history) > self.window:
            self.history.pop(0)
        if self.cooldown > 0:
            self.cooldown -= 1

    def detect(self, static_name, landmarks):
        if self.cooldown > 0 or len(self.history) < 20:
            return None, None

        if static_name == "open_palm":
            if self._is_waving():
                self.cooldown = 60
                return "wave", "Hello! / Goodbye! / Hi there!"
            if self._is_moving_downward() and landmarks[0][1] < 200:
                self.cooldown = 60
                return "thank_you", "Thank you! / Thanks!"
            if self._is_circular():
                self.cooldown = 60
                return "please", "Please! / I beg you!"

        elif static_name == "fist":
            if self._is_circular():
                self.cooldown = 60
                return "sorry", "I'm sorry / My apologies / Sorry"

        elif static_name == "pointing":
            if self._is_jabbing():
                self.cooldown = 60
                return "come_here", "Come here! / Follow!"

        return None, None

    def reset(self):
        self.history.clear()
        self.cooldown = 0

    def _smooth(self, data, window=3):
        if len(data) < window:
            return data
        result = []
        for i in range(len(data)):
            start = max(0, i - window // 2)
            end = min(len(data), i + window // 2 + 1)
            result.append(sum(data[start:end]) / (end - start))
        return result

    def _is_waving(self):
        recent = self.history[-20:]
        xs = [p[0] for p in recent]
        smoothed = self._smooth(xs, 3)
        changes = 0
        for i in range(2, len(smoothed)):
            if (smoothed[i] - smoothed[i-1]) * (smoothed[i-1] - smoothed[i-2]) < 0:
                changes += 1
        return changes >= 3

    def _is_moving_downward(self):
        early = self.history[-20:-10]
        recent = self.history[-10:]
        if len(early) < 10 or len(recent) < 10:
            return False
        avg_early_y = sum(p[1] for p in early) / len(early)
        avg_recent_y = sum(p[1] for p in recent) / len(recent)
        return avg_recent_y > avg_early_y + 40

    def _is_circular(self):
        if len(self.history) < 30:
            return False
        recent = self.history[-30:]
        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        cx, cy = sum(xs)/len(xs), sum(ys)/len(ys)
        quadrants = [0]*4
        for x, y in recent:
            if x > cx and y <= cy:
                quadrants[0] += 1
            elif x <= cx and y <= cy:
                quadrants[1] += 1
            elif x <= cx and y > cy:
                quadrants[2] += 1
            else:
                quadrants[3] += 1
        return all(q >= 4 for q in quadrants)

    def _is_jabbing(self):
        if len(self.history) < 15:
            return False
        recent = self.history[-10:]
        early = self.history[-15:-5]
        avg_recent_x = sum(p[0] for p in recent) / len(recent)
        avg_early_x = sum(p[0] for p in early) / len(early)
        dx = abs(avg_recent_x - avg_early_x)
        avg_recent_y = sum(p[1] for p in recent) / len(recent)
        avg_early_y = sum(p[1] for p in early) / len(early)
        dy = abs(avg_recent_y - avg_early_y)
        return dx > 40 or dy > 40
