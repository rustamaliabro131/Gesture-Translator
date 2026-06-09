import cv2
import numpy as np

PANEL_W = 440


def _wrap_text(text, font, font_scale, thickness, max_width):
    words = text.split()
    if not words:
        return [text]
    lines = []
    current = words[0]
    for word in words[1:]:
        test = current + " " + word
        w = cv2.getTextSize(test, font, font_scale, thickness)[0][0]
        if w > max_width:
            lines.append(current)
            current = word
        else:
            current = test
    lines.append(current)
    return lines


def _draw_text(panel, text, pos, font, scale, color, thickness):
    cv2.putText(panel, text, pos, font, scale, color, thickness, cv2.LINE_AA)


def draw_overlay(frame, finger_state, trainer=None):
    h, w, _ = frame.shape
    if trainer and trainer.active:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 60), (w, h), (20, 20, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (0, h - 60), (w, h), (60, 60, 70), 1)

        bits = " ".join(str(b) for b in finger_state) if finger_state else "No hand"
        _draw_text(frame, f"TRAIN MODE  |  {bits}", (14, h - 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)

        msg = ""
        if trainer.phase == "idle":
            msg = "Show gesture, press SPACE  (3x same pattern)"
        elif trainer.phase == "capturing":
            msg = f"Sample {trainer.sample_count}/3 — press SPACE again"
        elif trainer.phase == "steady":
            msg = "Hold steady! One more..."
        elif trainer.phase == "inconsistent":
            msg = "Mismatch! Press SPACE to restart"
        if msg:
            _draw_text(frame, msg, (14, h - 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return frame


def create_text_panel(height, name, text, second_name=None):
    panel = np.zeros((height, PANEL_W, 3), dtype=np.uint8)
    panel[:] = (22, 22, 32)

    bar_h = 40
    cv2.rectangle(panel, (0, 0), (PANEL_W, bar_h), (38, 38, 48), -1)
    cv2.rectangle(panel, (0, bar_h - 2), (PANEL_W, bar_h), (0, 180, 80), 2)
    _draw_text(panel, "HAND GESTURE TRANSLATOR", (22, 27),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 220), 1)

    mid_y = height // 2
    margin = 18

    if text and name:
        name_label = name.replace("_", " ").upper()
        if second_name:
            name_label = f"{name_label}  |  {second_name.replace('_', ' ').upper()}"

        nsize = cv2.getTextSize(name_label, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)[0]
        _draw_text(panel, name_label,
                   ((PANEL_W - nsize[0]) // 2, mid_y - 85),
                   cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 215, 60), 2)

        max_w = PANEL_W - margin * 2 - 8
        scale = 1.1 if len(text) < 20 else (0.85 if len(text) < 45 else 0.65)
        lines = _wrap_text(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2, max_w)
        while len(lines) > 5 and scale > 0.35:
            scale = round(scale - 0.08, 2)
            lines = _wrap_text(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2, max_w)

        line_h = 34
        total_h = len(lines) * line_h
        bg_y = mid_y - 48
        bg_h = total_h + 28

        overlay = panel.copy()
        cv2.rectangle(overlay, (margin, bg_y), (PANEL_W - margin, bg_y + bg_h),
                      (12, 12, 20), -1)
        cv2.addWeighted(overlay, 0.7, panel, 0.3, 0, panel)
        cv2.rectangle(panel, (margin, bg_y), (PANEL_W - margin, bg_y + bg_h),
                      (55, 55, 68), 1)

        text_start_y = bg_y + 22
        for i, line in enumerate(lines):
            tsize = cv2.getTextSize(line, cv2.FONT_HERSHEY_DUPLEX, scale, 2)[0]
            tx = (PANEL_W - tsize[0]) // 2
            ty = text_start_y + i * line_h
            _draw_text(panel, line, (tx + 2, ty + 2),
                       cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), 5)
            _draw_text(panel, line, (tx, ty),
                       cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 3)

        live_y = bg_y + bg_h + 20
        cv2.circle(panel, (30, live_y), 5, (60, 210, 60), -1)
        cv2.circle(panel, (30, live_y), 5, (100, 255, 100), 1)
        _draw_text(panel, "Live", (44, live_y + 4),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 170), 1)
    else:
        wlabel = "WAITING"
        wsize = cv2.getTextSize(wlabel, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)[0]
        _draw_text(panel, wlabel,
                   ((PANEL_W - wsize[0]) // 2, mid_y - 50),
                   cv2.FONT_HERSHEY_DUPLEX, 1.0, (130, 130, 140), 2)

        dots = ". . ."
        dsize = cv2.getTextSize(dots, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 1)[0]
        _draw_text(panel, dots, ((PANEL_W - dsize[0]) // 2, mid_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 115), 1)

        hint = "Show a hand gesture to the camera"
        hsize = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        _draw_text(panel, hint, ((PANEL_W - hsize[0]) // 2, mid_y + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 130, 140), 1)

        cv2.circle(panel, (30, mid_y + 48), 5, (90, 90, 100), -1)
        _draw_text(panel, "No gesture", (44, mid_y + 52),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 120), 1)

    bar_bottom_h = 34
    cv2.rectangle(panel, (0, height - bar_bottom_h), (PANEL_W, height),
                  (38, 38, 48), -1)
    _draw_text(panel, "Q: quit", (18, height - 11),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 160), 1)
    _draw_text(panel, "T: train", (PANEL_W // 2 + 10, height - 11),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 160), 1)

    return panel
