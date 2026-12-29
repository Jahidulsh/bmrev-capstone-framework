"""Draws the feedback on the video and plays an optional sound."""
import cv2
import numpy as np

from .features import JOINTS

LINES = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30), (29, 31), (30, 32), (7, 11), (8, 12)]
COLOURS = {"good": (110, 200, 90), "fair": (60, 190, 245), "adjust": (90, 130, 245), "no body": (170, 170, 170),
           "up": (220, 190, 120), "down": (220, 190, 120)}
ADVICE = {
    "trunk": ("Lean forward a little more", "Keep your back more upright"),
    "neck": ("Relax your neck", "Bring your head back over your shoulders"),
    "knee": ("Bend your knees less", "Bend your knees more"),
    "hip": ("Lower your hips less", "Lower your hips more"),
}
STRAIGHT = {"knee": "Straighten your knees", "hip": "Straighten your hips"}


def advice(joint, angles, reference):
    """One short sentence about the joint that needs the most change."""
    if joint not in ADVICE or joint not in angles:
        return ""
    more = angles[joint] > reference[joint]
    if reference[joint] > 150 and joint in STRAIGHT:
        return STRAIGHT[joint]
    return ADVICE[joint][1 if more else 0]


def text(frame, words, x, y, size=0.7, colour=(255, 255, 255), thick=2):
    cv2.putText(frame, words, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, (20, 20, 20), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, words, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


def draw(frame, result, app, fps=None):
    h, w = frame.shape[:2]
    k = max(0.45, min(w, h) / 720)
    ev = result.evaluation or {}
    colour = COLOURS.get(ev.get("state"), (255, 255, 255))
    if result.found:
        seen = result.visibility >= 0.5
        p = result.points.astype(int)
        for a, b in LINES:
            if seen[a] and seen[b]:
                cv2.line(frame, tuple(map(int, p[a])), tuple(map(int, p[b])), colour, max(2, int(4 * k)), cv2.LINE_AA)
        for i in range(33):
            if seen[i]:
                cv2.circle(frame, tuple(map(int, p[i])), max(2, int(5 * k)), (255, 255, 255), -1, cv2.LINE_AA)
        for joint in app.activity["weights"]:
            for side in ("left_", "right_"):
                if side + joint in result.angles:
                    x, y = p[JOINTS[side + joint][1]]
                    text(frame, f"{result.angles[side + joint]:.0f}", x + 8 * k, y - 8 * k, 0.6 * k, thick=max(1, int(2 * k)))

    panel = frame[: int(118 * k)]
    panel[:] = (panel * 0.35).astype(np.uint8)
    thick = max(1, int(2 * k))
    text(frame, app.activity["title"], 16 * k, 34 * k, 0.9 * k, thick=thick)
    if result.calibrating is not None:
        line, line2 = f"Hold the correct position: {result.calibrating * 100:.0f}%", "Saving your own reference"
    elif not result.found or ev.get("state") == "no body":
        line, line2 = "Step back so the camera sees your body", ""
    elif app.activity["type"] == "reps":
        last = ev.get("last_rep")
        line = f"Count: {ev['reps']}   Good: {ev['good_reps']}"
        line2 = f"Last one: {last['state']}, difference {last['score']:.0f}" if last else "Start when you are ready"
        if last and last["state"] != "good":
            line2 += f" (check your {last['worst']})"
    else:
        line = f"{ev['state'].capitalize()}, difference {ev['score']:.0f} degrees"
        line2 = "" if ev["state"] == "good" else advice(ev["worst"], result.angles, app.evaluator.reference)
    text(frame, line, 16 * k, 70 * k, 0.8 * k, colour, thick)
    text(frame, line2, 16 * k, 102 * k, 0.65 * k, thick=thick)
    if fps:
        text(frame, f"{fps:.0f} FPS", w - 120 * k, 34 * k, 0.65 * k, thick=thick)
    return frame


class Sound:
    """Short beep when a repetition is counted or the posture needs a change."""

    def __init__(self, on):
        self.on, self.reps, self.state = on, 0, None

    def update(self, ev):
        if not self.on or not ev:
            return
        if ev["reps"] > self.reps:
            self.beep(880 if ev["last_rep"]["state"] == "good" else 440)
        elif ev["state"] == "adjust" and self.state != "adjust":
            self.beep(440)
        self.reps, self.state = ev["reps"], ev["state"]

    @staticmethod
    def beep(tone):
        try:
            import threading
            import winsound
            threading.Thread(target=winsound.Beep, args=(tone, 160), daemon=True).start()
        except ImportError:
            print("\a", end="", flush=True)
