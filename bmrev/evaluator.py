"""Movement and posture evaluation (report, equations 2 and 3).

  d_i = |angle_i - reference_i|        difference for each joint
  R   = sum(w_i * d_i), sum(w_i) = 1   one number for the whole body

R is only a project indicator. It is not a medical score.
"""
import json
from pathlib import Path

CONFIG = Path(__file__).with_name("activities.json")


def load_activity(name, path=CONFIG):
    activities = json.loads(Path(path).read_text(encoding="utf-8"))
    if name not in activities:
        raise ValueError(f"Unknown activity '{name}'. Choose from: {', '.join(activities)}")
    return activities[name]


def deviation(angles, reference, weights):
    """Return (R, {joint: d_i}). Hidden joints are skipped and the other weights are scaled up to 1."""
    parts = {j: abs(angles[j] - reference[j]) for j in weights if j in angles and j in reference}
    total = sum(weights[j] for j in parts)
    if total < 0.5:  # more than half of the important joints are hidden
        return None, parts
    return sum(weights[j] / total * d for j, d in parts.items()), parts


class Evaluator:
    def __init__(self, activity, reference=None, smoothing=0.25):
        self.activity = activity
        self.reference = dict(activity["reference"], **(reference or {}))
        self.smoothing = smoothing
        self.reset()

    def reset(self):
        self.score = None      # smoothed R
        self.state = "no body"
        self.reps, self.good_reps, self.last_rep = 0, 0, None
        self._down, self._lowest = False, None

    def _label(self, score):
        return "good" if score <= self.activity["good"] else "fair" if score <= self.activity["fair"] else "adjust"

    def update(self, angles):
        score, parts = deviation(angles, self.reference, self.activity["weights"])
        worst = max(parts, key=lambda j: parts[j] * self.activity["weights"][j]) if parts else None
        if self.activity["type"] == "reps":
            self._update_reps(angles, score, worst)
        elif score is None:
            self.score, self.state = None, "no body"
        else:
            self.score = score if self.score is None else self.score + self.smoothing * (score - self.score)
            self.state = self._label(self.score)
        return {"state": self.state, "score": self.score, "parts": parts, "worst": worst,
                "reps": self.reps, "good_reps": self.good_reps, "last_rep": self.last_rep}

    def _update_reps(self, angles, score, worst):
        """Count one repetition from up to down to up. Judge it at its lowest point."""
        bend = angles.get(self.activity["count_joint"])
        if bend is None or score is None:
            self.state = "no body"
            return
        if not self._down and bend < self.activity["down_below"]:
            self._down, self._lowest = True, None
        if self._down:
            if self._lowest is None or bend < self._lowest["bend"]:
                self._lowest = {"bend": bend, "score": score, "worst": worst}
            if bend > self.activity["up_above"]:
                label = self._label(self._lowest["score"])
                self.reps += 1
                self.good_reps += label == "good"
                self.last_rep = dict(self._lowest, state=label, number=self.reps)
                self._down = False
        self.score = self._lowest["score"] if self._down else (self.last_rep or {}).get("score")
        self.state = "down" if self._down else "up"


class Calibration:
    """Records the angles while the person holds a correct position, then takes the median."""

    def __init__(self, joints, frames=60):
        self.joints, self.frames, self.samples = list(joints), frames, []

    def add(self, angles):
        if all(j in angles for j in self.joints):
            self.samples.append([angles[j] for j in self.joints])
        return len(self.samples) >= self.frames

    @property
    def progress(self):
        return min(1.0, len(self.samples) / self.frames)

    def reference(self):
        columns = [sorted(c) for c in zip(*self.samples)]
        return {j: round(c[len(c) // 2], 1) for j, c in zip(self.joints, columns)}
