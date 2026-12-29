"""One Euro filter (report, Landmark Preprocessing).

Slow movement is smoothed strongly, fast movement only a little, so the drawing
does not shake and does not lag behind.
"""
import math

import numpy as np


def _alpha(cutoff, dt):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff=1.2, beta=0.4, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.value = self.speed = self.time = None

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.value is None:
            self.value, self.speed, self.time = x, np.zeros_like(x), t
            return x
        dt = max(t - self.time, 1e-3)
        speed = (x - self.value) / dt
        a = _alpha(self.d_cutoff, dt)
        self.speed = a * speed + (1 - a) * self.speed
        cutoff = self.min_cutoff + self.beta * np.abs(self.speed)
        a = _alpha(cutoff, dt)
        self.value = a * x + (1 - a) * self.value
        self.time = t
        return self.value
