"""Tests with a computer-made body, so no camera or model is needed.

Run:  python -m unittest discover tests
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bmrev.evaluator import Calibration, Evaluator, deviation, load_activity
from bmrev.features import angle, joint_angles, normalise
from bmrev.filters import OneEuroFilter
from bmrev.pipeline import BMRev


def body(knee=178.0, trunk=2.0, neck=5.0):
    """33 landmarks of a side view. The shin leans half of the knee bend."""
    p, rad = np.zeros((33, 3)), math.radians
    bend = 180 - knee
    shin, thigh = rad(bend * 0.4), rad(bend * 0.6)
    ankle = np.array([0.0, 0.0])
    knee_p = ankle + 0.42 * np.array([math.sin(shin), -math.cos(shin)])
    hip = knee_p + 0.42 * np.array([-math.sin(thigh), -math.cos(thigh)])
    shoulder = hip + 0.5 * np.array([math.sin(rad(trunk)), -math.cos(rad(trunk))])
    ear = shoulder + 0.22 * np.array([math.sin(rad(trunk + neck)), -math.cos(rad(trunk + neck))])
    for side, z in ((0, -0.12), (1, 0.12)):
        for index, xy in ((7, ear), (11, shoulder), (13, shoulder + [0.02, 0.28]), (15, shoulder + [0.04, 0.54]),
                          (23, hip), (25, knee_p), (27, ankle), (29, ankle + [-0.05, 0.05]), (31, ankle + [0.18, 0.05])):
            p[index + side] = [xy[0], xy[1], z]
    p[0] = [ear[0] + 0.1, ear[1], 0]
    return p


SEEN = np.ones(33)


class FeatureTests(unittest.TestCase):
    def test_angle(self):
        self.assertAlmostEqual(angle([1, 0], [0, 0], [0, 1]), 90)
        self.assertAlmostEqual(angle([1, 0], [0, 0], [-1, 0]), 180)
        self.assertIsNone(angle([0, 0], [0, 0], [1, 1]))

    def test_known_body(self):
        got = joint_angles(body(knee=90, trunk=30, neck=12), SEEN)
        self.assertAlmostEqual(got["knee"], 90, places=3)
        self.assertAlmostEqual(got["trunk"], 30, places=3)
        self.assertAlmostEqual(got["neck"], 12, places=3)

    def test_distance_from_camera_does_not_matter(self):
        near, far = joint_angles(body(knee=110) * 3 + 5, SEEN), joint_angles(body(knee=110), SEEN)
        for joint in far:
            self.assertAlmostEqual(near[joint], far[joint], places=4)
        self.assertAlmostEqual(np.linalg.norm(normalise(body() * 7)[11, :2]), 1, delta=0.05)

    def test_hidden_joint_is_skipped(self):
        seen = SEEN.copy()
        seen[25] = 0.1
        got = joint_angles(body(knee=100), seen)
        self.assertNotIn("left_knee", got)
        self.assertAlmostEqual(got["knee"], 100, places=3)  # the right leg is still used


class FilterTests(unittest.TestCase):
    def test_less_shaking_and_no_long_delay(self):
        rnd, f = np.random.default_rng(1), OneEuroFilter()
        noisy = 1 + rnd.normal(0, 0.02, 300)
        smooth = np.array([f(x, i / 30) for i, x in enumerate(noisy)]).ravel()
        self.assertLess(smooth[50:].std(), noisy[50:].std() * 0.6)
        for i in range(300, 360):
            value = f(2.0, i / 30)
        self.assertAlmostEqual(float(value), 2.0, delta=0.02)


class EvaluatorTests(unittest.TestCase):
    def test_weights(self):
        for name in ("standing", "sitting", "squat"):
            a = load_activity(name)
            self.assertAlmostEqual(sum(a["weights"].values()), 1)
            self.assertEqual(set(a["weights"]), set(a["reference"]))
        with self.assertRaises(ValueError):
            load_activity("flying")

    def test_formula(self):
        score, parts = deviation({"knee": 100, "hip": 90}, {"knee": 90, "hip": 80}, {"knee": 0.6, "hip": 0.4})
        self.assertAlmostEqual(score, 10)
        self.assertEqual(parts, {"knee": 10, "hip": 10})
        self.assertIsNone(deviation({"hip": 90}, {"knee": 90, "hip": 80}, {"knee": 0.6, "hip": 0.4})[0])

    def test_posture_states(self):
        e = Evaluator(load_activity("standing"))
        for _ in range(40):
            good = e.update(joint_angles(body(), SEEN))
        self.assertEqual(good["state"], "good")
        for _ in range(40):
            bad = e.update(joint_angles(body(trunk=45, neck=35), SEEN))
        self.assertEqual((bad["state"], bad["worst"]), ("adjust", "trunk"))
        self.assertEqual(e.update({})["state"], "no body")

    def test_calibration_uses_the_person(self):
        c = Calibration(["trunk", "neck"], frames=5)
        for i in range(5):
            done = c.add({"trunk": 10 + i, "neck": 20})
        self.assertTrue(done)
        self.assertEqual(c.reference(), {"trunk": 12, "neck": 20})


class PipelineTests(unittest.TestCase):
    def run_squats(self, depths):
        state = {"p": body()}
        app = BMRev("squat", pose=lambda frame, box: (state["p"][:, :2] * 300 + 400, state["p"], SEEN))
        rnd, n = np.random.default_rng(2), 0
        for depth in depths:
            for i in range(90):  # three seconds for one squat
                k = (1 - math.cos(i / 90 * 2 * math.pi)) / 2
                state["p"] = body(knee=178 - (178 - depth) * k, trunk=2 + 32 * k) + rnd.normal(0, 0.003, (33, 3))
                result = app.process(None, n / 30)
                n += 1
        return result.evaluation

    def test_counts_squats_and_judges_depth(self):
        ev = self.run_squats([90, 92, 88, 120])  # the last one is not deep enough
        self.assertEqual(ev["reps"], 4)
        self.assertEqual(ev["good_reps"], 3)
        self.assertNotEqual(ev["last_rep"]["state"], "good")

    def test_small_movement_is_not_counted(self):
        self.assertEqual(self.run_squats([150, 145])["reps"], 0)

    def test_nobody_in_the_picture(self):
        app = BMRev("standing", pose=lambda frame, box: None)
        result = app.process(None, 0.0)
        self.assertFalse(result.found)
        self.assertEqual(result.evaluation["state"], "no body")


if __name__ == "__main__":
    unittest.main()
