"""Runs every step for one video frame (report, Real-Time System Integration)."""
import time
from dataclasses import dataclass, field

from .evaluator import Calibration, Evaluator, load_activity
from .features import joint_angles
from .filters import OneEuroFilter


@dataclass
class Result:
    found: bool = False
    points: object = None
    visibility: object = None
    box: object = None
    angles: dict = field(default_factory=dict)
    evaluation: dict = field(default_factory=dict)
    calibrating: float = None
    milliseconds: float = 0.0


class BMRev:
    def __init__(self, activity="squat", use_yolo=True, use_3d=True, detect_every=5,
                 reference=None, calibrate=False, person=None, pose=None):
        self.activity = load_activity(activity)
        if pose is None:
            from .detector import PersonDetector, PoseEstimator
            pose = PoseEstimator()
            person = PersonDetector() if use_yolo else None
        self.person, self.pose, self.use_3d, self.detect_every = person, pose, use_3d, detect_every
        self.evaluator = Evaluator(self.activity, reference)
        self.calibration = Calibration(self.activity["reference"]) if calibrate else None
        self.image_filter, self.world_filter = OneEuroFilter(beta=0.01), OneEuroFilter()
        self.box, self.frame_number, self.missing = None, 0, 0

    def close(self):
        if hasattr(self.pose, "close"):
            self.pose.close()

    def process(self, frame, t=None):
        start = time.perf_counter()
        t = start if t is None else t
        if self.person and (self.box is None or self.frame_number % self.detect_every == 0):
            self.box = self.person(frame)
        self.frame_number += 1
        result = Result(box=self.box)

        body = self.pose(frame, self.box) if (self.box is not None or not self.person) else None
        if body is None:
            self.missing += 1
            if self.missing > 10:  # the person left: do not mix old and new movement
                self.image_filter.reset()
                self.world_filter.reset()
            result.evaluation = self.evaluator.update({})
        else:
            self.missing = 0
            points, world, visibility = body
            result.found, result.visibility = True, visibility
            result.points = self.image_filter(points, t)
            world = self.world_filter(world, t)
            result.angles = joint_angles(world if self.use_3d else result.points, visibility)
            if self.calibration:
                if self.calibration.add(result.angles):
                    self.evaluator.reference.update(self.calibration.reference())
                    self.calibration = None
                else:
                    result.calibrating = self.calibration.progress
            if result.calibrating is None:
                result.evaluation = self.evaluator.update(result.angles)
        result.milliseconds = (time.perf_counter() - start) * 1000
        return result
