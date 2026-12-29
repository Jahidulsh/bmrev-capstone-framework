"""Find the person, then the 33 body landmarks (report, Human Pose Detection)."""
import urllib.request
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task")


def pose_model():
    """Return the MediaPipe model file. It is downloaded once, about 9 MB."""
    path = MODELS / "pose_landmarker_full.task"
    if not path.exists():
        MODELS.mkdir(exist_ok=True)
        print("Downloading the MediaPipe pose model (about 9 MB)...")
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(POSE_URL, part)
        part.replace(path)
    return path


class PersonDetector:
    """YOLOv11-Pose. Returns the box (x1, y1, x2, y2) around the largest person."""

    def __init__(self, confidence=0.4):
        from ultralytics import YOLO
        MODELS.mkdir(exist_ok=True)
        self.model = YOLO(str(MODELS / "yolo11n-pose.pt"))  # downloaded on the first run
        self.confidence = confidence

    def __call__(self, frame):
        boxes = self.model(frame, conf=self.confidence, verbose=False)[0].boxes.xyxy.cpu().numpy()
        if len(boxes) == 0:
            return None
        sizes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return boxes[int(np.argmax(sizes))]


class PoseEstimator:
    """MediaPipe Pose. Returns image points (pixels), 3D world points (metres) and visibility."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=pose_model().read_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_poses=1)
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def __call__(self, frame, box=None, margin=0.2):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (0, 0, w, h) if box is None else box
        dx, dy = (x2 - x1) * margin * (box is not None), (y2 - y1) * margin * (box is not None)
        x1, y1 = int(max(0, x1 - dx)), int(max(0, y1 - dy))
        x2, y2 = int(min(w, x2 + dx)), int(min(h, y2 + dy))
        if x2 - x1 < 20 or y2 - y1 < 20:
            return None
        part = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        found = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=part))
        if not found.pose_landmarks:
            return None
        points = np.array([[x1 + p.x * (x2 - x1), y1 + p.y * (y2 - y1)] for p in found.pose_landmarks[0]])
        world = np.array([[p.x, p.y, p.z] for p in found.pose_world_landmarks[0]])
        visible = np.array([p.visibility for p in found.pose_landmarks[0]])
        return points, world, visible

    def close(self):
        self._landmarker.close()
