"""Start BMRev.

  python main.py                                 squat, with the webcam
  python main.py --activity sitting --calibrate  save your own correct position first
  python main.py --source video.mp4 --save out.mp4
  python main.py --source photo.jpg --save out.jpg

Keys: Q stops, C saves a new correct position, R starts the count again.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")     # fewer technical messages
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2

from bmrev.evaluator import CONFIG, Calibration
from bmrev.pipeline import BMRev
from bmrev.screen import Sound, draw

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def options():
    p = argparse.ArgumentParser(description="BMRev: judge body movement with one camera")
    p.add_argument("--activity", default="squat", choices=list(json.loads(CONFIG.read_text(encoding="utf-8"))))
    p.add_argument("--source", default="0", help="camera number, video file or photo (default: 0)")
    p.add_argument("--calibrate", action="store_true", help="hold a correct position first and use it as the reference")
    p.add_argument("--no-yolo", action="store_true", help="faster: skip YOLO and use only MediaPipe")
    p.add_argument("--use-2d", action="store_true", help="measure angles in the picture instead of in 3D")
    p.add_argument("--sound", action="store_true", help="play a beep")
    p.add_argument("--save", help="save the result to this file")
    p.add_argument("--no-window", action="store_true", help="do not open a window")
    return p.parse_args()


def main():
    o = options()
    app = BMRev(o.activity, use_yolo=not o.no_yolo, use_3d=not o.use_2d, calibrate=o.calibrate)
    print(f"{app.activity['title']}: place the camera for a {app.activity['view']} view, about 2 metres away.")

    if Path(o.source).suffix.lower() in IMAGES:
        frame = cv2.imread(o.source)
        if frame is None:
            raise SystemExit(f"Cannot open {o.source}")
        result = app.process(frame, 0.0)
        draw(frame, result, app)
        print({k: round(v) for k, v in result.angles.items()})
        if o.save:
            cv2.imwrite(o.save, frame)
        if not o.no_window:
            cv2.imshow("BMRev", frame)
            cv2.waitKey(0)
        app.close()
        return

    live = o.source.isdigit()
    video = cv2.VideoCapture(int(o.source) if live else o.source)
    if live:
        video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not video.isOpened():
        raise SystemExit(f"Cannot open the camera or video: {o.source}")
    rate = video.get(cv2.CAP_PROP_FPS) or 30
    sound, writer, times, number = Sound(o.sound), None, [], 0
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            t = time.perf_counter() if live else number / rate
            number += 1
            result = app.process(frame, t)
            times.append(result.milliseconds)
            sound.update(result.evaluation)
            draw(frame, result, app, 1000 / statistics.mean(times[-20:]))
            if o.save:
                if writer is None:
                    writer = cv2.VideoWriter(o.save, cv2.VideoWriter_fourcc(*"mp4v"), rate, frame.shape[1::-1])
                writer.write(frame)
            if not o.no_window:
                cv2.imshow("BMRev", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c"):
                    app.calibration = Calibration(app.activity["reference"])
                if key == ord("r"):
                    app.evaluator.reset()
    finally:
        app.close()
        video.release()
        if writer:
            writer.release()
        if not o.no_window:
            cv2.destroyAllWindows()
    if times:
        average = statistics.mean(times)
        print(f"Frames: {len(times)}   Average: {average:.0f} ms per frame, {1000 / average:.1f} FPS")
        if app.activity["type"] == "reps":
            print(f"Repetitions: {app.evaluator.reps}, good: {app.evaluator.good_reps}")


if __name__ == "__main__":
    main()
