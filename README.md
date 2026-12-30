<a href="https://jahidulsh.github.io/#bmrev"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/desk-dark.webp"><img src="docs/desk-light.webp" alt="A monitor with a figure doing a squat and the knee angle. An illustration, not output from the system" width="100%"></picture></a>

# BMRev: Body Movement Recognition and Evaluation

BMRev is designed to judge how well a person performs a movement, using one ordinary camera and no wearable sensors. It compares the person's joint angles with a reference movement and shows feedback on screen, with optional sound.

Capstone project, B.Sc. in Computer Science and Engineering, BUBT, 2026.

**Team of 5:** Md. Monirul Islam, Md. Jahidul Islam Shihab, Abu Siam Murad, Md. Al Nasir Uddin Siam, Yeasir Ibna Hasibur Rahman

> **Status: in progress.** The report covers the introduction, literature review and method. The code is a first working version of that method, written with AI assistance. Accuracy has not been measured yet, so there are no results to report.

![BMRev method](report/figures/methodology.png)

## Method

1. **Find the person** in the video with YOLOv11-Pose.
2. **Locate 33 body landmarks** with MediaPipe Pose.
3. **Smooth the points** with a One Euro filter and scale them to body size.
4. **Measure joint angles** and compare them with a reference movement.
5. **Give feedback** on the screen, with optional sound.

## Run it on Windows

You need [Python](https://www.python.org/downloads/) 3.10 or newer, a webcam, and internet for the first start.

1. Click **Code**, then **Download ZIP**, and extract the ZIP.
2. Double-click `run.bat`. The first start installs the packages and two models. This is a large download, so it takes a while.
3. Stand about 2 metres from the camera, side on, so your whole body is visible. Then do a squat.

Press **Q** to stop, **C** to save your own correct position, and **R** to start the count again.

To choose another activity, open PowerShell in the folder:

```powershell
.\run.bat --activity sitting --calibrate
.\run.bat --activity standing --sound
.\run.bat --source video.mp4 --save result.mp4
.\run.bat --no-yolo
```

| Activity | What it checks |
| --- | --- |
| `squat` | Counts each squat and judges knee, hip and trunk at the lowest point |
| `sitting` | Trunk, neck and hip while you sit, seen from the side |
| `standing` | Trunk, neck, hip and knee while you stand |

`--calibrate` uses your own correct position as the reference. `--no-yolo` is faster and works when only one person is in view.

On Linux or macOS: `pip install -r requirements.txt`, then `python main.py`.

## How the score works

For each joint, the program takes the difference between your angle and the reference angle. It multiplies each difference by a weight and adds them together: `R = w1*d1 + w2*d2 + ...`, where the weights add up to 1. A small R means you are close to the reference.

The reference angles, weights and limits are in [`bmrev/activities.json`](bmrev/activities.json). They are starting values, not medical advice, and still need testing with real people.

## Files

| File | Job |
| --- | --- |
| `main.py` | Starts the program and reads the options |
| `bmrev/detector.py` | YOLOv11-Pose and MediaPipe Pose |
| `bmrev/filters.py` | One Euro filter |
| `bmrev/features.py` | Body scaling and joint angles |
| `bmrev/evaluator.py` | Reference, score, squat count and calibration |
| `bmrev/screen.py` | Drawing, advice and sound |
| `tests/` | 12 tests that need no camera: `python -m unittest discover tests` |

## Next steps

- Test with the exercise dataset and measure accuracy, precision, recall and F1.
- Set the reference angles from correct recordings.
- Measure speed on different computers.

## Read the report

- [`bmrev-report.pdf`](bmrev-report.pdf) is the finished PDF.
- `report/` has the LaTeX source. Build it with `pdflatex main`, `bibtex main`, then `pdflatex main` twice.

## Credits

- The planned evaluation uses the [Fitness Exercise Pose Classification](https://www.kaggle.com/competitions/fitness-pose-classification/data) dataset by Muhannad Tuameh on Kaggle.
- The 33-landmark picture comes from [a Kaggle notebook by Dilan Arvand](https://www.kaggle.com/code/dilanarvand/pose-detection-using-mediapipe) and shows the MediaPipe Pose (BlazePose) landmarks from Google. It is not our own work.
- The code uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0 licence), [MediaPipe](https://github.com/google-ai-edge/mediapipe) and [OpenCV](https://github.com/opencv/opencv). The models are downloaded from their owners and are not stored here.
- All papers we used are listed in `report/ref.bib`.
