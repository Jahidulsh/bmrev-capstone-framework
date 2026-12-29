# BMRev: Body Movement Recognition and Evaluation

BMRev is designed to judge how well a person performs a movement, using one ordinary camera and no wearable sensors. It compares the person's joint angles with a reference movement and shows feedback on screen, with optional sound.

Capstone project, B.Sc. in Computer Science and Engineering, BUBT, 2026.

**Team of 5:** Md. Monirul Islam, Md. Jahidul Islam Shihab, Abu Siam Murad, Md. Al Nasir Uddin Siam, Yeasir Ibna Hasibur Rahman

> **Status:** this repository has the report, which covers the introduction, literature review and method. The source code and results are not published here yet.

![BMRev method](report/figures/methodology.png)

## Method

1. **Find the person** in the video with YOLOv11-Pose.
2. **Locate 33 body landmarks** with MediaPipe Pose.
3. **Smooth the points** with a One Euro filter and scale them to body size.
4. **Measure joint angles** and compare them with a reference movement.
5. **Give feedback** on the screen, with optional sound.

## Read the report

- [`bmrev-report.pdf`](bmrev-report.pdf) is the finished PDF.
- `report/` has the LaTeX source. Build it with `pdflatex main`, `bibtex main`, then `pdflatex main` twice.

## Credits

- The planned evaluation uses the [Fitness Exercise Pose Classification](https://www.kaggle.com/competitions/fitness-pose-classification/data) dataset by Muhannad Tuameh on Kaggle.
- The 33-landmark picture comes from [a Kaggle notebook by Dilan Arvand](https://www.kaggle.com/code/dilanarvand/pose-detection-using-mediapipe) and shows the MediaPipe Pose (BlazePose) landmarks from Google. It is not our own work.
- All papers we used are listed in `report/ref.bib`.
