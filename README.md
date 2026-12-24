# BMRev: Body Movement Recognition and Evaluation Framework

Final-year B.Sc. in CSE Capstone Project at **Bangladesh University of Business and Technology (BUBT)**.

## Overview
**BMRev** is a single-camera computer vision framework for real-time human movement recognition and posture evaluation—eliminating the need for wearable sensors or expensive motion-capture rigs.

## Pipeline Architecture
1. **Subject Localization:** Uses **YOLOv11-Pose** via OpenCV to detect and isolate the subject in real-time RGB video.
2. **33-Landmark Pose Representation:** Extracts full-body skeletal coordinates with **MediaPipe Pose**.
3. **Temporal Filtering & Normalization:** Smooths jitter and normalizes coordinates for camera distance and body proportions.
4. **Joint-Angle & Deviation Analysis:** Computes joint angles and activity-weighted movement states against predefined or personalized reference profiles.
5. **Real-Time Feedback:** Delivers instant visual posture overlays with optional audio coaching cues.

## Repository Contents
- `report/` — LaTeX capstone thesis source (`main.tex`, Chapters 1–3, Literature Review, Bibliography, and architecture figures).

## Team (BUBT CSE)
- Md. Jahidul Islam Shihab
- Md. Monirul Islam
- Abu Siam Murad
- Md. Al Nasir Uddin Siam
- Yeasir Ibna Hasibur Rahman
