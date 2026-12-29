"""BMRev: body movement recognition and evaluation with one camera.

The files follow the steps in Chapter 3 of the report:
  detector.py   find the person (YOLOv11-Pose) and the 33 landmarks (MediaPipe Pose)
  filters.py    smooth the landmarks (One Euro filter)
  features.py   normalise the body and measure joint angles
  evaluator.py  compare the angles with a reference and decide the state
  screen.py     draw the feedback and play a sound
  pipeline.py   run all steps for each video frame
"""
