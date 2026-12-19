# Computer vision

How a system that understands video usually works, and what I have learned building them.

![3 sports: padel, tennis, football; < 1.5x video length to analyze, was over 4x; 3 safety items: helmet, gloves, vest](metrics.svg)

<sub>* Football proof of concept, in my own tests.</sub>

**My experience:** I built video analysis for padel, tennis and football, and a desktop app that detects missing safety equipment on several cameras in real time. The football one is a proof of concept.

**Stack:** Python, YOLO, OpenCV, PyTorch, PyQt6, React, Next.js

## How it usually fits together

```mermaid
flowchart LR
  V[Video or camera] --> D[Detect objects]
  D --> T[Track them over time]
  T --> M[Map to real positions]
  M --> E[Events and metrics]
  E --> R[Report or alert]
```

## Example

Bounces and shots add up to a map of where a match is played.

![Heat maps of ball bounces on a padel court and a tennis court](heatmaps.png)

## The main pieces
- **Detection:** finds people and objects in each frame. YOLO is a common choice.
- **Tracking:** keeps the same identity for each object from one frame to the next.
- **Homography:** converts positions in the image to positions on a flat surface, such as a court in meters.
- **Events:** rules or models turn movement into something useful, such as a shot or an alert.

## What I have learned
- A good detector is only the start. Most of the work is in what happens between frames.
- Small, fast objects such as a ball need a different approach from people.
- Test with real footage early. Reflections, crowds and camera movement don't show up in clean samples.
- Let people correct the result. It makes an imperfect model useful.
- Check the licenses of models and datasets before building a product on them.

## Common choices

| Task | Question it answers | Example |
|---|---|---|
| Detection | What is in the image, and where? | Find each player |
| Tracking | Is it the same one as before? | Follow a player during a play |
| Segmentation | Which exact pixels belong to it? | Separate a person from the background |
| Pose estimation | Where are the joints? | Study a tennis swing |

## Start a project with this stack

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install ultralytics lap
```

Follow people in a video:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # small model, downloaded the first time

for frame in model.track("match.mp4", classes=[0], stream=True):  # 0 = person
    if frame.boxes.id is None:
        continue
    for track_id, box in zip(frame.boxes.id.int().tolist(), frame.boxes.xyxy.tolist()):
        print(track_id, [round(v) for v in box])
```

Convert a point in the image to meters on a 10 x 20 m court:

```python
import cv2
import numpy as np

# The four corners of the court: first in the image, then in meters
image = np.float32([[400, 200], [880, 200], [1180, 680], [100, 680]])
court = np.float32([[0, 0], [10, 0], [10, 20], [0, 20]])

to_meters = cv2.getPerspectiveTransform(image, court)
feet = np.float32([[[640, 680]]])
print(cv2.perspectiveTransform(feet, to_meters))  # about x = 5, y = 20
```

## Learn more
- [Ultralytics: tracking](https://docs.ultralytics.com/modes/track/)
- [OpenCV: homography](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)

---
These are general notes from my own experience. The projects behind them are private, so there is no client code, data or names here. More about my work: [matias-pozzi.dev](https://matias-pozzi.dev)
