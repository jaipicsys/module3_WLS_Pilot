"""Save one frame with every operator ROI and the classes it is trained for.

  python draw_rois.py            -> output/rois_classes.png
"""
import json
import os

import cv2
import numpy as np

VIDEO = "/home/yasmin/EigenState/Excavator/tracking/input/packing.mp4"
OPS_FILE = "operators.json"
OUT = "output/rois_classes.png"
T_SEC = 60                      # which moment of the video to use

CLASSES = {                     # what each operator is trained for
    "OP1": "pick_place",
    "OP2": "(no training data - test only)",
    "OP3": "pick_place + pass_carton",
    "OP4": "pick_place",
    "OP5": "inspect_count",
    "OP6": "make_carton",
    "OP7": "tape_carton",
}
COLORS = [(0, 200, 0), (255, 255, 0), (0, 140, 255), (255, 0, 255), (0, 255, 255), (255, 120, 0), (80, 80, 255)]

ops = json.load(open(OPS_FILE))["operators"]
cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_MSEC, T_SEC * 1000)
ok, frame = cap.read()
if not ok:
    raise SystemExit("Could not read frame")

overlay = frame.copy()
for i, (name, o) in enumerate(ops.items()):
    roi = np.array(o["roi"], np.int32)
    cv2.fillPoly(overlay, [roi], COLORS[i % len(COLORS)])
frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)

for i, (name, o) in enumerate(ops.items()):                 # all outlines first...
    cv2.polylines(frame, [np.array(o["roi"], np.int32)], True, COLORS[i % len(COLORS)], 3)
for i, (name, o) in enumerate(ops.items()):                 # ...then labels on top
    roi = np.array(o["roi"], np.int32)
    col = COLORS[i % len(COLORS)]
    top = roi[roi[:, 1].argmin()]                        # label above the highest corner
    txt = f"{name}: {CLASSES.get(name, '?')}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    x = int(np.clip(top[0] - tw // 2, 5, frame.shape[1] - tw - 5))
    y = int(max(top[1] - 12, th + 8))
    cv2.rectangle(frame, (x - 4, y - th - 6), (x + tw + 4, y + 6), (0, 0, 0), -1)
    cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
cv2.imwrite(OUT, frame)
print("Saved", OUT)