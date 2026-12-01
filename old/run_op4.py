"""Simple: packing detection on OP4 only, same pipeline as the original test.py.

  python run_op4.py
"""
import cv2
import joblib
import numpy as np

from common import Encoder, draw_overlay, make_crop, video_features

VIDEO = "/home/yasmin/EigenState/Excavator/tracking/input/packing.mp4"
MODEL = "/home/yasmin/EigenState/Activity_Identification/models/v1-pack_towels.joblib"
OUT = "/home/yasmin/EigenState/Activity_Identification/output/op4_pack.mkv"
ROI = np.array([[608, 429], [687, 664], [917, 576], [753, 354]], np.int32)   # OP4
THR = 0.5

# 1) probabilities for every 2-s window (one every 0.5 s)
from common import backbone_of
M = joblib.load(MODEL)
clf = M["clf"]
print("model:", MODEL, "| backbone:", backbone_of(M))
times, feats = video_features(VIDEO, Encoder(backbone_of(M)), make_crop(ROI, True))
probs = clf.predict_proba(feats)[:, 1]
print(f"{len(times)} windows, packing in {(probs >= THR).mean():.0%} of them")

# 2) write the video with the ROI and the confidence score
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
n = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = n / fps
    k = int(np.abs(times - t).argmin())
    p = probs[k] if abs(times[k] - t) <= 1.0 else None
    out.write(draw_overlay(frame, p, THR, ROI, "pack_towels"))
    n += 1
    if n % int(fps * 60) == 0:
        print(f"  writing: {t / 60:.0f} min")
out.release()
print("Saved", OUT)