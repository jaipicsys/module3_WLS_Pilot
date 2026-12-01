"""Simplest person-level pick_place check: YOLO finds people, then each person's
last 2 s is classified. No tracking, no ROIs.

Every second (HOP_SEC):
  1. YOLO detects every person on the middle frame of the last 2 s
  2. for each person box: the same area (box x 1.5, square) is cut from the 16
     frames of those 2 s  -> one clip per person
  3. all clips of that moment go to VideoMAE + the pick_place classifier together
  4. the box is drawn green with "pick_place 0.xx" when p >= THR

  HF_HUB_OFFLINE=1 python run_detect_pick.py
Outputs: OUT.mkv (annotated video) and OUT.csv (time, box, probability per person).
"""
import csv
import os
from collections import deque

import cv2
import joblib
import numpy as np

import person_lib as PL
from common import T, WIN_SEC, Encoder, backbone_of

VIDEO = "/home/yasmin/EigenState/Activity_Identification/input/caaO2_cut.mkv"
YOLO_MODEL = "/home/yasmin/EigenState/Activity_Identification/models/yolo11m.pt"
MODEL = "/home/yasmin/EigenState/Activity_Identification/models/person_pick_place.joblib"
OUT = "/home/yasmin/EigenState/Activity_Identification/output/caaO2_detect_pick_yolo11m"
HOP_SEC = 1.0
CONF = 0.3
MIN_HEIGHT = 0          # ignore person boxes shorter than this (px)
THR = None              # None = the model's own threshold
BATCH = 8

from ultralytics import YOLO

M = joblib.load(MODEL)
clf, CLS = M["clf"], M.get("cls", "pick_place")
thr = THR if THR is not None else M.get("thr", 0.5)
PL.EXPAND = M.get("expand", PL.EXPAND)
enc = Encoder(backbone_of(M))
PL.YOLO_MODEL = YOLO_MODEL
det = YOLO(YOLO_MODEL)
person = PL.person_class(det)
print(f"detector: {YOLO_MODEL} (person class {person}) | model: {MODEL} | class: {CLS} | thr {thr}")

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
W, H = int(cap.get(3)), int(cap.get(4))
dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
span = max(T, int(round(WIN_SEC * fps)))
idx = np.linspace(0, span - 1, T).round().astype(int)
hop = max(1, int(round(HOP_SEC * fps)))

buf, n = deque(maxlen=span), 0
results, pending = [], []          # results: (time, box, prob)


def flush():
    global pending
    for i in range(0, len(pending), BATCH):
        chunk = pending[i:i + BATCH]
        p = clf.predict_proba(enc([c for _, _, c in chunk]))[:, 1]
        results.extend((t, b, float(v)) for (t, b, _), v in zip(chunk, p))
    pending = []


while True:
    ok, f = cap.read()
    if not ok:
        break
    buf.append(f)
    n += 1
    if n >= span and (n - span) % hop == 0:
        t = (n - span / 2) / fps
        key = buf[span // 2]                                   # middle frame of the 2 s
        r = det.predict(key, classes=[person], conf=CONF, verbose=False)[0]
        for b in r.boxes.xyxy.cpu().numpy():
            if b[3] - b[1] < MIN_HEIGHT:
                continue
            clip = np.stack([PL._crop(buf[i], b) for i in idx])   # same area, 16 frames
            pending.append((t, b, clip))
        if len(pending) >= BATCH:
            flush()
        if int(t) % 30 == 0:
            print(f"\r  {t / 60:4.1f} / {dur / 60:.1f} min, {len(results)} person-clips", end="", flush=True)
flush()
cap.release()
print(f"\n{len(results)} person-clips classified, {sum(p >= thr for _, _, p in results)} as {CLS}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT + ".csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["time_s", "x1", "y1", "x2", "y2", f"p_{CLS}", "label"])
    for t, b, p in results:
        w.writerow([f"{t:.1f}"] + [int(v) for v in b] + [f"{p:.3f}", CLS if p >= thr else "-"])

by_t = {}
for t, b, p in results:
    by_t.setdefault(round(t, 2), []).append((b, p))
ts = np.array(sorted(by_t))
cap = cv2.VideoCapture(VIDEO)
out = cv2.VideoWriter(OUT + ".mkv", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
k = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    now = k / fps
    if len(ts):
        j = int(np.abs(ts - now).argmin())
        if abs(ts[j] - now) <= HOP_SEC:
            for b, p in by_t[ts[j]]:
                on = p >= thr
                col = (0, 220, 0) if on else (170, 170, 170)
                x1, y1, x2, y2 = b.astype(int)
                cv2.rectangle(f, (x1, y1), (x2, y2), col, 3 if on else 1)
                txt = f"{CLS} {p:.2f}" if on else f"{p:.2f}"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(f, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, max(y1, th + 8)), (0, 0, 0), -1)
                cv2.putText(f, txt, (x1 + 3, max(y1 - 5, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    out.write(f)
    k += 1
out.release()
print(f"Saved {OUT}.mkv and {OUT}.csv")