"""Run the pose-based pick_place model on a video: YOLO11-pose + BoT-SORT track
every person, their keypoint movement is classified every --hop seconds, and the
video shows each person's skeleton, ID and pick_place probability.

  POSE_MODEL=/path/yolo11m-pose.pt python pose/run_pose.py --video packing.mp4 \
      --model models/pose_pick_place.joblib --out output/packing_pose \
      --ops operators.json --operators OP1 OP2 OP3 OP4
Outputs: <out>.mkv, <out>_timeline.csv, <out>_segments.csv
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # project folder: common.py
import argparse
import csv
import os

import cv2
import joblib
import numpy as np

import pose_lib as P
from common import load_operators

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ops", help="operators.json: name people by the ROI they work in")
ap.add_argument("--operators", nargs="+", help="only these operators (needs --ops)")
ap.add_argument("--hop", type=float, default=0.5)
ap.add_argument("--thr", type=float)
a = ap.parse_args()

M = joblib.load(a.model)
clf, CLS = M["clf"], M["cls"]
THR = a.thr if a.thr is not None else M.get("thr", 0.5)
print(f"pose model: {P.POSE_MODEL} | activity model: {a.model} ({CLS}, thr {THR})")

tracks = P.pose_track(a.video)
fps, W, H = P.video_info(a.video)
print(f"{len(tracks)} tracked people")

names = {}
if a.ops:
    best = {}
    for op, roi in load_operators(a.ops).items():
        for tid, (ov, _) in P.roi_overlap(tracks, roi, W, H).items():
            if ov >= 0.3 and ov > best.get(tid, ("", 0))[1]:
                best[tid] = (op, ov)
    names = {t: v[0] for t, v in best.items()}
if a.operators:
    if not a.ops:
        raise SystemExit("--operators needs --ops")
    tracks = {t: v for t, v in tracks.items() if names.get(t) in a.operators}
    print(f"following {len(tracks)} track(s) at {', '.join(a.operators)}")

res = {}
for tid, tr in tracks.items():
    ts, X = [], []
    for t, sl in P.windows(tr, fps, hop_sec=a.hop, short_ok=False):
        ts.append(t); X.append(P.features(tr, sl, fps))
    if X:
        res[tid] = (np.array(ts), clf.predict_proba(np.stack(X))[:, 1])

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(f"{a.out}_timeline.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "track_id", "operator", f"p_{CLS}", "label"])
    for tid, (ts, ps) in sorted(res.items()):
        for t, p in zip(ts, ps):
            w.writerow([f"{t:.2f}", tid, names.get(tid, ""), f"{p:.3f}", CLS if p >= THR else "-"])
segs = []
for tid, (ts, ps) in res.items():
    start = None
    for t, on in zip(ts, ps >= THR):
        if on and start is None:
            start = t
        if not on and start is not None:
            segs.append((tid, start, t)); start = None
    if start is not None:
        segs.append((tid, start, ts[-1]))
with open(f"{a.out}_segments.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["track_id", "operator", "action", "start_s", "end_s", "duration_s"])
    for tid, s, e in sorted(segs, key=lambda x: x[1]):
        w.writerow([tid, names.get(tid, ""), CLS, f"{s:.1f}", f"{e:.1f}", f"{e - s + a.hop:.1f}"])
print(f"\n{CLS} time per person:")
for tid, (ts, ps) in sorted(res.items(), key=lambda kv: -(kv[1][1] >= THR).sum()):
    print(f"  ID {tid:4d} {names.get(tid, ''):5s} {(ps >= THR).sum() * a.hop / 60:5.1f} min of {len(ps) * a.hop / 60:5.1f} min")

by_frame = {}
for tid, tr in tracks.items():
    for i, fr in enumerate(tr["f"]):
        by_frame.setdefault(int(fr), []).append((tid, i))
cap = cv2.VideoCapture(a.video)
out = cv2.VideoWriter(f"{a.out}.mkv", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
n = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    for tid, i in by_frame.get(n, []):
        tr = tracks[tid]
        p = None
        if tid in res:
            ts, ps = res[tid]
            k = int(np.abs(ts - n / fps).argmin())
            p = ps[k] if abs(ts[k] - n / fps) <= 1.0 else None
        on = p is not None and p >= THR
        col = (0, 220, 0) if on else (170, 170, 170)
        P.draw_pose(f, tr["kp"][i], col)
        x1, y1, x2, y2 = tr["box"][i].astype(int)
        cv2.rectangle(f, (x1, y1), (x2, y2), col, 3 if on else 1)
        txt = f"ID{tid} {names.get(tid, '')} " + (f"{CLS} {p:.2f}" if on else ("" if p is None else f"{p:.2f}"))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(f, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, max(y1, th + 8)), (0, 0, 0), -1)
        cv2.putText(f, txt, (x1 + 3, max(y1 - 5, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    out.write(f)
    n += 1
out.release()
print(f"Saved {a.out}.mkv, {a.out}_timeline.csv, {a.out}_segments.csv")
