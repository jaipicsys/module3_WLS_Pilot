"""Run the person model on any video: detect + track every person, follow each
one, and mark when THEY are doing the action (default pick_place).

  YOLO_MODEL=/path/to/your_yolo.pt python run_person.py --video input/caaO2_cut.mkv \
      --model models/person_pick_place.joblib --out output/caaO2_person
  (add --ops operators.json to name people by operator ROI; only for the original camera)

Outputs: <out>.mkv (box + ID + probability per person), <out>_timeline.csv,
<out>_segments.csv (who did the action, when).
"""
import argparse
import csv
import os

import cv2
import joblib
import numpy as np

import person_lib as PL
from common import Encoder, backbone_of, load_operators

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True, help="output prefix, e.g. output/caaO2_person")
ap.add_argument("--ops", help="operators.json: name each person by the ROI they work in")
ap.add_argument("--thr", type=float, default=None)
ap.add_argument("--operators", nargs="+", help="only follow/label people at these operator ROIs (needs --ops)")
ap.add_argument("--hop", type=float, default=0.5, help="seconds between labels per person (1.0 = 2x faster)")
ap.add_argument("--min-height", type=int, default=0, help="ignore people whose box is shorter than this (px)")
a = ap.parse_args()

M = joblib.load(a.model)
CLS, clf, THR = M["cls"], M["clf"], a.thr if a.thr is not None else M.get("thr", 0.5)
PL.EXPAND = M.get("expand", PL.EXPAND)
enc = Encoder(backbone_of(M))
print(f"model: {a.model} | class: {CLS} | detector: {PL.YOLO_MODEL}")

tracks = PL.track_video(a.video)
W, H = PL.frame_size(a.video)
if a.min_height:
    tracks = {f: [(t, b) for t, b in d if b[3] - b[1] >= a.min_height] for f, d in tracks.items()}
print(f"{len({t for d in tracks.values() for t, _ in d})} tracked people")

names = {}
if a.ops:
    OPS = load_operators(a.ops)
    for op, roi in OPS.items():
        for tid, (ov, n) in PL.roi_overlap(tracks, roi, W, H).items():
            if ov >= 0.3 and ov > names.get(tid, ("", 0))[1]:
                names[tid] = (op, ov)
names = {t: v[0] for t, v in names.items()}
KEEP = None
if a.operators:
    if not a.ops:
        raise SystemExit("--operators needs --ops operators.json")
    KEEP = {t for t, op in names.items() if op in a.operators}
    print(f"following {len(KEEP)} track(s) at {', '.join(a.operators)}")

res, buf = {}, []


def flush():
    global buf
    if buf:
        X = enc([w for _, _, w in buf])
        for (t, tid, _), p in zip(buf, clf.predict_proba(X)[:, 1]):
            res.setdefault(tid, []).append((t, p))
        buf = []


for t, tid, w, _ in PL.tube_windows(a.video, tracks, tids=KEEP, hop_sec=a.hop, short_ok=False):
    buf.append((t, tid, w))
    if len(buf) >= 8:
        flush()
    if len(res) and len(buf) == 0 and int(t) % 30 == 0:
        print(f"\r  {t / 60:5.1f} min", end="", flush=True)
flush()
print()
res = {tid: (np.array([x[0] for x in v]), np.array([x[1] for x in v])) for tid, v in res.items()}

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(f"{a.out}_timeline.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "track_id", "operator", f"p_{CLS}", "label"])
    for tid, (ts, ps) in sorted(res.items()):
        for t, p in zip(ts, ps):
            w.writerow([f"{t:.2f}", tid, names.get(tid, ""), f"{p:.3f}", CLS if p >= THR else "-"])
segs = []
for tid, (ts, ps) in res.items():
    on, start = ps >= THR, None
    for t, o in zip(ts, on):
        if o and start is None:
            start = t
        if not o and start is not None:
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
    print(f"  ID {tid:4d} {names.get(tid, ''):5s} {(ps >= THR).sum() * a.hop / 60:5.1f} min of {len(ps) * a.hop / 60:5.1f} min tracked")

cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
out = cv2.VideoWriter(f"{a.out}.mkv", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
n = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    t = n / fps
    for tid, b in tracks.get(n, []):
        if KEEP is not None and tid not in KEEP:
            continue
        p = None
        if tid in res:
            ts, ps = res[tid]
            k = int(np.abs(ts - t).argmin())
            p = ps[k] if abs(ts[k] - t) <= 1.0 else None
        on = p is not None and p >= THR
        col = (0, 220, 0) if on else (170, 170, 170)
        x1, y1, x2, y2 = b.astype(int)
        cv2.rectangle(f, (x1, y1), (x2, y2), col, 3 if on else 1)
        txt = f"ID{tid} {names.get(tid, '')} " + (f"{CLS} {p:.2f}" if on else ("" if p is None else f"{p:.2f}"))
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(f, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, max(y1, th + 8)), (0, 0, 0), -1)
        cv2.putText(f, txt, (x1 + 3, max(y1 - 5, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    out.write(f)
    n += 1
out.release()
print(f"Saved {a.out}.mkv, {a.out}_timeline.csv, {a.out}_segments.csv")