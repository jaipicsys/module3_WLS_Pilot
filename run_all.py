"""Run several action models on several operators (ROIs) at once.

For every operator and every 2-s window (one every 0.5 s), each model gives a
probability for its action. The operator's action = the model with the highest
probability, if it is >= --thr, otherwise "none".

  python run_all.py --video packing.mp4 --ops operators.json \
      --models models/v2-multi.joblib --vis output/all_ops.mkv --out output/all_ops
(--models also accepts several single-class models, e.g. v1-pack + v1-stack)

Outputs:
  <out>_timeline.csv   one row per window: label + probability per model, per operator
  <out>_segments.csv   operator, action, start_s, end_s, duration_s
  --vis video          every ROI coloured by its current action, with labels
"""
import argparse
import csv
import json
from collections import deque

import cv2
import joblib
import numpy as np

from common import HOP_SEC, T, WIN_SEC, Encoder, make_crop

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--ops", required=True, help="JSON with an 'operators' block (can be nested)")
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--smooth", type=int, default=1,
                help="average probabilities over N windows (e.g. 3) to reduce flicker")
ap.add_argument("--vis", help="output video (.mkv recommended)")
ap.add_argument("--out", default="output/all_ops", help="prefix for CSV outputs")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--operators", nargs="+", help="run only these operators, e.g. --operators OP3 OP4")
ap.add_argument("--only", nargs="+", help="show only these classes, e.g. --only pack_towels")
ap.add_argument("--cache-dir", default="cache_runs",
                help="features per video+ROI are saved here; re-runs with other models/thresholds are fast")
a = ap.parse_args()


# ---- operators - reading the ROI --------------------------------------------------------------
def find_key(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find_key(v, key)
            if r is not None:
                return r
    return None


ops_cfg = find_key(json.load(open(a.ops)), "operators")
if not ops_cfg:
    raise SystemExit(f"No 'operators' block found in {a.ops}")
OPS = {name: np.array(o["roi"], np.int32) for name, o in ops_cfg.items() if o.get("enabled", True)}
if a.operators:
    bad = [o for o in a.operators if o not in OPS]
    if bad:
        raise SystemExit(f"--operators {bad}: not enabled in {a.ops}; available: {list(OPS)}")
    OPS = {o: OPS[o] for o in a.operators}
print("operators:", ", ".join(OPS))

# ---- loading the model -----------------------------------------------------------------
from common import backbone_of
MODELS = []          # (classes it outputs, clf, kind, full class list)
BACKBONES = set()
for p in a.models:
    M = joblib.load(p)
    BACKBONES.add(backbone_of(M))
    if M.get("type") == "multi":
        cls = [c for c in M["classes"] if c != "background"]
        MODELS.append((cls, M["clf"], "multi", M["classes"]))
    else:
        cls = [M.get("cls", "pack_towels")]
        MODELS.append((cls, M["clf"], "binary", None))
    print(f"model: {p}  ->  {', '.join(cls)}")
if len(BACKBONES) > 1:
    raise SystemExit(f"Models use different backbones {BACKBONES}; run them separately.")
BACKBONE = BACKBONES.pop()
print("backbone:", BACKBONE)
ALL_CLASSES = list(dict.fromkeys(c for m in MODELS for c in m[0]))


def class_probs(F):
    """Return array (windows, len(CLASSES)); a class given by several models -> max."""
    out = np.zeros((len(F), len(ALL_CLASSES)))
    for cls, clf, kind, allc in MODELS:
        if kind == "multi":
            full = np.zeros((len(F), len(allc)))
            full[:, clf.classes_] = clf.predict_proba(F)
            for c in cls:
                j = ALL_CLASSES.index(c)
                out[:, j] = np.maximum(out[:, j], full[:, allc.index(c)])
        else:
            j = ALL_CLASSES.index(cls[0])
            out[:, j] = np.maximum(out[:, j], clf.predict_proba(F)[:, 1])
    return out[:, KEEP]


if a.only:
    bad = [c for c in a.only if c not in ALL_CLASSES]
    if bad:
        raise SystemExit(f"--only {bad}: not in the model(s); available: {ALL_CLASSES}")
CLASSES = a.only or ALL_CLASSES
KEEP = [ALL_CLASSES.index(c) for c in CLASSES]
if a.only:
    print("showing only:", ", ".join(CLASSES))
PALETTE = [(0, 200, 0), (0, 140, 255), (255, 120, 0), (200, 0, 200), (0, 220, 220), (120, 120, 255)]
COLOR = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(CLASSES)}
COLOR["none"] = (160, 160, 160)

# ---- pass 1: features for every operator (cached per video + ROI) ----------
import hashlib
import os

st = os.stat(a.video)
vid_key = hashlib.md5((f"{os.path.abspath(a.video)}|{st.st_size}|{st.st_mtime}|{WIN_SEC}|{HOP_SEC}" + ("" if BACKBONE.endswith("videomae-base-finetuned-kinetics") else f"|{BACKBONE}")).encode()).hexdigest()[:10]


def cache_file(roi):
    rk = hashlib.md5(roi.tobytes()).hexdigest()[:8]
    return os.path.join(a.cache_dir, f"{os.path.basename(a.video)}_{vid_key}_{rk}.npz")


feats, times = {}, None
for op, roi in OPS.items():
    cf = cache_file(roi)
    if os.path.exists(cf):
        d = np.load(cf)
        feats[op], times = list(d["x"]), d["t"]
todo = [op for op in OPS if op not in feats]
print("features cached for:", ", ".join(sorted(feats)) or "-", "| computing:", ", ".join(todo) or "-")

cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    raise SystemExit(f"Cannot open {a.video}")
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps

if todo:
    crops = {op: make_crop(OPS[op], True) for op in todo}
    enc = Encoder(BACKBONE)
    span = max(T, int(round(WIN_SEC * fps)))
    idx = np.linspace(0, span - 1, T).round().astype(int)
    hop = max(1, int(round(HOP_SEC * fps)))
    bufs = {op: deque(maxlen=span) for op in todo}
    for op in todo:
        feats[op] = []
    tlist, pending, n = [], [], 0

    def flush():
        global pending
        if pending:
            X = enc([w for _, w in pending])
            for (op, _), x in zip(pending, X):
                feats[op].append(x)
            pending = []

    while True:
        ok, f = cap.read()
        if not ok:
            break
        for op in todo:
            bufs[op].append(crops[op](f))
        n += 1
        if n >= span and (n - span) % hop == 0:
            tlist.append((n - span / 2) / fps)
            for op in todo:
                pending.append((op, np.stack([bufs[op][i] for i in idx])))
            if len(pending) >= a.batch:
                flush()
            if len(tlist) % 40 == 0:
                print(f"\r  features: {tlist[-1] / 60:5.1f} / {dur / 60:.1f} min", end="", flush=True)
    flush()
    print()
    times = np.array(tlist)
    os.makedirs(a.cache_dir, exist_ok=True)
    for op in todo:
        np.savez(cache_file(OPS[op]), t=times, x=np.stack(feats[op]))
cap.release()
if times is None or len(times) == 0:
    raise SystemExit("Video shorter than one window.")

# ---- probabilities -> labels ------------------------------------------------
def smooth(p, k):
    if k <= 1:
        return p
    ker = np.ones(k)
    return np.convolve(p, ker, "same") / np.convolve(np.ones_like(p), ker, "same")


PROB, LABEL = {}, {}
for op in OPS:
    F = np.stack(feats[op])
    P = class_probs(F)
    P = np.stack([smooth(P[:, j], a.smooth) for j in range(P.shape[1])], 1)
    PROB[op] = P
    best = P.argmax(1)
    LABEL[op] = np.where(P.max(1) >= a.thr, np.array(CLASSES)[best], "none")

# ---- CSV outputs ------------------------------------------------------------
import os
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(f"{a.out}_timeline.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["time_s"] + [f"{op}_{c}" for op in OPS for c in ["label"] + CLASSES])
    for k, t in enumerate(times):
        row = [f"{t:.2f}"]
        for op in OPS:
            row += [LABEL[op][k]] + [f"{p:.3f}" for p in PROB[op][k]]
        w.writerow(row)

segs = []
for op in OPS:
    L, start = LABEL[op], 0
    for k in range(1, len(L) + 1):
        if k == len(L) or L[k] != L[start]:
            if L[start] != "none":
                s, e = times[start] - HOP_SEC / 2, times[k - 1] + HOP_SEC / 2
                segs.append((op, L[start], s, e, e - s))
            start = k
with open(f"{a.out}_segments.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["operator", "action", "start_s", "end_s", "duration_s"])
    for op, c, s, e, d in segs:
        w.writerow([op, c, f"{s:.1f}", f"{e:.1f}", f"{d:.1f}"])

print(f"\nTime per action (approx., {len(times)} windows of {HOP_SEC}s):")
print(f"  {'operator':10s}" + "".join(f"{c:>16s}" for c in CLASSES + ["none"]))
for op in OPS:
    cnt = [(LABEL[op] == c).sum() * HOP_SEC / 60 for c in CLASSES + ["none"]]
    print(f"  {op:10s}" + "".join(f"{m:13.1f} min" for m in cnt))
print(f"\nSaved {a.out}_timeline.csv and {a.out}_segments.csv ({len(segs)} segments)")

# ---- pass 2: overlay video ----------------------------------------------------
if a.vis:
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(a.vis, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        k = int(np.clip(round((n / fps - times[0]) / HOP_SEC), 0, len(times) - 1))
        for op, roi in OPS.items():
            lab = LABEL[op][k]
            col = COLOR[lab]
            cv2.polylines(f, [roi], True, col, 3)
            txt = f"{op}: {lab}" + ("" if lab == "none" else f" {PROB[op][k].max():.2f}")
            x, y = int(roi[:, 0].min()), int(max(roi[:, 1].min() - 10, 25))
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(f, (x - 3, y - th - 6), (x + tw + 3, y + 5), (0, 0, 0), -1)
            cv2.putText(f, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        wr.write(f)
        n += 1
        if n % (int(fps) * 30) == 0:
            print(f"\r  writing video: {n / fps / 60:5.1f} / {dur / 60:.1f} min", end="", flush=True)
    wr.release()
    print(f"\nSaved {a.vis}")