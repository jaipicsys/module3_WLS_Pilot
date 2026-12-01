"""Run the multi-class person model on a video: track every person, name them by
operator ROI, and label each person's action every --hop seconds.

  export YOLO_MODEL=$PWD/models/welspun_v1.pt YOLO_PERSON_CLASS=0 HF_HUB_OFFLINE=1
  python run_person_multi.py --video .../packing.mp4 --model models/person_multi.joblib \
      --out output/packing_person_multi --ops operators.json --hop 1.0

  ... or with the exported TorchScript model (no sklearn / transformers needed for the classifier):
      --model models/person_multi_full_ts_cuda.pt     (GPU)   |   ..._full_ts_cpu.pt   (CPU)

Outputs: <out>.mkv (box + operator + action per person), <out>_timeline.csv (all class
probabilities per window), <out>_segments.csv (who did what, when), minutes per
operator per action printed at the end.
"""
import argparse
import csv
import os
from collections import defaultdict

import cv2
import joblib
import numpy as np

import person_lib as PL
from common import Encoder, backbone_of, load_operators

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True, help="output prefix, e.g. output/packing_person_multi")
ap.add_argument("--ops", default="operators.json", help="name each person by the ROI they work in")
ap.add_argument("--operators", nargs="+", help="only follow these operators (default: all in operators.json)")
ap.add_argument("--hop", type=float, default=1.0, help="seconds between labels per person")
ap.add_argument("--min-p", type=float, default=0.0, help="show '?' when the top class is below this")
a = ap.parse_args()

if a.model.endswith(".pt"):
    # TorchScript export from export_to_pt.py: VideoMAE + classifier in one file
    import ast
    import torch
    dev = "cpu" if a.model.endswith("_cpu.pt") or not torch.cuda.is_available() else "cuda"
    extra = {"meta.txt": ""}
    full = torch.jit.load(a.model, map_location=dev, _extra_files=extra).eval()
    meta = extra["meta.txt"]
    meta = ast.literal_eval(meta.decode() if isinstance(meta, bytes) else meta)
    CLASSES = list(meta["classes"])
    PL.EXPAND = meta.get("expand", PL.EXPAND)
    MEAN = np.array(meta.get("mean", [0.485, 0.456, 0.406]), np.float32)
    STD = np.array(meta.get("std", [0.229, 0.224, 0.225]), np.float32)

    def predict(windows):
        x = np.stack(windows)[..., ::-1].astype(np.float32) / 255.0            # BGR -> RGB, 0..1
        x = torch.from_numpy((x - MEAN) / STD).permute(0, 1, 4, 2, 3).contiguous().to(dev)  # B,16,3,224,224
        with torch.no_grad():
            return full(x).float().cpu().numpy()
    print(f"TorchScript model on {dev}")
else:
    M = joblib.load(a.model)
    if M.get("type") != "person_multi":
        raise SystemExit(f"{a.model} is not a multi-class person model (use run_person.py for it)")
    CLASSES, clf = M["classes"], M["clf"]
    PL.EXPAND = M.get("expand", PL.EXPAND)
    enc = Encoder(backbone_of(M))

    def predict(windows):
        return clf.predict_proba(enc(windows))
IDLE = "background"
print(f"model: {a.model} | classes: {', '.join(CLASSES)} | detector: {PL.YOLO_MODEL}")

tracks = PL.track_video(a.video)
W, H = PL.frame_size(a.video)
print(f"{len({t for d in tracks.values() for t, _ in d})} tracked people")

OPS = load_operators(a.ops)
names = {}
for op, roi in OPS.items():
    for tid, (ov, n) in PL.roi_overlap(tracks, roi, W, H).items():
        if ov >= 0.3 and ov > names.get(tid, ("", 0))[1]:
            names[tid] = (op, ov)
names = {t: v[0] for t, v in names.items()}
wanted = a.operators or list(OPS)
KEEP = {t for t, op in names.items() if op in wanted}
print(f"following {len(KEEP)} track(s) at {', '.join(wanted)}")

res, buf = {}, []


def flush():
    global buf
    if buf:
        P = predict([w for _, _, w in buf])
        for (t, tid, _), p in zip(buf, P):
            res.setdefault(tid, []).append((t, p))
        buf = []


for t, tid, w, _ in PL.tube_windows(a.video, tracks, tids=KEEP, hop_sec=a.hop, short_ok=False):
    buf.append((t, tid, w))
    if len(buf) >= 8:
        flush()
        print(f"\r  {t / 60:5.1f} min", end="", flush=True)
flush()
print()
res = {tid: (np.array([x[0] for x in v]), np.array([x[1] for x in v])) for tid, v in res.items()}


def label_of(p):
    k = int(p.argmax())
    return CLASSES[k] if p[k] >= a.min_p else "?"


os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(f"{a.out}_timeline.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "track_id", "operator", "label"] + [f"p_{c}" for c in CLASSES])
    for tid, (ts, ps) in sorted(res.items()):
        for t, p in zip(ts, ps):
            w.writerow([f"{t:.2f}", tid, names.get(tid, ""), label_of(p)] + [f"{v:.3f}" for v in p])

segs, minutes = [], defaultdict(lambda: defaultdict(float))
for tid, (ts, ps) in res.items():
    labs = [label_of(p) for p in ps]
    op = names.get(tid, "")
    for l in labs:
        minutes[op][l] += a.hop / 60
    start = 0
    for i in range(1, len(labs) + 1):
        if i == len(labs) or labs[i] != labs[start]:
            if labs[start] not in (IDLE, "?"):
                segs.append((tid, op, labs[start], ts[start], ts[i - 1] + a.hop))
            start = i
with open(f"{a.out}_segments.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["track_id", "operator", "action", "start_s", "end_s", "duration_s"])
    for tid, op, l, s, e in sorted(segs, key=lambda x: x[3]):
        w.writerow([tid, op, l, f"{s:.1f}", f"{e:.1f}", f"{e - s:.1f}"])

print("\nminutes per operator:")
cols = CLASSES + (["?"] if a.min_p > 0 else [])
print(f"  {'op':5s} " + " ".join(f"{c[:12]:>12s}" for c in cols))
for op in sorted(minutes):
    print(f"  {op:5s} " + " ".join(f"{minutes[op].get(c, 0):12.1f}" for c in cols))

PALETTE = [(0, 220, 0), (0, 165, 255), (255, 120, 0), (255, 0, 255), (0, 255, 255), (60, 60, 255), (200, 200, 0)]
COLOR = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate([c for c in CLASSES if c != IDLE])}
COLOR[IDLE], COLOR["?"] = (170, 170, 170), (120, 120, 120)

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
        if tid not in KEEP:
            continue
        lab, pk = None, None
        if tid in res:
            ts, ps = res[tid]
            k = int(np.abs(ts - t).argmin())
            if abs(ts[k] - t) <= 1.0:
                lab, pk = label_of(ps[k]), float(ps[k].max())
        col = COLOR.get(lab, (170, 170, 170))
        active = lab not in (None, IDLE, "?")
        x1, y1, x2, y2 = b.astype(int)
        cv2.rectangle(f, (x1, y1), (x2, y2), col, 3 if active else 1)
        txt = f"{names.get(tid, '')} " + ("" if lab is None else f"{'idle' if lab == IDLE else lab} {pk:.2f}")
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(f, (x1, max(y1 - th - 8, 0)), (x1 + tw + 6, max(y1, th + 8)), (0, 0, 0), -1)
        cv2.putText(f, txt, (x1 + 3, max(y1 - 5, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    out.write(f)
    n += 1
    if n % 500 == 0:
        print(f"\r  writing video {t / 60:5.1f} min", end="", flush=True)
out.release()
print(f"\nSaved {a.out}.mkv, {a.out}_timeline.csv, {a.out}_segments.csv")