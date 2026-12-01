"""Latency, throughput, peak VRAM and compute cost of the full pipeline.

Processes the first --seconds of the video for every enabled operator ROI, exactly
like run_all.py (decode -> crop all ROIs -> VideoMAE features -> classifier), and
times each stage.

  python benchmark.py --model models/v4-kinetics.joblib --seconds 120 --json output/bench_kinetics.json
  python benchmark.py --model models/v4-ssv2.joblib     --seconds 120 --json output/bench_ssv2.json
"""
import argparse
import json
import time
from collections import deque

import cv2
import joblib
import numpy as np
import torch

from common import HOP_SEC, T, WIN_SEC, Encoder, backbone_of, load_operators, make_crop

ap = argparse.ArgumentParser()
ap.add_argument("--video", default="/home/yasmin/EigenState/Excavator/tracking/input/packing.mp4")
ap.add_argument("--ops", default="operators.json")
ap.add_argument("--model", required=True)
ap.add_argument("--seconds", type=float, default=120)
ap.add_argument("--batch", type=int, default=8, help="clips per GPU call (lower if out of memory)")
ap.add_argument("--json")
a = ap.parse_args()

M = joblib.load(a.model)
clf = M["clf"]
OPS = load_operators(a.ops)
crops = {op: make_crop(roi, True) for op, roi in OPS.items()}
enc = Encoder(backbone_of(M))
gpu = enc.dev == "cuda"
if gpu:
    torch.cuda.reset_peak_memory_stats()

# warm-up (first call includes CUDA init)
enc([np.zeros((T, 224, 224, 3), np.uint8)] * 2)
if gpu:
    torch.cuda.synchronize()

cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
span = max(T, int(round(WIN_SEC * fps)))
idx = np.linspace(0, span - 1, T).round().astype(int)
hop = max(1, int(round(HOP_SEC * fps)))
bufs = {op: deque(maxlen=span) for op in OPS}
t_decode = t_crop = t_enc = t_clf = 0.0
pending, n_clips, batch_lat = [], 0, []


def flush():
    global pending, t_enc, t_clf, n_clips
    if not pending:
        return
    s = time.perf_counter()
    X = np.concatenate([enc(pending[i:i + a.batch]) for i in range(0, len(pending), a.batch)])
    if gpu:
        torch.cuda.synchronize()
    e = time.perf_counter()
    clf.predict_proba(X)
    c = time.perf_counter()
    t_enc += e - s
    t_clf += c - e
    batch_lat.append((c - s, len(pending)))
    n_clips += len(pending)
    pending = []


n, wall0 = 0, time.perf_counter()
while n < a.seconds * fps:
    s = time.perf_counter()
    ok, f = cap.read()
    t_decode += time.perf_counter() - s
    if not ok:
        break
    s = time.perf_counter()
    for op in OPS:
        bufs[op].append(crops[op](f))
    t_crop += time.perf_counter() - s
    n += 1
    if n >= span and (n - span) % hop == 0:
        for op in OPS:
            pending.append(np.stack([bufs[op][i] for i in idx]))
        if len(pending) >= a.batch:
            flush()
flush()
wall = time.perf_counter() - wall0
video_s = n / fps

per_clip_ms = 1000 * (t_enc + t_clf) / max(n_clips, 1)
window_ms = 1000 * np.mean([lat / k * len(OPS) for lat, k in batch_lat]) if batch_lat else 0
res = {
    "model": a.model, "backbone": enc.model_id, "device": torch.cuda.get_device_name(0) if gpu else "cpu",
    "operators": len(OPS), "video_seconds": round(video_s, 1), "clips": n_clips,
    "latency_ms_per_clip": round(per_clip_ms, 1),
    "latency_ms_per_window_all_rois": round(window_ms, 1),
    "pipeline_delay_s": round(WIN_SEC / 2 + window_ms / 1000, 2),
    "throughput_clips_per_s": round(n_clips / (t_enc + t_clf), 1),
    "realtime_factor": round(video_s / wall, 2),
    "stage_seconds": {"decode": round(t_decode, 1), "crop": round(t_crop, 1),
                      "videomae": round(t_enc, 1), "classifier": round(t_clf, 2)},
    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20) if gpu else None,
    "model_compute_seconds_per_processed_hour_per_camera": round(t_enc / video_s * 3600, 1),
    "wall_seconds_per_processed_hour_per_camera": round(wall / video_s * 3600, 1),
}
print(json.dumps(res, indent=2))
if a.json:
    json.dump(res, open(a.json, "w"), indent=2)