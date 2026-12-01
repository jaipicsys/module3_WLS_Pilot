"""Sequential vs batched processing, first 60 s of the video, in 3 steps:

  1. OP3 alone          -> sequential + batched
  2. OP4 alone          -> sequential + batched
  3. OP3 and OP4 both   -> sequential + batched
  = 6 annotated videos of 60 s, plus a timing table.

SEQUENTIAL: operator after operator; each operator's 60 s is read separately and
            every 2-s clip goes to the GPU on its own (1 clip per call).
BATCHED:    the 60 s is read once; clips of all operators in the run are collected
            and sent to the GPU BATCH at a time (several clips per call).
Same model, crops and windows in both modes, so the labels must be identical;
only the time differs.

  HF_HUB_OFFLINE=1 python compare_seq_batch.py
Outputs in output/seq_vs_batch/:
  <run>_sequential.mkv, <run>_batched.mkv   (run = OP3, OP4, OP3+OP4)
  timing.csv          time, GPU calls, speed and GPU/CPU/RAM use per run and mode
  <run>_probs.csv     probability per window and operator, both modes
"""
import csv
import os
import threading
import time
from collections import deque

import psutil

import cv2
import joblib
import numpy as np
import torch

from common import HOP_SEC, T, WIN_SEC, Encoder, backbone_of, load_operators, make_crop

VIDEO = "/home/yasmin/EigenState/Excavator/tracking/input/packing.mp4"
MODEL = "/home/yasmin/EigenState/Activity_Identification/models/v1-pack_towels.joblib"
OPS_FILE = "operators.json"
RUNS = [["OP3", "OP4"], ["OP4"], ["OP3"]]          # order of the runs (reversed: both first)
MODES = ["batched", "sequential"]                  # order within each run (reversed: batched first)
SECONDS = 60
BATCH = 8
THR = 0.5
OUT_DIR = "output/seq_vs_batch_reversed"

M = joblib.load(MODEL)
clf, CLS = M["clf"], M.get("cls", "pack_towels")
ALL_OPS = load_operators(OPS_FILE)
crops = {op: make_crop(ALL_OPS[op], M.get("mask", True)) for run in RUNS for op in run}
enc = Encoder(backbone_of(M))
gpu = enc.dev == "cuda"
sync = torch.cuda.synchronize if gpu else (lambda: None)
enc([np.zeros((T, 224, 224, 3), np.uint8)])            # warm-up, not timed
sync()

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
N = int(min(SECONDS * fps, cap.get(cv2.CAP_PROP_FRAME_COUNT) or SECONDS * fps))
cap.release()
span = max(T, int(round(WIN_SEC * fps)))
idx = np.linspace(0, span - 1, T).round().astype(int)
hop = max(1, int(round(HOP_SEC * fps)))
video_s = N / fps


class Monitor:
    """Samples GPU and CPU use in the background while one run/mode is processed."""

    def __init__(self, every=0.2):
        self.every, self.proc = every, psutil.Process()
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.nv = None                       # no NVML: GPU utilisation not available

    def _loop(self):
        while not self._stop.is_set():
            self.cpu_proc.append(self.proc.cpu_percent(None))
            self.cpu_sys.append(psutil.cpu_percent(None))
            self.ram.append(self.proc.memory_info().rss / 2**20)
            if self.nv:
                self.gpu.append(self.nv.nvmlDeviceGetUtilizationRates(self.h).gpu)
                self.gmem.append(self.nv.nvmlDeviceGetMemoryInfo(self.h).used / 2**20)
            time.sleep(self.every)

    def __enter__(self):
        self.cpu_proc, self.cpu_sys, self.ram, self.gpu, self.gmem = [], [], [], [], []
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        self.proc.cpu_percent(None); psutil.cpu_percent(None)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set(); self._t.join()
        avg = lambda v: round(float(np.mean(v)), 1) if v else None
        mx = lambda v: round(float(np.max(v)), 1) if v else None
        self.result = {
            "gpu_util_avg_%": avg(self.gpu), "gpu_util_max_%": mx(self.gpu),
            "gpu_mem_peak_mb": mx(self.gmem),
            "torch_vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20) if gpu else None,
            "cpu_process_avg_%": avg(self.cpu_proc), "cpu_system_avg_%": avg(self.cpu_sys),
            "ram_peak_mb": mx(self.ram)}


RES_KEYS = ["gpu_util_avg_%", "gpu_util_max_%", "gpu_mem_peak_mb", "torch_vram_peak_mb",
            "cpu_process_avg_%", "cpu_system_avg_%", "ram_peak_mb"]


def windows(ops):
    """Read the first SECONDS once; yield (read_time, window_time, {op: clip} or None)."""
    cap = cv2.VideoCapture(VIDEO)
    bufs = {op: deque(maxlen=span) for op in ops}
    for n in range(1, N + 1):
        s = time.perf_counter()
        ok, f = cap.read()
        if not ok:
            break
        for op in ops:
            bufs[op].append(crops[op](f))
        r = time.perf_counter() - s
        clips = None
        if n >= span and (n - span) % hop == 0:
            clips = {op: np.stack([bufs[op][i] for i in idx]) for op in ops}
        yield r, (n - span / 2) / fps, clips
    cap.release()


def gpu_call(clip_list):
    s = time.perf_counter()
    X = enc(clip_list)
    sync()
    p = clf.predict_proba(X)[:, 1]
    return p, time.perf_counter() - s


def sequential(ops):
    res, t_read, t_model, calls, times = {op: [] for op in ops}, 0.0, 0.0, 0, []
    start = time.perf_counter()
    for op in ops:                                          # one operator after another
        for r, t, clips in windows([op]):
            t_read += r
            if clips:
                p, m = gpu_call([clips[op]])                # one clip per GPU call
                res[op].append(p[0]); t_model += m; calls += 1
                if op == ops[0]:
                    times.append(t)
    return res, times, dict(total=time.perf_counter() - start, read=t_read, model=t_model, calls=calls)


def batched(ops):
    res, times, pending = {op: [] for op in ops}, [], []
    st = dict(read=0.0, model=0.0, calls=0)

    def flush():
        if pending:
            p, m = gpu_call([c for _, c in pending])        # many clips per GPU call
            for (op, _), v in zip(pending, p):
                res[op].append(v)
            st["model"] += m; st["calls"] += 1
            pending.clear()

    start = time.perf_counter()
    for r, t, clips in windows(ops):                        # video read once for all
        st["read"] += r
        if clips:
            times.append(t)
            pending.extend((op, clips[op]) for op in ops)
            if len(pending) >= BATCH:
                flush()
    flush()
    st["total"] = time.perf_counter() - start
    return res, times, st


def write_video(name, ops, res, times, mode):
    path = os.path.join(OUT_DIR, f"{name}_{mode}.mkv")
    cap = cv2.VideoCapture(VIDEO)
    W, H = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    times = np.array(times)
    for n in range(N):
        ok, f = cap.read()
        if not ok:
            break
        k = int(np.abs(times - n / fps).argmin()) if len(times) else -1
        for op in ops:
            roi = ALL_OPS[op]
            p = res[op][k] if k >= 0 and abs(times[k] - n / fps) <= 1 else None
            on = p is not None and p >= THR
            col = (0, 200, 0) if on else (160, 160, 160)
            cv2.polylines(f, [roi], True, col, 3)
            txt = f"{op}: " + ("--" if p is None else (f"{CLS} {p:.2f}" if on else f"none {p:.2f}"))
            x, y = int(roi[:, 0].min()), int(max(roi[:, 1].min() - 10, 25))
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(f, (x - 3, y - th - 6), (x + tw + 3, y + 5), (0, 0, 0), -1)
            cv2.putText(f, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        cv2.rectangle(f, (10, 10), (520, 50), (0, 0, 0), -1)
        cv2.putText(f, f"{name}  |  {mode.upper()} processing", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        out.write(f)
    out.release()
    print("  saved", path)


os.makedirs(OUT_DIR, exist_ok=True)
summary = []
for ops in RUNS:
    name = "+".join(ops)
    print(f"\n=== {name} (first {video_s:.0f} s) ===")
    done = {}
    for mode in MODES:
        if gpu:
            torch.cuda.empty_cache()                   # release cached GPU memory between modes
        with Monitor() as mon:
            done[mode] = (sequential if mode == "sequential" else batched)(ops)
        done[mode][2].update(mon.result)
        print(f"  ran {mode}")
    rs, ts, ss = done["sequential"]
    rb, tb, sb = done["batched"]
    diff = max(abs(np.array(rs[op]) - np.array(rb[op])).max() for op in ops)
    for mode, st in ((m, done[m][2]) for m in MODES):
        summary.append([name, mode, round(st["total"], 1), round(st["read"], 1), round(st["model"], 1),
                        st["calls"], round(video_s / st["total"], 2)] + [st[k] for k in RES_KEYS])
    print(f"  {'':12s}{'total s':>9s}{'read+crop s':>13s}{'model s':>9s}{'GPU calls':>11s}{'x real time':>13s}")
    for row in summary[-2:]:
        print(f"  {row[1]:12s}{row[2]:9.1f}{row[3]:13.1f}{row[4]:9.1f}{row[5]:11d}{row[6]:13.2f}")
    print(f"  largest probability difference between modes: {diff:.4f}  (should be ~0)")
    with open(os.path.join(OUT_DIR, f"{name}_probs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s"] + [f"{op}_{m}" for op in ops for m in ("sequential", "batched")])
        for k, t in enumerate(tb):
            w.writerow([f"{t:.2f}"] + [f"{d[op][k]:.3f}" for op in ops for d in (rs, rb)])
    for mode in MODES:
        write_video(name, ops, *done[mode][:2], mode)

with open(os.path.join(OUT_DIR, "timing.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "mode", "total_s", "read_crop_s", "model_s", "gpu_calls", "x_real_time"] + RES_KEYS)
    w.writerows(summary)

fmt = lambda v: "-" if v is None else f"{v:g}"
print("\nRESOURCE USE per run and mode (sampled every 0.2 s while processing; video writing not included)")
print(f"  {'run':9s}{'mode':12s}{'GPU avg%':>9s}{'GPU max%':>9s}{'GPU mem MB':>11s}{'VRAM model MB':>14s}"
      f"{'CPU proc%':>10s}{'CPU sys%':>9s}{'RAM MB':>8s}")
for row in summary:
    r = dict(zip(RES_KEYS, row[7:]))
    print(f"  {row[0]:9s}{row[1]:12s}{fmt(r['gpu_util_avg_%']):>9s}{fmt(r['gpu_util_max_%']):>9s}"
          f"{fmt(r['gpu_mem_peak_mb']):>11s}{fmt(r['torch_vram_peak_mb']):>14s}{fmt(r['cpu_process_avg_%']):>10s}"
          f"{fmt(r['cpu_system_avg_%']):>9s}{fmt(r['ram_peak_mb']):>8s}")
print("  GPU mem = whole GPU (incl. other processes); VRAM model = this script's PyTorch peak;"
      f" CPU proc% can exceed 100 (= several of the {psutil.cpu_count()} cores)")
print(f"\nSaved 6 videos, timing.csv and the *_probs.csv files in {OUT_DIR}/")