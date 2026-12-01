"""Inference metrics for THREE cameras processed together with batching.

The same video is opened three times and treated as three cameras:
  Cam 1 -> follows OP1, OP2, OP3, OP4
  Cam 2 -> follows OP5, OP6, OP7
  Cam 3 -> follows OP1, OP2, OP3, OP4 (same as Cam 1, as an extra load)
Each step reads one frame from each camera and then:
  - YOLO detects people on ALL camera frames in ONE batched GPU call
  - each camera keeps its OWN BoT-SORT tracker (IDs never mix between cameras)
  - every HOP_SEC, the person windows from ALL cameras go to VideoMAE together in batches
One model (person_multi.joblib, all classes) is used for all cameras.

No arguments: edit the constants below, then
  cd ~/EigenState/Activity_Identification && python inference_metrics_3cam.py
Needs inference_metrics.py in the same folder (reuses its monitor and helpers).
Run it with NOTHING else on the GPU.

Per-camera GPU / CPU / RAM: all cameras run in ONE process and share the same GPU calls,
so these are SPLIT by the work each camera caused (measured per camera):
  GPU util + GPU memory above the models -> its half of the batched YOLO + its VideoMAE windows
  model weights (GPU and RAM)            -> half each
  CPU                                    -> its own decode + tracking + naming + crop time
  RAM above the models                   -> by the size of its person-crop buffers
The "All cams" column is the measured total of THIS program only (NVML per-process GPU
utilisation and memory, psutil process CPU and RAM); whole-machine numbers are in the _full csv.

Saves output/inference_metrics_3cam.csv (the required metrics: Cam 1 | Cam 2 | Cam 3 | All cams)
and output/inference_metrics_3cam_full.csv (all details).
"""
import os

PROJECT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_MODEL", os.path.join(PROJECT, "models/welspun_v1.pt"))
os.environ.setdefault("YOLO_PERSON_CLASS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# ----------------------------------------------------------------- settings --
VIDEO = "/home/yasmin/EigenState/Excavator/tracking/input/packing.mp4"
CAMS = [
    {"name": "Cam 1", "video": VIDEO, "operators": ["OP1", "OP2", "OP3", "OP4"]},
    {"name": "Cam 2", "video": VIDEO, "operators": ["OP5", "OP6", "OP7"]},
    {"name": "Cam 3", "video": VIDEO, "operators": ["OP1", "OP2", "OP3", "OP4"]},
]
MODEL = "models/person_multi.joblib"
OPS_FILE = "operators.json"
SECONDS = 120          # how much video per camera
HOP_SEC = 1.0          # a decision per person every HOP_SEC
BATCH = 16             # VideoMAE windows per GPU call (all cameras mixed)
OUT_CSV = "output/inference_metrics_3cam.csv"
# ------------------------------------------------------------------------------

import csv
import time
from collections import deque

import cv2
import joblib
import numpy as np
import psutil
import torch

import person_lib as PL
from common import T, WIN_SEC, Encoder, backbone_of, load_operators
from inference_metrics import Monitor, proc_cpu_text, proc_gpu_text, roi_masks, share_in, video_info, warn_others


def make_tracker():
    """A fresh BoT-SORT (or ByteTrack) tracker from the same yaml that model.track() uses."""
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    try:
        from ultralytics.utils import YAML
        cfg = YAML.load(check_yaml(PL.TRACKER))
    except ImportError:                                   # older ultralytics
        from ultralytics.utils import yaml_load
        cfg = yaml_load(check_yaml(PL.TRACKER))
    cfg = IterableSimpleNamespace(**cfg)
    cls = TRACKER_MAP[cfg.tracker_type]
    try:
        return cls(args=cfg, frame_rate=30)
    except TypeError:
        return cls(args=cfg)


class Cam:
    def __init__(self, c, OPS, fps):
        self.name, self.ops = c["name"], c["operators"]
        self.cap = cv2.VideoCapture(c["video"])
        self.info = video_info(c["video"])
        self.masks = roi_masks({k: v for k, v in OPS.items() if k in self.ops}, self.info["w"], self.info["h"])
        self.tracker = make_tracker()
        self.ov_sum, self.ov_n, self.state = {}, {}, {}
        self.gaps, self.last_ts, self.n, self.windows, self.labels = 0, None, 0, 0, {}
        self.t = {"decode": [], "track": [], "name_crop": []}
        self.gpu_ms = 0.0          # GPU work caused by this camera (its half of YOLO + its VideoMAE windows)
        self.cpu_ms = 0.0          # CPU work done only for this camera (decode, tracking, naming, crops)
        self.buf_peak = 0          # bytes held in this camera's person-crop buffers (peak)
        self.span = max(T, int(round(WIN_SEC * fps)))
        self.fps = fps

    def read(self):
        t0 = time.perf_counter()
        ok, f = self.cap.read()
        if ok:
            ts = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            if self.last_ts is not None and ts - self.last_ts > 1.5 * 1000 / self.fps:
                self.gaps += int(round((ts - self.last_ts) * self.fps / 1000)) - 1
            self.last_ts = ts
        self.t["decode"].append((time.perf_counter() - t0) * 1000)
        return f if ok else None

    def update(self, f, result):
        t0 = time.perf_counter()
        tr = self.tracker.update(result.boxes.cpu().numpy(), f)
        dets = [(int(r[4]), r[:4].astype(np.float32)) for r in tr] if len(tr) else []
        t1 = time.perf_counter()
        present = {}
        for tid, b in dets:                                   # name by ROI (running mean overlap)
            for op, m in self.masks.items():
                self.ov_sum[(tid, op)] = self.ov_sum.get((tid, op), 0.0) + share_in(m, b)
            self.ov_n[tid] = self.ov_n.get(tid, 0) + 1
            best = max(self.masks, key=lambda op: self.ov_sum[(tid, op)])
            if self.ov_sum[(tid, best)] / self.ov_n[tid] >= 0.3:
                present[tid] = b
        for tid, b in present.items():
            s = self.state.setdefault(tid, {"box": b, "buf": deque(maxlen=self.span),
                                            "seen": deque(maxlen=self.span), "last": self.n})
            s["box"], s["last"] = PL.SMOOTH * s["box"] + (1 - PL.SMOOTH) * b, self.n
        for tid in list(self.state):
            s = self.state[tid]
            if self.n - s["last"] > PL.MAX_GAP_S * self.fps:
                del self.state[tid]
                continue
            s["buf"].append(PL._crop(f, s["box"]))
            s["seen"].append(tid in present)
        self.n += 1
        self.buf_peak = max(self.buf_peak, sum(len(s["buf"]) for s in self.state.values()) * PL.SIZE * PL.SIZE * 3)
        self.t["track"].append((t1 - t0) * 1000)
        self.t["name_crop"].append((time.perf_counter() - t1) * 1000)

    def ready(self, idx):
        return [(self, tid, np.stack([s["buf"][i] for i in idx])) for tid, s in self.state.items()
                if len(s["buf"]) == self.span and sum(s["seen"]) >= PL.MIN_SEEN * self.span]


def main():
    from ultralytics import YOLO
    os.chdir(PROJECT)
    OPS = load_operators(OPS_FILE)
    M = joblib.load(MODEL)
    clf, classes = M["clf"], M.get("classes", ["other", M.get("cls", "?")])
    PL.EXPAND = M.get("expand", PL.EXPAND)

    t_load = time.perf_counter()
    yolo = YOLO(PL.YOLO_MODEL)
    person = PL.person_class(yolo)
    enc = Encoder(backbone_of(M))
    load_s = time.perf_counter() - t_load
    proc = psutil.Process()

    fps = cv2.VideoCapture(CAMS[0]["video"]).get(cv2.CAP_PROP_FPS) or 25.0
    cams = [Cam(c, OPS, fps) for c in CAMS]
    for c in cams:
        print(f"{c.name}: {c.info['w']}x{c.info['h']} @ {c.info['fps']:.2f} fps | {', '.join(c.ops)}")

    f0 = [c.cap.read()[1] for c in cams]                      # warm-up (not timed)
    yolo.predict(f0, classes=[person], verbose=False)
    enc([np.zeros((T, PL.SIZE, PL.SIZE, 3), np.uint8)])
    for c in cams:
        c.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    gpu_base = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0   # model weights
    ram_base = proc.memory_info().rss / 1e9                                                # libs + models

    span = cams[0].span
    idx = np.linspace(0, span - 1, T).round().astype(int)
    hop = max(1, int(round(HOP_SEC * fps)))
    n_max = int(SECONDS * fps)
    step_ms, det_ms, vmae_ms, clf_ms, decision_ms = [], [], [], [], []
    det_batch = []

    with Monitor() as mon:
        t_start = time.perf_counter()
        n = 0
        while n < n_max:
            t0 = time.perf_counter()
            frames = [c.read() for c in cams]
            if any(f is None for f in frames):
                break
            t1 = time.perf_counter()
            results = yolo.predict(frames, classes=[person], conf=0.3, verbose=False)   # ONE batched call
            t2 = time.perf_counter()
            det_batch.append(len(frames))
            for c, f, r in zip(cams, frames, results):
                c.update(f, r)
            n += 1
            tv = tc = 0.0
            if n >= span and (n - span) % hop == 0:
                ready = [w for c in cams for w in c.ready(idx)]
                for i in range(0, len(ready), BATCH):
                    chunk = ready[i:i + BATCH]
                    a = time.perf_counter()
                    X = enc([w for _, _, w in chunk])
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    b = time.perf_counter()
                    P = clf.predict_proba(X)
                    tv, tc = tv + b - a, tc + time.perf_counter() - b
                    for c in cams:
                        c.gpu_ms += (b - a) * 1000 * sum(1 for x in chunk if x[0] is c) / len(chunk)
                    for (c, _, _), p in zip(chunk, P):
                        lab = classes[int(p.argmax())]
                        c.labels[lab] = c.labels.get(lab, 0) + 1
                        c.windows += 1
                if ready:
                    decision_ms.append((tv + tc) * 1000)
            t3 = time.perf_counter()
            step_ms.append((t3 - t0) * 1000)
            det_ms.append((t2 - t1) * 1000)
            for c in cams:
                c.gpu_ms += (t2 - t1) * 1000 / len(cams)
            vmae_ms.append(tv * 1000)
            clf_ms.append(tc * 1000)
            if n % int(fps * 10) == 0:
                print(f"\r  {n / fps:5.0f}/{SECONDS} s", end="", flush=True)
        wall = time.perf_counter() - t_start
    print()
    for c in cams:
        c.cap.release()

    # ------------------------------------------------------------- results --
    st = np.array(step_ms)
    proc_fps = n / wall                       # frames per second PER camera (all advance together)
    drop = max(0, round(n * (1 - proc_fps / fps)))
    gpu_u = mon.stat("gpu")
    cores = np.array([r["cpu_core"] for r in mon.s]) if mon.s else np.zeros((1, psutil.cpu_count()))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    sms = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 0
    n_windows = sum(c.windows for c in cams)
    # ---- split the shared GPU / CPU / RAM between cameras by the work each one caused ----
    for c in cams:
        c.cpu_ms = sum(sum(v) for v in c.t.values())
    gpu_tot = sum(c.gpu_ms for c in cams) or 1.0
    cpu_tot = sum(c.cpu_ms for c in cams) or 1.0
    gpu_peak = torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.0
    proc_cpu = mon.stat("cpu_proc")[0]                    # % of one core, whole process
    ram_peak = mon.stat("ram_proc")[1]
    buf_tot = sum(c.buf_peak for c in cams) / 1e9 or 1e-9
    threads = psutil.cpu_count()
    for c in cams:
        c.g_share = c.gpu_ms / gpu_tot
        c.c_share = c.cpu_ms / cpu_tot

    def per_cam(c):
        return {
            "m1": f"{os.path.basename(PL.YOLO_MODEL)} (YOLO person detector) + BoT-SORT tracker",
            "m2": f"VideoMAE-Base, {backbone_of(M).split('finetuned-')[-1]} (frozen feature extractor)",
            "m3": f"Logistic Regression, {len(classes)} classes ({', '.join(classes)})",
            "ops": ", ".join(c.ops),
            "fps": f"{c.info['fps']:.0f} source / {proc_fps:.1f} processed",
            "drop": f"{drop / max(n, 1) * 100:.0f}% ({drop} of {n})",
            "res": f"{c.info['w']}x{c.info['h']}",
            "br": f"{c.info['bitrate_kbps']:.0f} kbps",
            "lat": f"{st.mean():.0f} ms (own work {(c.cpu_ms + c.gpu_ms) / max(n, 1):.0f} ms)",
            "gcore": f"{gpu_name} ({sms} SMs, ~{mon.stat('sm_clock')[0] / 1000:.2f} GHz)",
            "gutil": f"{proc_gpu_text(mon, c.g_share)} ({c.g_share * 100:.0f}% of this program's GPU work)",
            "gmem": (f"{gpu_base / len(cams) + max(gpu_peak - gpu_base, 0) * c.g_share:.1f} GB "
                     f"(half of models {gpu_base / len(cams):.1f} + own {max(gpu_peak - gpu_base, 0) * c.g_share:.1f})"),
            "cutil": proc_cpu_text(mon, c.c_share),
            "ccore": f"{psutil.cpu_count(logical=False)} cores / {threads} threads, uses {proc_cpu * c.c_share / 100:.2f} cores",
            "ram": (f"{ram_base / len(cams) + max(ram_peak - ram_base, 0) * c.buf_peak / 1e9 / buf_tot:.2f} GB "
                    f"(this camera's share of the process)"),
            "people": f"{c.windows / max(len(decision_ms), 1):.1f}",
            "labels": ", ".join(f"{k} {v}" for k, v in sorted(c.labels.items())),
        }

    S = [per_cam(c) for c in cams]
    both = {
        "m1": f"1 detector, batched over {len(cams)} frames per step; 1 tracker per camera",
        "m2": f"1 VideoMAE, windows of all cameras batched (up to {BATCH})",
        "m3": "1 classifier for all cameras",
        "ops": ", ".join(o for c in cams for o in c.ops),
        "fps": f"{proc_fps * len(cams):.1f} frames/s total ({len(cams)} x {proc_fps:.1f}); "
               f"{'real-time OK' if proc_fps >= fps else f'{proc_fps / fps:.2f}x real time'}",
        "drop": f"{drop * len(cams)} of {n * len(cams)} ({drop / max(n, 1) * 100:.0f}%)",
        "res": f"{len(cams)} x " + S[0]["res"],
        "br": f"{sum(c.info['bitrate_kbps'] for c in cams):.0f} kbps total",
        "gcore": f"{gpu_name} ({sms} SMs, ~{mon.stat('sm_clock')[0] / 1000:.2f} GHz)",
        "gutil": proc_gpu_text(mon),
        "gmem": f"{mon.stat('gpu_mem_proc')[1]:.1f} GB",
        "cutil": proc_cpu_text(mon),
        "ccore": f"{psutil.cpu_count(logical=False)} cores / {threads} threads, uses {proc_cpu / 100:.2f} cores",
        "ram": f"{ram_peak:.2f} GB",
        "lat": f"{st.mean():.0f} ms per step ({len(cams)} frames) = {st.mean() / len(cams):.0f} ms per frame",
        "people": f"{n_windows / max(len(decision_ms), 1):.1f}",
        "labels": "",
    }

    layout = [("Models used", "1.", "m1"), ("", "2.", "m2"), ("", "3.", "m3"),
              ("Operators followed", "", "ops"),
              ("Camera / video", "", None), ("", "FPS", "fps"), ("", "Dropped frames", "drop"),
              ("", "Resolution", "res"), ("", "Bitrate", "br"), ("", "", None),
              ("GPU", "", None), ("", "GPU core", "gcore"), ("", "GPU utilisation", "gutil"),
              ("", "GPU memory used", "gmem"), ("", "", None),
              ("CPU", "", None), ("", "CPU utilisation", "cutil"), ("", "CPU / core", "ccore"), ("", "", None),
              ("RAM", "", None), ("", "System RAM used", "ram"), ("", "", None),
              ("Latency", "", None), ("", "Latency processing / frame", "lat")]
    cols = S + [both]
    heads = [c.name + " (" + ", ".join(c.ops) + ")" for c in cams] + ["All cams (batched)"]
    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Inference metrics", ""] + heads)
        for a, b, k in layout:
            w.writerow([a, b] + [x.get(k, "") if k else "" for x in cols])

    full = OUT_CSV.replace(".csv", "_full.csv")
    det = np.array(det_ms)
    extra = [
        ("Video processed (s)", [f"{n / fps:.0f}"] * len(cols)),
        ("Latency per step: mean / p50 / p95 / max (ms)",
         [""] * len(cams) + [f"{st.mean():.1f} / {np.percentile(st, 50):.1f} / {np.percentile(st, 95):.1f} / {st.max():.1f}"]),
        ("Breakdown per step (mean ms)",
         [f"decode {np.mean(c.t['decode']):.1f} | track {np.mean(c.t['track']):.1f} | name+crop {np.mean(c.t['name_crop']):.1f}"
          for c in cams]
         + [f"YOLO batched ({len(cams)} frames) {det.mean():.1f} | VideoMAE {np.mean(vmae_ms):.1f} | classifier {np.mean(clf_ms):.2f}"]),
        ("Latency per decision (VideoMAE + classifier, all cams)",
         [""] * len(cams) + [f"mean {np.mean(decision_ms):.0f} ms, p95 {np.percentile(decision_ms, 95):.0f} ms" if decision_ms else "-"]),
        ("People per decision", [x["people"] for x in cols]),
        ("Labels predicted", [x["labels"] for x in cols]),
        ("Dropped frames in source stream", [str(c.gaps) for c in cams] + [str(sum(c.gaps for c in cams))]),
        ("GPU memory (device avg / peak, torch peak)",
         [""] * len(cams) + [f"{mon.stat('gpu_mem')[0]:.2f} / {mon.stat('gpu_mem')[1]:.2f} GB, torch "
                             f"{torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0:.2f} GB"]),
        ("Whole GPU utilisation (all programs)", [""] * len(cams) + [f"avg {gpu_u[0]:.0f}% / peak {gpu_u[1]:.0f}%"]),
        ("Whole CPU utilisation (all programs)", [""] * len(cams) + [f"avg {cores.mean():.0f}% / peak {cores.mean(1).max():.0f}%"]),
        ("Whole system RAM used (all programs)", [""] * len(cams) + [f"{mon.stat('ram_sys')[1]:.1f} GB of {psutil.virtual_memory().total / 1e9:.1f} GB"]),
        ("CPU this process (100% = 1 core)", [""] * len(cams) + [f"avg {mon.stat('cpu_proc')[0]:.0f}%"]),
        ("RAM this process peak", [""] * len(cams) + [f"{mon.stat('ram_proc')[1]:.2f} GB"]),
        ("Model load time (s)", [""] * len(cams) + [f"{load_s:.1f}"]),
    ]
    with open(full, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Inference metrics", ""] + heads)
        for a, b, k in layout:
            if k:
                w.writerow([a, b] + [x.get(k, "") for x in cols])
        for k, vals in extra:
            w.writerow([k, ""] + vals)

    print()
    for a, b, k in layout:
        if k:
            print(f"{a:18s} {b:28s} " + " | ".join(x.get(k, "") for x in cols))
    for k, vals in extra:
        print(f"{k:47s} " + " | ".join(vals))
    warn_others(mon)
    print(f"\nSaved {OUT_CSV} and {full}")


if __name__ == "__main__":
    main()