"""Inference metrics: 1 operator / 1 class  vs  all operators / all classes.

Runs the person pipeline LIVE (frame by frame, like a camera stream - no cached tracks),
on the first SECONDS of the video, once per config, and measures:
  models used | video FPS, dropped frames, resolution, bitrate |
  GPU name/cores/clock, utilisation, memory | CPU utilisation, per core |
  system RAM | latency per frame (+ breakdown) and per decision.

No arguments: edit the constants below, then
  cd ~/EigenState/Activity_Identification && python inference_metrics.py
GPU utilisation, GPU memory, CPU and RAM in the table are for THIS program only
(NVML per-process + psutil); other jobs still slow it down, so prefer an idle GPU.

Saves output/inference_metrics.csv (the required metrics only, one column per config)
and output/inference_metrics_full.csv (all details).
"""
import os

PROJECT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_MODEL", os.path.join(PROJECT, "models/welspun_v1.pt"))
os.environ.setdefault("YOLO_PERSON_CLASS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# ----------------------------------------------------------------- settings --
VIDEO = "/home/yasmin/EigenState/Excavator/tracking/input/packing.mp4"
OPS_FILE = "operators.json"
SECONDS = 120          # how much of the video to process per config
HOP_SEC = 1.0          # a decision per person every HOP_SEC (same as the full-video runs)
BATCH = 8              # VideoMAE windows per GPU call
OUT_CSV = "output/inference_metrics.csv"
CONFIGS = [
    {"name": "1 operator / 1 class", "model": "models/person_pick_place_op1-4_op2.joblib", "operators": ["OP1"]},
    {"name": "all operators / all classes", "model": "models/person_multi.joblib", "operators": None},  # None = all 7
]
# ------------------------------------------------------------------------------

import csv
import json
import subprocess
import threading
import time
from collections import deque

import cv2
import joblib
import numpy as np
import psutil
import torch

import person_lib as PL
from common import T, WIN_SEC, Encoder, backbone_of, load_operators

try:
    import pynvml
    pynvml.nvmlInit()
    NV = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception as e:  # noqa
    print("pynvml not available, GPU utilisation will be empty:", e)
    NV = None


class Monitor:
    """Samples GPU / CPU / RAM every 0.2 s in a background thread."""

    def __init__(self, every=0.2):
        self.every, self.s, self._stop = every, [], threading.Event()
        self.proc = psutil.Process()
        self.pid = os.getpid()
        self.last_ts = 0            # NVML per-process utilisation: samples newer than this
        self.others = set()         # other processes seen on the GPU during the run

    def _run(self):
        psutil.cpu_percent(percpu=True)
        self.proc.cpu_percent()
        while not self._stop.is_set():
            time.sleep(self.every)
            r = {"cpu_core": psutil.cpu_percent(percpu=True), "cpu_proc": self.proc.cpu_percent(),
                 "ram_sys": psutil.virtual_memory().used / 1e9, "ram_proc": self.proc.memory_info().rss / 1e9}
            if NV:
                u = pynvml.nvmlDeviceGetUtilizationRates(NV)
                r.update(gpu=u.gpu, gpu_mem=pynvml.nvmlDeviceGetMemoryInfo(NV).used / 1e9,
                         sm_clock=pynvml.nvmlDeviceGetClockInfo(NV, pynvml.NVML_CLOCK_SM))
                try:
                    procs = pynvml.nvmlDeviceGetComputeRunningProcesses(NV)
                    me = [p for p in procs if p.pid == self.pid]
                    r["gpu_mem_proc"] = (me[0].usedGpuMemory or 0) / 1e9 if me else 0.0
                    self.others |= {p.pid for p in procs if p.pid != self.pid}
                except Exception:  # noqa
                    pass
                try:                # GPU (SM) utilisation of THIS process only
                    smp = pynvml.nvmlDeviceGetProcessUtilization(NV, self.last_ts)
                    mine = [x.smUtil for x in smp if x.pid == self.pid]
                    r["gpu_proc"] = float(np.mean(mine)) if mine else 0.0
                    if smp:
                        self.last_ts = max(x.timeStamp for x in smp)
                except pynvml.NVMLError_NotFound:
                    r["gpu_proc"] = 0.0          # no GPU work from anyone in this interval
                except Exception:  # noqa        (not supported on this GPU/driver)
                    pass
            self.s.append(r)

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()

    def stat(self, k):
        v = [r[k] for r in self.s if k in r]
        return (float(np.mean(v)), float(np.max(v))) if v else (float("nan"), float("nan"))


def proc_gpu_text(mon, share=1.0):
    """GPU utilisation of THIS program only (NVML per-process SM utilisation)."""
    g = mon.stat("gpu_proc")
    if np.isnan(g[0]):
        return "n/a (per-process GPU utilisation not supported)"
    return f"avg {g[0] * share:.0f}% / peak {g[1] * share:.0f}%" if share == 1.0 else f"avg {g[0] * share:.0f}%"


def proc_cpu_text(mon, share=1.0):
    """CPU utilisation of THIS program only, as % of the whole CPU (all threads)."""
    c, th = mon.stat("cpu_proc"), psutil.cpu_count()
    if share == 1.0:
        return f"avg {c[0] / th:.0f}% / peak {c[1] / th:.0f}% of CPU ({c[0] / 100:.2f} cores)"
    return f"avg {c[0] * share / th:.0f}% of CPU ({c[0] * share / 100:.2f} cores)"


def warn_others(mon):
    if mon.others:
        print(f"WARNING: other processes used the GPU during the run (PIDs {sorted(mon.others)}). "
              "Per-process numbers are still only this program, but its speed was affected.")


def video_info(path):
    cap = cv2.VideoCapture(path)
    info = {"fps": cap.get(cv2.CAP_PROP_FPS), "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    info["codec"], info["bitrate_kbps"] = "?", float("nan")
    try:
        j = json.loads(subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,bit_rate:format=bit_rate,duration", "-of", "json", path],
            capture_output=True, text=True, timeout=60).stdout)
        st, fm = j["streams"][0], j["format"]
        info["codec"] = st.get("codec_name", "?")
        br = st.get("bit_rate") or fm.get("bit_rate")
        info["bitrate_kbps"] = float(br) / 1000 if br else float("nan")
    except Exception:  # noqa  (no ffprobe: estimate from file size)
        dur = info["frames"] / info["fps"] if info["fps"] else 0
        if dur:
            info["bitrate_kbps"] = os.path.getsize(path) * 8 / dur / 1000
    return info


def roi_masks(ops, W, H, s=4):
    out = {}
    for op, roi in ops.items():
        m = np.zeros((H // s + 1, W // s + 1), np.uint8)
        cv2.fillPoly(m, [(np.asarray(roi) / s).astype(np.int32)], 1)
        out[op] = m
    return out


def share_in(mask, b, s=4):
    x1, y1, x2, y2 = np.clip((b / s).astype(int), 0, [mask.shape[1], mask.shape[0]] * 2)
    return mask[y1:y2, x1:x2].sum() / max((x2 - x1) * (y2 - y1), 1)


def run(cfg, vinfo, OPS):
    from ultralytics import YOLO
    M = joblib.load(cfg["model"])
    clf = M["clf"]
    classes = M.get("classes", ["other", M.get("cls", "?")])
    PL.EXPAND = M.get("expand", PL.EXPAND)
    wanted = cfg["operators"] or list(OPS)
    ops = {k: v for k, v in OPS.items() if k in wanted}

    t_load = time.perf_counter()
    yolo = YOLO(PL.YOLO_MODEL)
    person = PL.person_class(yolo)
    enc = Encoder(backbone_of(M))
    load_s = time.perf_counter() - t_load

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ok, f0 = cap.read()                                     # warm-up (not timed)
    yolo.predict(f0, classes=[person], verbose=False)
    enc([np.zeros((T, PL.SIZE, PL.SIZE, 3), np.uint8)])
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None

    span = max(T, int(round(WIN_SEC * fps)))
    idx = np.linspace(0, span - 1, T).round().astype(int)
    hop = max(1, int(round(HOP_SEC * fps)))
    masks = roi_masks(ops, vinfo["w"], vinfo["h"])
    ov_sum, ov_n, state = {}, {}, {}
    n_max = int(SECONDS * fps)
    tm = {"decode": [], "detect_track": [], "name_crop": [], "videomae": [], "classifier": []}
    frame_ms, decision_ms, n_windows, gaps, last_ts = [], [], 0, 0, None
    labels = {}

    with Monitor() as mon:
        t_start = time.perf_counter()
        n = 0
        while n < n_max:
            t0 = time.perf_counter()
            ok, f = cap.read()
            if not ok:
                break
            ts = cap.get(cv2.CAP_PROP_POS_MSEC)
            if last_ts is not None and ts - last_ts > 1.5 * 1000 / fps:
                gaps += int(round((ts - last_ts) * fps / 1000)) - 1          # frames missing in the stream
            last_ts = ts
            t1 = time.perf_counter()
            r = yolo.track(f, persist=True, tracker=PL.TRACKER, classes=[person], conf=0.3, verbose=False)[0]
            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                dets = list(zip(r.boxes.id.cpu().numpy().astype(int), r.boxes.xyxy.cpu().numpy()))
            t2 = time.perf_counter()
            present = {}
            for tid, b in dets:                                 # name each track by ROI (running mean)
                for op, m in masks.items():
                    ov_sum[(tid, op)] = ov_sum.get((tid, op), 0.0) + share_in(m, b)
                ov_n[tid] = ov_n.get(tid, 0) + 1
                best = max(masks, key=lambda op: ov_sum[(tid, op)])
                if ov_sum[(tid, best)] / ov_n[tid] >= 0.3:
                    present[tid] = b
            for tid, b in present.items():
                s = state.setdefault(tid, {"box": b, "buf": deque(maxlen=span), "seen": deque(maxlen=span), "last": n})
                s["box"], s["last"] = PL.SMOOTH * s["box"] + (1 - PL.SMOOTH) * b, n
            for tid in list(state):
                s = state[tid]
                if n - s["last"] > PL.MAX_GAP_S * fps:
                    del state[tid]
                    continue
                s["buf"].append(PL._crop(f, s["box"]))
                s["seen"].append(tid in present)
            t3 = time.perf_counter()
            tv = tc = 0.0
            n += 1
            if n >= span and (n - span) % hop == 0:
                ready = [(tid, np.stack([s["buf"][i] for i in idx])) for tid, s in state.items()
                         if len(s["buf"]) == span and sum(s["seen"]) >= PL.MIN_SEEN * span]
                for i in range(0, len(ready), BATCH):
                    chunk = ready[i:i + BATCH]
                    a = time.perf_counter()
                    X = enc([w for _, w in chunk])
                    torch.cuda.synchronize() if torch.cuda.is_available() else None
                    b_ = time.perf_counter()
                    P = clf.predict_proba(X)
                    c = time.perf_counter()
                    tv, tc = tv + b_ - a, tc + c - b_
                    for (tid, _), p in zip(chunk, P):
                        labels[classes[int(p.argmax())]] = labels.get(classes[int(p.argmax())], 0) + 1
                    n_windows += len(chunk)
                if ready:
                    decision_ms.append((tv + tc) * 1000)
            t4 = time.perf_counter()
            for k, v in zip(tm, (t1 - t0, t2 - t1, t3 - t2, tv, tc)):
                tm[k].append(v * 1000)
            frame_ms.append((t4 - t0) * 1000)
            if n % int(fps * 10) == 0:
                print(f"\r  {cfg['name']}: {n / fps:5.0f}/{SECONDS} s", end="", flush=True)
        wall = time.perf_counter() - t_start
    cap.release()
    print()

    proc_fps = n / wall
    rt = "real-time OK" if proc_fps >= vinfo["fps"] else f"{proc_fps / vinfo['fps']:.2f}x real time"
    fr = np.array(frame_ms)
    gpu_u, gpu_m = mon.stat("gpu"), mon.stat("gpu_mem")
    cores = np.array([r["cpu_core"] for r in mon.s]) if mon.s else np.zeros((1, psutil.cpu_count()))
    res = {
        "Models used": (f"1. Detector: {os.path.basename(PL.YOLO_MODEL)} (YOLO) + BoT-SORT tracker | "
                        f"2. Feature extractor: {backbone_of(M)} (VideoMAE-Base, frozen) | "
                        f"3. Classifier: LogisticRegression, {len(classes)} classes ({', '.join(classes)})"),
        "Operators followed": ", ".join(wanted),
        "Video processed (s)": f"{n / fps:.0f}",
        "Camera / video | FPS (source)": f"{vinfo['fps']:.2f}",
        "Camera / video | FPS (processed)": f"{proc_fps:.2f}  ({rt})",
        "Camera / video | Dropped frames (in source stream)": f"{gaps}",
        "Camera / video | Dropped frames (live, est.)": (f"{max(0, round(n * (1 - proc_fps / vinfo['fps'])))} of {n} "
                                                         f"({max(0.0, 1 - proc_fps / vinfo['fps']) * 100:.0f}%)"),
        "Camera / video | Resolution": f"{vinfo['w']}x{vinfo['h']}",
        "Camera / video | Bitrate": f"{vinfo['bitrate_kbps']:.0f} kbps ({vinfo['codec']})",
        "GPU | GPU core": (f"{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).multi_processor_count} SMs, "
                           f"SM clock avg {mon.stat('sm_clock')[0]:.0f} MHz" if torch.cuda.is_available() else "CPU only"),
        "GPU | GPU utilisation": f"this program {proc_gpu_text(mon)} | whole GPU avg {gpu_u[0]:.0f}% / peak {gpu_u[1]:.0f}%",
        "GPU | GPU memory used": (f"device avg {gpu_m[0]:.2f} GB / peak {gpu_m[1]:.2f} GB | this process peak "
                                  f"{mon.stat('gpu_mem_proc')[1]:.2f} GB | torch peak "
                                  f"{torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0:.2f} GB"),
        "CPU | CPU utilisation": (f"system avg {cores.mean():.0f}% / peak {cores.mean(1).max():.0f}% | "
                                  f"this process avg {mon.stat('cpu_proc')[0]:.0f}% (100% = 1 core)"),
        "CPU | CPU / core": (f"{psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads | per-thread avg: "
                             + " ".join(f"{v:.0f}" for v in cores.mean(0))),
        "RAM | System RAM used": (f"avg {mon.stat('ram_sys')[0]:.1f} GB / peak {mon.stat('ram_sys')[1]:.1f} GB of "
                                  f"{psutil.virtual_memory().total / 1e9:.1f} GB | this process peak {mon.stat('ram_proc')[1]:.2f} GB"),
        "Latency | Latency processing / frame": (f"mean {fr.mean():.1f} ms | p50 {np.percentile(fr, 50):.1f} | "
                                                 f"p95 {np.percentile(fr, 95):.1f} | max {fr.max():.1f} ms"),
        "Latency | breakdown / frame (mean ms)": " | ".join(f"{k} {np.mean(v):.1f}" for k, v in tm.items()),
        "Latency | per decision (VideoMAE + classifier, all people)": (
            f"mean {np.mean(decision_ms):.0f} ms, p95 {np.percentile(decision_ms, 95):.0f} ms" if decision_ms else "-"),
        "Windows classified": f"{n_windows} ({n_windows / max(len(decision_ms), 1):.1f} people per decision)",
        "Labels predicted": ", ".join(f"{k} {v}" for k, v in sorted(labels.items())),
        "Model load time (s)": f"{load_s:.1f}",
    }
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    sms = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 0
    drop = max(0, round(n * (1 - proc_fps / vinfo["fps"])))
    res["_short"] = {
        "m1": f"{os.path.basename(PL.YOLO_MODEL)} (YOLO person detector) + BoT-SORT tracker",
        "m2": f"VideoMAE-Base, {backbone_of(M).split('finetuned-')[-1]} (frozen feature extractor)",
        "m3": f"Logistic Regression, {len(classes)} classes ({', '.join(classes)})",
        "fps": f"{vinfo['fps']:.0f} source / {proc_fps:.1f} processed",
        "drop": f"{drop / max(n, 1) * 100:.0f}% ({drop} of {n})",
        "res": f"{vinfo['w']}x{vinfo['h']}",
        "br": f"{vinfo['bitrate_kbps']:.0f} kbps",
        "gcore": f"{gpu_name} ({sms} SMs, ~{mon.stat('sm_clock')[0] / 1000:.2f} GHz)",
        "gutil": proc_gpu_text(mon),
        "gmem": f"{mon.stat('gpu_mem_proc')[1]:.1f} GB",
        "cutil": proc_cpu_text(mon),
        "ccore": f"{psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads, uses {mon.stat('cpu_proc')[0] / 100:.2f} cores",
        "ram": f"{mon.stat('ram_proc')[1]:.2f} GB",
        "lat": f"{fr.mean():.0f} ms",
    }
    warn_others(mon)
    del yolo, enc
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return res


if __name__ == "__main__":
    os.chdir(PROJECT)
    OPS = load_operators(OPS_FILE)
    vinfo = video_info(VIDEO)
    print(f"video: {VIDEO} | {vinfo['w']}x{vinfo['h']} @ {vinfo['fps']:.2f} fps | {SECONDS} s per config")
    results = []
    for cfg in CONFIGS:
        results.append(run(cfg, vinfo, OPS))
        time.sleep(3)

    os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)
    with open(OUT_CSV.replace(".csv", "_full.csv"), "w", newline="") as f:      # everything, for reference
        w = csv.writer(f)
        w.writerow(["Inference metrics"] + [c["name"] for c in CONFIGS])
        for k in results[0]:
            if k != "_short":
                w.writerow([k] + [r.get(k, "") for r in results])
    S = [r["_short"] for r in results]
    layout = [("Models used", "1.", "m1"), ("", "2.", "m2"), ("", "3.", "m3"),
              ("Camera / video", "", None), ("", "FPS", "fps"), ("", "Dropped frames", "drop"),
              ("", "Resolution", "res"), ("", "Bitrate", "br"), ("", "", None),
              ("GPU", "", None), ("", "GPU core", "gcore"), ("", "GPU utilisation", "gutil"),
              ("", "GPU memory used", "gmem"), ("", "", None),
              ("CPU", "", None), ("", "CPU utilisation", "cutil"), ("", "CPU / core", "ccore"), ("", "", None),
              ("RAM", "", None), ("", "System RAM used", "ram"), ("", "", None),
              ("Latency", "", None), ("", "Latency processing / frame", "lat")]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Inference metrics", ""] + [c["name"] for c in CONFIGS])
        for a, b, k in layout:
            w.writerow([a, b] + [x.get(k, "") if k else "" for x in S])
    for a, b, k in layout:
        if k:
            print(f"{(a or ''):15s} {b:28s} " + " | ".join(x[k] for x in S))
    print(f"(full details: {OUT_CSV.replace('.csv', '_full.csv')})")
    print(f"\nSaved {OUT_CSV}")