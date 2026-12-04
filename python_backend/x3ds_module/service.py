"""X3D-S action model as a background thread: a second opinion for ACTIVE / IDLE.

Same job, same contract and same fusion rule as videomae_service.py, so the two
are interchangeable. Only the model behind it differs:

    videomae_service   TorchScript VideoMAE            -> class probabilities
    this file          frozen X3D-S + LogisticRegression -> class probabilities

mode "shadow": the model runs and is logged, but statuses are NOT changed.
mode "fuse"  : ACTIVE if your logic says active OR the model says active;
               always_active operators (where the logic cannot see idle) follow
               the model when it has a fresh answer. AWAY is never touched.

The person dict keys written by fuse() are deliberately "vm" and "vm_text", the
same ones videomae_service writes, so the drawing code needs no change.
"""
import csv
import os
import threading
import time
from collections import deque

import numpy as np

from .config import TAG, X3DSConfig
from .crop import crop_person, smooth_box


def sample_clip(entries, T, window, min_cover=0.6, min_frames=4):
    """entries = [(t, crop), ...] oldest first. T crops spread evenly over the last
    `window` seconds, or None when there is not enough history yet."""
    if len(entries) < min_frames:
        return None
    t_end = entries[-1][0]
    inside = [e for e in entries if e[0] >= t_end - window]
    if len(inside) < min_frames or inside[-1][0] - inside[0][0] < min_cover * window:
        return None
    times = np.array([e[0] for e in inside])
    targets = np.linspace(t_end - window, t_end, T)
    idx = np.abs(times[None, :] - targets[:, None]).argmin(axis=1)   # nearest frame in time
    return np.stack([inside[i][1] for i in idx])                      # T x H x W x 3


class X3DSService:
    def __init__(self, cfg, backend, log_path=None):
        self.cfg = cfg
        self.backend = backend
        self.T, self.S = int(backend.frames), int(backend.size)
        self.classes = list(backend.classes) if backend.classes else None
        if cfg.classes:
            self.classes = list(cfg.classes)
        self.idle_idx = self._resolve_idle()
        self._lock = threading.Lock()
        self._buf = {}            # (camera, key) -> deque[(t, crop)]
        self._box = {}            # (camera, key) -> smoothed box
        self._last_run = {}       # (camera, key) -> stream time when it last ran
        self._res = {}            # (camera, key) -> dict(ts, p_active, probs, top, top_p)
        self._logged = {}
        self._stop = threading.Event()
        self._thread = None
        self.ok = True
        self._fail = 0
        self.stats = {"inferences": 0, "batches": 0, "busy_s": 0.0, "since": time.time(), "printed": time.time()}
        self._log_path = log_path
        self._log_lock = threading.Lock()
        self._log_fh = None
        self._log_w = None

    def _resolve_idle(self):
        c = self.cfg
        if c.idle_indices:
            return [int(i) for i in c.idle_indices]
        if not self.classes:
            raise ValueError("x3ds: the class names are unknown. Put them in config x3ds.classes "
                             "(in the model's output order) or give x3ds.idle_indices.")
        low = [n.lower() for n in self.classes]
        idx = [low.index(n.lower()) for n in c.idle_classes if n.lower() in low]
        if not idx:
            raise ValueError(f"x3ds: none of idle_classes {c.idle_classes} is in the model's classes {self.classes}")
        return idx

    # -- thread --
    def start(self):
        self._thread = threading.Thread(target=self._run, name="x3ds", daemon=True)
        self._thread.start()
        print(f"{TAG} thread started: {self.backend.describe()}")
        print(f"{TAG} {self.T} frames of {self.S}x{self.S}, window {self.cfg.window_seconds}s, "
              f"one answer per person every {self.cfg.hop_seconds}s, mode {self.cfg.mode}, idle = "
              f"{[self.classes[i] if self.classes else i for i in self.idle_idx]}")

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._log_fh is not None:
            self._log_fh.close()

    # -- called from the camera threads --
    def push(self, camera, key, ts, frame, box):
        if not self.ok:
            return
        k = (camera, key)
        with self._lock:
            prev = self._box.get(k)
        sb = smooth_box(prev, box, self.cfg.smooth)      # match training-time box smoothing
        crop = crop_person(frame, sb, self.cfg.expand, self.S)
        if crop is None:
            return
        with self._lock:
            self._box[k] = sb
            buf = self._buf.setdefault(k, deque())
            if buf and ts < buf[-1][0] - 5.0:            # clock went back (new file / reset): start again
                buf.clear()
                self._last_run.pop(k, None)
                self._res.pop(k, None)
                self._box[k] = np.asarray(box, np.float32)
            buf.append((ts, crop))
            horizon = ts - self.cfg.window_seconds * 1.5
            while buf and buf[0][0] < horizon:
                buf.popleft()

    def result(self, camera, key, ts):
        """Fresh answer for this person or None."""
        with self._lock:
            r = self._res.get((camera, key))
        if r is None or not self.ok or ts - r["ts"] > self.cfg.max_age_seconds:
            return None
        return r

    # -- the worker --
    def _run(self):
        c = self.cfg
        while not self._stop.is_set():
            jobs = []
            with self._lock:
                for k, buf in self._buf.items():
                    if not buf or buf[-1][0] - self._last_run.get(k, -1e18) < c.hop_seconds:
                        continue
                    clip = sample_clip(list(buf), self.T, c.window_seconds, c.min_cover, c.min_frames)
                    if clip is None:
                        continue
                    jobs.append((k, buf[-1][0], clip))
                    self._last_run[k] = buf[-1][0]
                    if len(jobs) >= c.max_batch:
                        break
                for k in [k for k, b in self._buf.items() if not b]:   # forget people who are gone
                    self._buf.pop(k, None)
                    self._box.pop(k, None)
            if not jobs:
                time.sleep(0.05)
                continue
            t0 = time.time()
            try:
                probs = self.backend.predict(np.stack([j[2] for j in jobs]))
                self._fail = 0
            except Exception as exc:  # noqa: BLE001
                self._fail += 1
                print(f"{TAG} ERROR in the model ({type(exc).__name__}: {exc}) [{self._fail}/3]")
                if self._fail >= 3:
                    self.ok = False
                    print(f"{TAG} switched OFF after 3 errors in a row: statuses now come from your logic alone")
                continue
            for (k, ts, _), p in zip(jobs, probs):
                p_idle = float(sum(p[i] for i in self.idle_idx if i < len(p)))
                top = int(np.argmax(p))
                with self._lock:
                    self._res[k] = {"ts": ts, "p_active": 1.0 - p_idle, "probs": p,
                                    "top": top, "top_p": float(p[top])}
            dt = time.time() - t0
            self.stats["inferences"] += len(jobs)
            self.stats["batches"] += 1
            self.stats["busy_s"] += dt
            if time.time() - self.stats["printed"] > 30:
                s = self.stats
                print(f"{TAG} {s['inferences']} answers, {1000 * s['busy_s'] / max(1, s['batches']):.0f} ms per batch, "
                      f"{s['inferences'] / max(1, s['batches']):.1f} people per batch, busy "
                      f"{100 * s['busy_s'] / max(1e-9, time.time() - s['since']):.0f}% of the time")
                s["printed"] = time.time()

    # -- the timeline log (one row per new answer, written from fuse) --
    def log_row(self, row):
        if not self.cfg.log_timeline or self._log_path is None:
            return
        with self._log_lock:
            if self._log_fh is None:
                os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
                self._log_fh = open(self._log_path, "a", newline="", encoding="utf-8", buffering=1)
                self._log_w = csv.writer(self._log_fh)
                if self._log_fh.tell() == 0:
                    self._log_w.writerow(["time", "stream_s", "camera", "key", "operator", "p_active", "vote",
                                          "top_class", "top_p", "logic_working", "fused_working", "mode"])
            self._log_w.writerow(row)

    def class_name(self, i):
        return self.classes[i] if self.classes and i < len(self.classes) else f"class{i}"


class X3DSHandle:
    """One per camera. observe() copies crops, fuse() collects the latest X3D-S answers, combine() applies the rule.

    Same contract as videomae_service.VMHandle, so logics.py does not care which one it holds:
    fuse() only records the vote (p["vm"]); combine() is called later, after your logic's own hold
    time, and returns the final ACTIVE/IDLE decision; decides() tells the caller whether this
    model's vote should skip the "just appeared, wait for hold" grace period.
    """

    def __init__(self, service, camera_id, always_active_ops, fps_source=None):
        self.svc, self.camera, self.cfg = service, camera_id, service.cfg
        self.always_active_ops = set(always_active_ops)
        self.fps_source = fps_source or (lambda: None)
        self.mode = self.cfg.mode

    def _time(self, now):
        if self.cfg.time_source == "frames":
            fi_fps = self.fps_source()
            if fi_fps and fi_fps[1]:
                return fi_fps[0] / fi_fps[1]
        return now

    def observe(self, frame, persons, now):
        """Call BEFORE anything is drawn on the frame: the crops must be clean."""
        if not self.svc.ok:
            return
        ts = self._time(now)
        for p in persons:
            self.svc.push(self.camera, p["key"], ts, frame, p["box"])

    def fuse(self, persons, now):
        """Collect the latest FRESH X3D-S answer of every person: p["vm"] = "active" | "idle" | None (no fresh answer).
        Changes no status. The rule is applied by combine(), after your logic's own hold time."""
        ts = self._time(now)
        thr = self.cfg.active_threshold
        for p in persons:
            p["vm_r"], p["vm_ts"], p["vm_text"] = None, ts, None
            r = self.svc.result(self.camera, p["key"], ts)
            if r is None:
                p["vm"] = None
                continue
            p["vm_r"] = r
            if self.cfg.vote == "argmax":
                p["vm"] = "idle" if r["top"] in self.svc.idle_idx else "active"   # top class decides (as videomae_service)
            else:
                p["vm"] = "active" if r["p_active"] >= thr else "idle"

    def decides(self, p):
        """True when X3D-S has a fresh answer and the mode is 'fuse': X3D-S has no hold of its
        own, so a person who has just appeared does not wait for the usual grace period."""
        return self.mode == "fuse" and p.get("vm") is not None

    def combine(self, p, logic_active, now):
        """logic_active = what your logic says (your logic's own hold time already applied: that
        smoothing is yours and stays). Returns whether the operator is active. X3D-S has no hold
        time of its own: when it says idle, the result is idle at once. No fresh X3D-S answer, or
        mode 'shadow': the result is logic_active, exactly as before."""
        vote = p.get("vm")
        if vote is None:
            return logic_active
        vm_active = vote == "active"
        result = logic_active
        if self.mode == "fuse":
            if p["op"] in self.always_active_ops and self.cfg.always_active_uses_x3ds:
                result = vm_active                    # the logic cannot see idle here: the model decides
            elif self.cfg.fusion == "and":
                result = logic_active and vm_active   # active only when both say active (as videomae_service default)
            elif vm_active:                           # "or" (default): unchanged
                result = True
        r, svc = p["vm_r"], self.svc
        p["vm_text"] = f"logic {int(logic_active)} | X3D {vote} ({svc.class_name(r['top'])} {r['top_p']:.2f}) -> " \
                       f"{'ACTIVE' if result else 'IDLE'}"
        key = (self.camera, p["key"])
        if svc._logged.get(key) != r["ts"]:            # one row per new answer
            svc._logged[key] = r["ts"]
            svc.log_row([time.strftime("%Y-%m-%d %H:%M:%S"), f"{p['vm_ts']:.2f}", self.camera, p["key"], p["op"],
                         f"{r['p_active']:.3f}", vote, svc.class_name(r["top"]), f"{r['top_p']:.3f}",
                         int(logic_active), int(result), self.mode])
        return result
