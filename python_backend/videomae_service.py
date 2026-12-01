"""
VideoMAE action model as a background thread: a second opinion for ACTIVE / IDLE.

How it fits (nothing of your logic is removed)
  * FrameLogic still decides everything it decided before (pose, towels, boxes, ROI binding, AWAY).
  * Every frame, FrameLogic hands this module the bound operators' boxes (observe). A small crop of each person is
    copied at once (cheap) and kept for the last few seconds.
  * ONE worker thread (one model on the GPU, shared by all cameras) takes the last `window_seconds` of every person
    about once per `hop_seconds`, runs the model on all of them in one batch, and stores the answer.
  * Re-ID / tracking and your logic always run first (who is there, and what your logic says, with your logic's own 5 s hold).
    Then the rule is applied (combine), chosen in config "fusion". Your logic keeps its own 5 s hold (its yes/no flips quickly).
    VideoMAE's idle counts at once (vm_hold_seconds 0, the default); a number makes it wait that long first.
        "and" (default, your table):  Logic VideoMAE -> Output     ACTIVE only when BOTH say active.
                                        1      0         0         (VideoMAE can switch your logic's "active" off, but it
                                        0      1         0          cannot switch "active" on where your logic sees no work)
                                        1      1         1
                                        0      0         0
        "videomae":  the output is VideoMAE's answer (1 0 -> 0, 0 1 -> 1, 1 1 -> 1, 0 0 -> 0)
        "or":        ACTIVE if your logic OR VideoMAE says active; IDLE only if both say idle;
                     always_active operators follow VideoMAE.
    AWAY is never touched here (it comes from tracking presence).
  * No fresh answer, model not loaded, or any error  ->  your logic alone, exactly as before.

mode "shadow": VideoMAE runs and is logged/drawn, but statuses are NOT changed (to check it against ground truth first).
mode "fuse"  : the rule above is applied.
Everything is switched on in config.json -> "videomae" ("enabled": false by default).
"""
import atexit
import csv
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields

import cv2
import numpy as np

try:
    from config_utils import BASE_DIR, CONFIG
except Exception:  # noqa: BLE001  (only when this file is used outside the app, e.g. in tests)
    BASE_DIR, CONFIG = os.path.dirname(os.path.abspath(__file__)), {}

TAG = "[VIDEOMAE]"


# ----------------------------------------------------------------------------- settings
@dataclass
class VMConfig:
    enabled: bool = False
    mode: str = "fuse"                      # "shadow" (log only) | "fuse" (change statuses)
    model: str = "models/person_multi_full_ts_cuda.pt"
    device: str = "auto"                    # auto = cuda:0 if there is a GPU
    # ---- what the model's outputs mean ----
    classes: list = None                    # class names in the model's output order (None = read them from the model)
    idle_classes: list = field(default_factory=lambda: ["background"])
    idle_indices: list = None               # alternative to idle_classes: output positions that mean "idle"
    vote: str = "argmax"                    # "argmax": the model's TOP class decides: an idle class = idle, ANY other class = active
                                            # "p_active": active when 1 - P(idle classes) >= active_threshold (with many classes this can disagree with the top class)
    active_threshold: float = 0.5           # only used with vote "p_active"
    # ---- what the model is fed (must match how it was trained: see person_lib.py / common.py) ----
    frames: int = None                      # frames per clip (None = read from the model, else 16)
    size: int = None                        # crop size in pixels (None = read from the model, else 224)
    layout: str = "BTCHW"                   # BTCHW (HuggingFace VideoMAE) or BCTHW
    mean: list = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list = field(default_factory=lambda: [0.229, 0.224, 0.225])
    scale: float = 255.0                    # pixel value divided by this before mean/std
    rgb: bool = True                        # the model wants RGB (frames from OpenCV are BGR)
    expand: float = 1.2                     # person box is made this much bigger before cropping
    square: bool = True                     # crop a square around the person (keeps the proportions)
    # ---- timing ----
    window_seconds: float = 2.0             # time covered by one clip
    hop_seconds: float = 1.0                # one answer per person about this often
    max_age_seconds: float = 3.0            # an answer older than this is ignored
    time_source: str = "wall"               # "wall" = real time (live camera); "frames" = frame number / fps (video file replay)
    max_batch: int = 8
    # ---- fusion ----
    fusion: str = "and"                     # "and": active only if logic AND VideoMAE say active (your table) | "videomae": VideoMAE's answer | "or": either
    vm_hold_seconds: float = 0.0            # 0 = VideoMAE idle has priority and counts at once (default). A number = VideoMAE must say idle for that long
                                            # before it counts as idle (during that time the video still shows ACTIVE). Idle to active is always at once.
                                            # Your logic's own 5 s hold is separate and unchanged.
    always_active_uses_videomae: bool = True    # OP6/OP7 (always_active) follow VideoMAE; with fusion "or" this is also what makes them follow it
    log_timeline: bool = True
    log_dir: str = "logs"

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        for k in list(d):
            if k.startswith("_"):
                d.pop(k)
            elif k not in known:
                print(f"{TAG} WARNING: unknown setting '{k}' in config videomae (ignored)")
                d.pop(k)
        c = cls(**d)
        if c.mode not in ("shadow", "fuse"):
            raise ValueError(f"videomae.mode must be 'shadow' or 'fuse', not '{c.mode}'")
        if c.layout not in ("BTCHW", "BCTHW"):
            raise ValueError(f"videomae.layout must be 'BTCHW' or 'BCTHW', not '{c.layout}'")
        if c.vm_hold_seconds < 0:
            raise ValueError("videomae.vm_hold_seconds must be 0 or more")
        if c.vote not in ("argmax", "p_active"):
            raise ValueError(f"videomae.vote must be 'argmax' or 'p_active', not '{c.vote}'")
        if c.fusion not in ("and", "videomae", "or"):
            raise ValueError(f"videomae.fusion must be 'and', 'videomae' or 'or', not '{c.fusion}'")
        if c.time_source not in ("wall", "frames"):
            raise ValueError("videomae.time_source must be 'wall' or 'frames'")
        return c


# ----------------------------------------------------------------------------- pure helpers (no GPU, tested on their own)
def crop_person(frame_bgr, box, expand, square, size, rgb):
    """Person box -> (size x size x 3) uint8 crop, or None when the box is unusable."""
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 8:
        return None
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if square:
        side = max(w, h) * expand
        w2 = h2 = side
    else:
        w2, h2 = w * expand, h * expand
    a, b = int(max(0, round(cx - w2 / 2))), int(max(0, round(cy - h2 / 2)))
    c, d = int(min(W, round(cx + w2 / 2))), int(min(H, round(cy + h2 / 2)))
    if c - a < 8 or d - b < 8:
        return None
    crop = cv2.resize(frame_bgr[b:d, a:c], (size, size), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if rgb else crop


def sample_clip(entries, T, window, min_cover=0.6, min_frames=4):
    """entries = [(t, crop), ...] oldest first. T crops spread evenly over the last `window` seconds,
    or None when there is not enough history yet (a person who has just appeared)."""
    if len(entries) < min_frames:
        return None
    t_end = entries[-1][0]
    inside = [e for e in entries if e[0] >= t_end - window]
    if len(inside) < min_frames or inside[-1][0] - inside[0][0] < min_cover * window:
        return None
    times = np.array([e[0] for e in inside])
    targets = np.linspace(t_end - window, t_end, T)
    idx = np.abs(times[None, :] - targets[:, None]).argmin(axis=1)        # nearest frame in time (repeats if the fps is low)
    return np.stack([inside[i][1] for i in idx])                           # T x H x W x 3


def to_probs(logits):
    """Rows that already are probabilities stay as they are, anything else goes through a softmax."""
    x = np.asarray(logits, np.float64)
    if x.size and x.min() >= 0 and np.allclose(x.sum(axis=1), 1.0, atol=1e-3):
        return x
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------- the model (TorchScript)
class TorchScriptBackend:
    """person_multi_full_ts_cuda.pt (TorchScript). The only place that touches torch.
    predict(clips uint8 N x T x H x W x 3 RGB) -> probabilities N x K (numpy)."""

    def __init__(self, path, device, cfg, model=None):
        import torch
        self.torch = torch
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = model if model is not None else torch.jit.load(path, map_location=self.device).eval()
        try:
            self.dtype = next(self.model.parameters()).dtype
        except StopIteration:
            self.dtype = torch.float32
        geo = self.read_geometry()
        self.frames = cfg.frames or geo.get("frames") or 16
        self.size = cfg.size or geo.get("size") or 224
        self.classes = cfg.classes or self._classes_from_model()
        self._batch_ok = True
        self._mean = torch.tensor(cfg.mean, dtype=torch.float32, device=self.device).view(1, 1, 3, 1, 1)
        self._std = torch.tensor(cfg.std, dtype=torch.float32, device=self.device).view(1, 1, 3, 1, 1)

    # -- what the model itself tells us (a hint; settings in config.json win) --
    def read_geometry(self):
        geo = {}
        try:
            tub = patch = tokens = None
            for name, t in list(self.model.named_parameters()) + list(self.model.named_buffers()):
                sh = tuple(t.shape)
                if len(sh) == 5 and sh[1] == 3 and tub is None:            # Conv3d patch embedding: (embed, 3, tubelet, p, p)
                    tub, patch = sh[2], sh[3]
                elif len(sh) == 3 and sh[0] == 1 and sh[1] >= 64 and "pos" in name.lower():
                    tokens = sh[1]
            if tub and patch and tokens:
                geo["patch"], geo["tubelet"], geo["tokens"] = patch, tub, tokens
                # The token count alone is ambiguous (196 tokens = 2 frames at 224 px or 8 frames at 112 px), so only
                # usual clip lengths are accepted. This is a HINT: settings in config.json always win.
                for size in (224, 160, 192, 256, 112, 128, 96, 64, 320, 384):
                    per_frame = (size // patch) ** 2
                    if per_frame and tokens % per_frame == 0 and (tokens // per_frame) * tub in (8, 16, 32):
                        geo["size"], geo["frames"] = size, (tokens // per_frame) * tub
                        break
        except Exception:  # noqa: BLE001
            pass
        return geo

    def _classes_from_model(self):
        for attr in ("classes", "class_names", "labels"):
            try:
                v = getattr(self.model, attr)
                if isinstance(v, (list, tuple)) and v and all(isinstance(s, str) for s in v):
                    return list(v)
            except Exception:  # noqa: BLE001
                pass
        return None

    # -- inference --
    def _forward(self, clips):
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(clips)).to(self.device)
        x = x.permute(0, 1, 4, 2, 3).to(torch.float32) / self.cfg.scale       # N, T, C, H, W
        x = ((x - self._mean) / self._std).to(self.dtype)
        if self.cfg.layout == "BCTHW":
            x = x.permute(0, 2, 1, 3, 4).contiguous()
        with torch.inference_mode():
            out = self.model(x)
        if isinstance(out, dict):
            out = out.get("logits", next(iter(out.values())))
        elif isinstance(out, (tuple, list)):
            out = out[0]
        return out.float().cpu().numpy()

    def predict(self, clips):
        if self._batch_ok or len(clips) == 1:
            try:
                return to_probs(self._forward(clips))
            except Exception as exc:  # noqa: BLE001
                if len(clips) == 1:
                    raise
                print(f"{TAG} batch of {len(clips)} failed ({type(exc).__name__}); trying one clip at a time")
                self._batch_ok = False
        return to_probs(np.concatenate([self._forward(clips[i:i + 1]) for i in range(len(clips))]))


# ----------------------------------------------------------------------------- the service
class VideoMAEService:
    def __init__(self, cfg, backend, log_path=None):
        self.cfg = cfg
        self.backend = backend
        self.T, self.S = int(backend.frames), int(backend.size)
        self.classes = list(backend.classes) if backend.classes else None
        self.idle_idx = self._resolve_idle()
        self._lock = threading.Lock()
        self._buf = {}            # (camera, key) -> deque[(t, crop)]
        self._last_run = {}       # (camera, key) -> stream time of the newest crop when it last ran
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

    # -- which outputs mean idle --
    def _resolve_idle(self):
        c = self.cfg
        if c.idle_indices:
            return [int(i) for i in c.idle_indices]
        if not self.classes:
            raise ValueError("videomae: the class names are unknown (the model does not carry them). "
                             "Put them in config videomae.classes (in the model's output order) or give videomae.idle_indices.")
        low = [n.lower() for n in self.classes]
        idx = [low.index(n.lower()) for n in c.idle_classes if n.lower() in low]
        if not idx:
            raise ValueError(f"videomae: none of idle_classes {c.idle_classes} is in the model's classes {self.classes}")
        return idx

    # -- thread --
    def start(self):
        self._thread = threading.Thread(target=self._run, name="videomae", daemon=True)
        self._thread.start()
        print(f"{TAG} thread started: {self.T} frames of {self.S}x{self.S}, layout {self.cfg.layout}, window {self.cfg.window_seconds}s, "
              f"one answer per person every {self.cfg.hop_seconds}s, mode {self.cfg.mode}, idle = "
              f"{[self.classes[i] if self.classes else i for i in self.idle_idx]}")

    def stop(self):
        """Safe to call more than once. Waits (up to 5 s) for a batch that is running on the GPU to finish, so that the thread is gone
        before Python shuts down (a thread still inside CUDA while the interpreter exits can abort the process)."""
        self.ok = False                       # camera threads that are still running stop feeding the model
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5)
        with self._log_lock:
            if self._log_fh is not None:
                self._log_fh.close()
                self._log_fh = None

    # -- called from the camera threads --
    def push(self, camera, key, ts, frame, box):
        if not self.ok:
            return
        crop = crop_person(frame, box, self.cfg.expand, self.cfg.square, self.S, self.cfg.rgb)
        if crop is None:
            return
        k = (camera, key)
        with self._lock:
            buf = self._buf.setdefault(k, deque())
            if buf and ts < buf[-1][0] - 5.0:                  # the clock went back (new file / reset): start again
                buf.clear()
                self._last_run.pop(k, None)
                self._res.pop(k, None)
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
                    clip = sample_clip(list(buf), self.T, c.window_seconds)
                    if clip is None:
                        continue
                    jobs.append((k, buf[-1][0], clip))
                    self._last_run[k] = buf[-1][0]
                    if len(jobs) >= c.max_batch:
                        break
                for k in [k for k, b in self._buf.items() if not b]:      # forget people who are gone
                    self._buf.pop(k, None)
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
                    self._res[k] = {"ts": ts, "p_active": 1.0 - p_idle, "probs": p, "top": top, "top_p": float(p[top])}
            dt = time.time() - t0
            self.stats["inferences"] += len(jobs)
            self.stats["batches"] += 1
            self.stats["busy_s"] += dt
            if time.time() - self.stats["printed"] > 30:
                s = self.stats
                print(f"{TAG} {s['inferences']} answers, {1000 * s['busy_s'] / max(1, s['batches']):.0f} ms per batch, "
                      f"{s['inferences'] / max(1, s['batches']):.1f} people per batch, busy {100 * s['busy_s'] / max(1e-9, time.time() - s['since']):.0f}% of the time")
                s["printed"] = time.time()

    # -- the timeline log (one row per new answer, written from FrameLogic.fuse) --
    def log_row(self, row):
        if not self.cfg.log_timeline or self._log_path is None or not self.ok:
            return
        with self._log_lock:
            if self._log_fh is None:
                os.makedirs(os.path.dirname(self._log_path), exist_ok=True)
                self._log_fh = open(self._log_path, "a", newline="", encoding="utf-8", buffering=1)
                self._log_w = csv.writer(self._log_fh)
                if self._log_fh.tell() == 0:
                    self._log_w.writerow(["time", "stream_s", "camera", "key", "operator", "p_active", "vote", "top_class", "top_p",
                                          "logic_working", "fused_working", "mode"])
            self._log_w.writerow(row)

    def class_name(self, i):
        return self.classes[i] if self.classes and i < len(self.classes) else f"class{i}"


# ----------------------------------------------------------------------------- what FrameLogic uses
class VMHandle:
    """One per camera. observe() copies crops, fuse() collects the latest VideoMAE answers, combine() applies the rule."""

    def __init__(self, service, camera_id, always_active_ops, fps_source=None):
        self.svc, self.camera, self.cfg = service, camera_id, service.cfg
        self.always_active_ops = set(always_active_ops)
        self.fps_source = fps_source or (lambda: None)         # returns (frame_idx, fps) for time_source "frames"
        self.mode = self.cfg.mode
        self._last_active = {}                                 # person -> stream time of VideoMAE's last "active" answer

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
        """Collect the latest FRESH VideoMAE answer of every person: p["vm"] = "active" | "idle" | None (no fresh answer).
        Changes no status. The rule is applied by combine(), after your logic's own hold time."""
        ts = self._time(now)
        thr = self.cfg.active_threshold
        for p in persons:
            r = self.svc.result(self.camera, p["key"], ts)
            p["vm_r"], p["vm_ts"], p["vm_text"] = r, ts, None
            if r is None:
                p["vm"] = None
            elif self.cfg.vote == "argmax":
                p["vm"] = "idle" if r["top"] in self.svc.idle_idx else "active"        # the model's choice: idle class = idle, any other class = active
            else:
                p["vm"] = "active" if r["p_active"] >= thr else "idle"

    def decides(self, p):
        """True when VideoMAE has a fresh answer, the mode is 'fuse' AND VideoMAE has no hold (vm_hold_seconds 0): then a person who
        has just appeared does not wait. With a hold (the default 5 s) the usual waiting time stays."""
        return self.mode == "fuse" and p.get("vm") is not None and self.cfg.vm_hold_seconds <= 0

    def combine(self, p, logic_active, now):
        """logic_active = what your logic says (your logic's own hold time already applied: that smoothing is yours and stays).
        Returns whether the operator is active. VideoMAE has no hold time of its own: when it says idle, the result is idle at once.
        No fresh VideoMAE answer, or mode 'shadow': the result is logic_active, exactly as before."""
        vote = p.get("vm")
        if vote is None:
            return logic_active
        # VideoMAE's own hold: an "active" answer counts for vm_hold_seconds, so it must say idle for that long before it counts as idle
        ts, held, hold_left = p["vm_ts"], False, 0.0
        if vote == "active":
            self._last_active[p["key"]] = ts
        elif self.cfg.vm_hold_seconds > 0 and p["key"] in self._last_active:
            since = ts - self._last_active[p["key"]]
            held = since <= self.cfg.vm_hold_seconds                          # the same rule as your logic's hold: active up to and including the hold time
            hold_left = self.cfg.vm_hold_seconds - since
        vm_active = vote == "active" or held
        result = logic_active
        if self.mode == "fuse":
            f = self.cfg.fusion
            if p["op"] in self.always_active_ops and self.cfg.always_active_uses_videomae:
                result = vm_active                            # your logic has no idle for these operators: the result is what VideoMAE gives
            elif f == "and":
                result = logic_active and vm_active          # your table: active only when both say active
            elif f == "videomae":
                result = vm_active                            # the output is VideoMAE's answer
            else:                                             # "or"
                if vm_active:
                    result = True
                elif p["op"] in self.always_active_ops and self.cfg.always_active_uses_videomae:
                    result = False                            # the logic cannot see idle here: VideoMAE decides
        r, svc = p["vm_r"], self.svc
        note = f" (held +{hold_left:.0f}s)" if held else ""                    # VideoMAE says idle, but its hold has not run out yet
        p["vm_text"] = f"logic {int(logic_active)} | VM {vote} ({svc.class_name(r['top'])} {r['top_p']:.2f}){note} -> {'ACTIVE' if result else 'IDLE'}"
        key = (self.camera, p["key"])
        if svc._logged.get(key) != r["ts"]:                   # one row per new answer
            svc._logged[key] = r["ts"]
            svc.log_row([time.strftime("%Y-%m-%d %H:%M:%S"), f"{p['vm_ts']:.2f}", self.camera, p["key"], p["op"], f"{r['p_active']:.3f}", vote,
                         svc.class_name(r["top"]), f"{r['top_p']:.3f}", int(logic_active), int(result), self.mode])
        return result


# ----------------------------------------------------------------------------- start-up (one shared service)
_SERVICE = None
_LOCK = threading.Lock()


def attach(camera_id, always_active_ops=(), fps_source=None, config=None, backend=None):
    """Return a VMHandle for this camera, or None (VideoMAE off, or the model could not be loaded).
    The model is loaded once, by the first camera; every later camera shares it."""
    global _SERVICE
    cfg = VMConfig.from_dict(config if config is not None else CONFIG.get("videomae"))
    if not cfg.enabled:
        return None
    with _LOCK:
        if _SERVICE is None:
            try:
                device = cfg.device
                if device == "auto":
                    import torch
                    device = "cuda:0" if torch.cuda.is_available() else "cpu"
                if backend is None:
                    path = cfg.model if os.path.isabs(cfg.model) else os.path.join(BASE_DIR, cfg.model)
                    if not os.path.exists(path):
                        raise FileNotFoundError(f"model not found: {path}")
                    backend = TorchScriptBackend(path, device, cfg)
                log_path = os.path.join(BASE_DIR, cfg.log_dir, time.strftime("videomae_timeline_%Y%m%d_%H%M%S.csv"))
                _SERVICE = VideoMAEService(cfg, backend, log_path)
                _SERVICE.start()
                atexit.register(_stop_at_exit)          # the thread is stopped and joined when the app exits
            except Exception as exc:  # noqa: BLE001
                print(f"{TAG} NOT started ({type(exc).__name__}: {exc}). The app continues with your logic alone.")
                return None
        svc = _SERVICE
    return VMHandle(svc, camera_id, always_active_ops, fps_source)


def _stop_at_exit():
    if _SERVICE is not None:
        _SERVICE.stop()


def _reset_for_tests():
    global _SERVICE
    if _SERVICE is not None:
        _SERVICE.stop()
    _SERVICE = None