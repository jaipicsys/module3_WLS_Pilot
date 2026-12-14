"""
Conveyor-belt unit counter: towel detector + belt pixel signal, combined so that no unit is missed.

Every finished pack is thrown onto the conveyor belt at the machine inlet (BELT_POLY) and leaves it within
~0.3-1 s. Two independent signals look at that polygon:

  1. DETECTOR (main signal) - the towel model (unit_count.model, classes towel / packed_towel) on the full
     frame. Boxes that overlap the belt polygon are tracked (nearest centre, packs only move towards the
     exit side) so every pack is ONE track, even when two packs are on the belt at the same time.
     A track is a unit as soon as it is confirmed (2 hits with conf >= confirm_conf, or one very sure hit,
     or a pack that sits there for several frames).
  2. BELT PIXEL SIGNAL (safety net) - fraction of the polygon covered by towel-grey pixels that differ from
     an empty-belt background (the old model-free counter). An event = signal above on_thr until it falls
     below off_thr. An event that NO confirmed detector track overlaps is still counted ("pixel" unit),
     unless a person's body (nose / shoulders / hips from pose) was over the belt for most of it.
     A long event (belt stopped, packs piling up) adds +1 for every lasting rise of the signal that the
     detector did not explain.

Things that would double count are guarded against:
  * a detector gap (motion blur) inside one pack: a track lives max_age frames without a box and is revived
    if the pack re-appears where it was while the belt never cleared;
  * a pack seen by both signals: the pixel event is dropped when a confirmed track overlaps it;
  * two back-to-back packs (a gap of 2 frames is normal here) are NOT merged: no time-based merging at all,
    the detector separates them by position, the pixel signal by its drop below off_thr.
"""
from collections import deque

import cv2
import numpy as np

NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 0, 5, 6, 11, 12
BODY_KPTS = (NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
ARM_KPTS = (7, 8, 9, 10)            # elbows, wrists

DEFAULTS = {
    "enabled": True,
    "model": "models/dec10_lt_welspun.pt",
    "classes": ["towel", "packed_towel"],
    "imgsz": 640,                   # full frame at the size the model was trained on (best recall)
    "det_conf": 0.15,               # boxes below this are ignored
    "belt_poly": [[330, 1225], [490, 1215], [490, 1340], [390, 1350], [340, 1290]],
    "belt_box": [300, 1200, 500, 1360],
    "min_overlap": 0.25,            # box area inside the polygon (or the box centre inside it)
    # ---- detector tracks
    "max_dist": 120,                # px, centre jump allowed between two frames of one pack
    "back_tol": 35,                 # px a pack may move back towards the entry side (+x) per frame
    "max_age": 4,                   # frames a track lives on without a box
    "revive_frames": 26,            # a pack re-detected where a track ended (belt not cleared) = same pack
    "revive_dist": 50,
    "confirm_conf": 0.35,           # confirmed: hits >= 2 with max conf >= this ...
    "sure_conf": 0.55,              # ... or one hit >= this ...
    "confirm_hits": 4,              # ... or this many hits at any conf (a pack lying still)
    # ---- belt pixel signal
    "diff_thr": 35, "sat_max": 60, "val_min": 60,
    "on_thr": 0.10, "off_thr": 0.03, "off_frames": 2, "min_frames": 2,
    "bg_every": 5, "bg_samples": 25, "bg_refresh_frames": 300,   # background ready after ~10 s
    "occlusion_margin": 60,         # px around the polygon where a nose/shoulder/hip means "person over belt"
    "arm_margin": 15,               # an elbow/wrist this close to / inside the polygon = arm on the belt
                                    # (a normal throw keeps the hands above the belt's top edge)
    "occlusion_max": 0.3,           # pixel events occluded for more than this part are not counted
    "kpt_conf": 0.4,
    "overlap_pad": 3,               # frames around a pixel event in which a confirmed track explains it
    # ---- belt stopped / pile-up
    "pileup_s": 3.0, "step": 0.10, "step_hold_s": 1.0, "step_gap_s": 2.0,
    "belt_stop_s": 5.0,
}


class _Track:
    __slots__ = ("tid", "cx", "cy", "box", "first", "last", "hits", "max_conf", "confirmed")

    def __init__(self, tid, cx, cy, box, conf, f):
        self.tid, self.cx, self.cy, self.box = tid, cx, cy, box
        self.first = self.last = f
        self.hits, self.max_conf, self.confirmed = 1, conf, False


class BeltUnitCounter:
    def __init__(self, cfg, device="cpu", half=False, fps=13.0, model=None):
        c = dict(DEFAULTS)
        c.update({k: v for k, v in (cfg or {}).items() if not k.startswith("_")})
        self.c = c
        self.fps = float(fps or 13.0)
        self.device, self.half = device, half

        if model is None:
            from ultralytics import YOLO
            model = YOLO(c["model"])
        self.model = model
        names = {int(k): str(v).lower() for k, v in self.model.names.items()}
        want = {str(x).lower() for x in c["classes"]}
        self.class_ids = [k for k, v in names.items() if v in want or str(k) in want]
        if not self.class_ids:
            raise ValueError(f"unit_count.classes {c['classes']} not in the towel model: {names}")

        self.poly = np.asarray(c["belt_poly"], np.int32)
        x0, y0, x1, y1 = c["belt_box"]
        self.box = (x0, y0, x1, y1)
        self.mask_full = None                                    # built on the first frame (frame size)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [self.poly - [x0, y0]], 1)
        self.mask = m.astype(bool)
        self.mask_px = max(1, int(self.mask.sum()))
        m = c["occlusion_margin"]
        self.occl_rect = (x0 - m, y0 - m, x1 + m, y1 + m)
        self.reset_all()

    # ------------------------------------------------------------------ state
    def reset_all(self):
        """Everything, including the total (new shift)."""
        self.total = 0
        self.units = []                       # (frame, source)
        self.reset_motion()
        self.bg = None
        self.bg_buf = deque(maxlen=self.c["bg_samples"])
        self.frame_no = -1

    def reset_motion(self):
        """Forget the packs currently on the belt (stream gap). The total and the background are kept."""
        self.tracks = []                      # alive or recently lost tracks
        self.spans = deque(maxlen=200)        # (first, last) of confirmed tracks, for pixel-event overlap
        self.next_tid = 1
        self.ev = None                        # running pixel event
        self.pending = []                     # finished pixel events waiting a few frames for the detector
        self.sig = None
        self.sig_hist = deque(maxlen=int(self.fps * 3))
        self.last_clear = -10 ** 9            # last frame the pixel signal was below off_thr
        self.occluded = False
        self.dets = []
        self.belt_stopped = False
        self.stops = []
        self.rejected = deque(maxlen=500)     # pixel events not counted (debug / tuning)

    # ------------------------------------------------------------------ main entry
    def update(self, frame, frame_no=None, tracks=None):
        """One frame. tracks = person tracks with 'kpts' (17x3) for the occlusion test. Returns the new units
        of this frame as a list of dicts {frame, source, conf}."""
        self.frame_no = self.frame_no + 1 if frame_no is None else frame_no
        f = self.frame_no
        new = []
        self.occluded = self._person_over_belt(tracks)
        dets = self._detect(frame)
        self.dets = dets
        new += self._update_tracks(dets, f)
        self.sig = self._pixel_signal(frame, f, bool(dets))
        new += self._update_pixel_event(f)
        new += self._decide_pending(f)
        for u in new:
            self.total += 1
            self.units.append((u["frame"], u["source"]))
        return new

    # ------------------------------------------------------------------ detector
    def _detect(self, frame):
        h, w = frame.shape[:2]
        if self.mask_full is None or self.mask_full.shape != (h, w):
            self.mask_full = np.zeros((h, w), np.uint8)
            cv2.fillPoly(self.mask_full, [self.poly], 1)
        r = self.model.predict(frame, imgsz=self.c["imgsz"], conf=self.c["det_conf"], classes=self.class_ids,
                               agnostic_nms=True, device=self.device, verbose=False)[0]
        out = []
        if r.boxes is None or len(r.boxes) == 0:
            return out
        for b, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            sub = self.mask_full[y1:y2, x1:x2]
            if self.mask_full[cy, cx] or sub.mean() >= self.c["min_overlap"]:
                out.append((float(cf), cx, cy, (x1, y1, x2, y2)))
        out.sort(key=lambda d: -d[0])
        return out

    def _update_tracks(self, dets, f):
        c = self.c
        new = []
        alive = [t for t in self.tracks if f - t.last <= c["max_age"]]
        lost = [t for t in self.tracks if c["max_age"] < f - t.last <= c["revive_frames"]]
        used = set()
        for conf, cx, cy, box in dets:
            best, bd = None, None
            for t in alive:
                if t.tid in used:
                    continue
                d = np.hypot(cx - t.cx, cy - t.cy)
                if d <= c["max_dist"] and cx - t.cx <= c["back_tol"] * (f - t.last) and (bd is None or d < bd):
                    best, bd = t, d
            if best is None:
                # same pack again after a detector gap, while the belt never cleared (lying still / blur)
                for t in lost:
                    if (t.tid not in used and t.last > self.last_clear
                            and np.hypot(cx - t.cx, cy - t.cy) <= c["revive_dist"]):
                        best = t
                        break
            if best is None:
                best = _Track(self.next_tid, cx, cy, box, conf, f)
                self.next_tid += 1
                self.tracks.append(best)
            else:
                best.cx, best.cy, best.box, best.last = cx, cy, box, f
                best.hits += 1
                best.max_conf = max(best.max_conf, conf)
            used.add(best.tid)
            if not best.confirmed and (best.max_conf >= c["sure_conf"] or best.hits >= c["confirm_hits"]
                                       or (best.hits >= 2 and best.max_conf >= c["confirm_conf"])):
                best.confirmed = True
                self.spans.append([best.first, best.last, best.tid])
                new.append({"frame": best.first, "source": "detector", "conf": round(best.max_conf, 2)})
        for s in self.spans:                                    # keep the spans of live tracks up to date
            for t in self.tracks:
                if t.tid == s[2]:
                    s[1] = t.last
        self.tracks = [t for t in self.tracks if f - t.last <= c["revive_frames"]]
        return new

    # ------------------------------------------------------------------ belt pixel signal
    def _pixel_signal(self, frame, f, det_on_belt):
        c = self.c
        x0, y0, x1, y1 = self.box
        crop = frame[y0:y1, x0:x1]
        if crop.shape[:2] != self.mask.shape:
            return None
        # empty-belt background = median of belt crops the DETECTOR calls empty (no box, no pack track alive,
        # nobody over the belt). Not judged by the pixel signal itself: a pack lying still at start-up or a
        # lighting change could otherwise lock a wrong background in. Refreshed every bg_refresh_frames.
        empty = (not det_on_belt and not self.occluded
                 and not any(f - t.last <= c["max_age"] for t in self.tracks))
        if f % c["bg_every"] == 0 and empty:
            self.bg_buf.append(crop.copy())
            if self.bg is None and len(self.bg_buf) >= c["bg_samples"]:
                self._rebuild_bg()
        if self.bg is not None and f % c["bg_refresh_frames"] == 0 and len(self.bg_buf) >= c["bg_samples"] // 2:
            self._rebuild_bg()
        if self.bg is None:
            return None
        blur = cv2.GaussianBlur(crop, (5, 5), 0).astype(np.int16)
        diff = np.abs(blur - self.bg).max(axis=2)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        pack = (diff > c["diff_thr"]) & (hsv[..., 1] < c["sat_max"]) & (hsv[..., 2] > c["val_min"]) & self.mask
        return float(pack.sum()) / self.mask_px

    def _rebuild_bg(self):
        bg = np.median(np.stack(self.bg_buf), axis=0).astype(np.uint8)
        self.bg = cv2.GaussianBlur(bg, (5, 5), 0).astype(np.int16)

    def _update_pixel_event(self, f):
        c = self.c
        s = self.sig
        new = []
        if s is None:
            return new
        if s < c["off_thr"]:
            self.last_clear = f
        self.sig_hist.append(s)
        ev = self.ev
        if ev is None:
            if s >= c["on_thr"]:
                self.ev = {"start": f, "end": f, "n": 1, "occl": int(self.occluded), "peak": s, "below": 0,
                           "base": None, "cand": None, "last_step": f, "steps": 0}
            return new
        ev["n"] += 1
        ev["occl"] += int(self.occluded)
        ev["peak"] = max(ev["peak"], s)
        if s < c["off_thr"]:
            ev["below"] += 1
            if ev["below"] >= c["off_frames"]:
                self.pending.append(ev)
                self.ev = None
                if self.belt_stopped:
                    self.stops[-1]["end"] = f
                self.belt_stopped = False
            return new
        ev["below"] = 0
        ev["end"] = f
        dur = (f - ev["start"]) / self.fps
        if dur >= c["belt_stop_s"] and not self.belt_stopped:
            self.belt_stopped = True
            self.stops.append({"start": ev["start"], "end": None})
            print(f"[UNIT] frame={f}: conveyor belt stopped (covered for {dur:.0f}s)", flush=True)
        if dur >= c["pileup_s"]:
            new += self._pileup_step(ev, f)
        return new

    def _pileup_step(self, ev, f):
        """Belt stopped, packs piling up: +1 for each lasting rise of the (1 s median) signal that no new
        detector track explains."""
        c = self.c
        k = max(1, int(self.fps))
        level = float(np.median(list(self.sig_hist)[-k:]))
        if ev["base"] is None or level < ev["base"]:
            ev["base"] = level
        if ev["cand"] is None:
            if level - ev["base"] >= c["step"] and (f - ev["last_step"]) / self.fps >= c["step_gap_s"]:
                ev["cand"] = (f, ev["base"])
            return []
        f0, base = ev["cand"]
        if level < base + 0.8 * c["step"]:
            ev["cand"] = None                                   # did not last
            return []
        if (f - f0) / self.fps < c["step_hold_s"]:
            return []
        ev["cand"], ev["base"], ev["last_step"] = None, level, f
        win = int(1.5 * self.fps)
        explained = any(abs(s[0] - f0) <= win for s in self.spans)
        if explained or self.occluded:
            return []
        ev["steps"] += 1
        return [{"frame": f0, "source": "pixel-step", "conf": round(level, 2)}]

    def _decide_pending(self, f):
        """A finished pixel event no confirmed track overlapped = a pack the detector missed."""
        c = self.c
        new, keep = [], []
        for ev in self.pending:
            if f - ev["end"] < c["overlap_pad"]:
                keep.append(ev)
                continue
            a, b = ev["start"] - c["overlap_pad"], ev["end"] + c["overlap_pad"]
            explained = any(s[0] <= b and s[1] >= a for s in self.spans)
            span = ev["end"] - ev["start"] + 1
            occl = ev["occl"] / max(1, ev["n"])
            if explained or ev["steps"]:
                continue
            if span >= c["min_frames"] and occl <= c["occlusion_max"]:
                new.append({"frame": ev["start"], "source": "pixel", "conf": round(ev["peak"], 2)})
            else:
                self.rejected.append({"start": ev["start"], "end": ev["end"], "peak": round(ev["peak"], 2),
                                      "occluded": round(occl, 2)})
        self.pending = keep
        return new

    # ------------------------------------------------------------------ occlusion
    def _person_over_belt(self, tracks):
        if not tracks:
            return False
        rx0, ry0, rx1, ry1 = self.occl_rect
        for t in tracks:
            kp = t.get("kpts")
            if kp is None:
                continue
            kp = np.asarray(kp, np.float32)
            for i in BODY_KPTS + ARM_KPTS:
                x, y, cf = kp[i]
                if cf >= self.c["kpt_conf"] and rx0 <= x <= rx1 and ry0 <= y <= ry1:
                    margin = self.c["arm_margin"] if i in ARM_KPTS else self.c["occlusion_margin"]
                    if cv2.pointPolygonTest(self.poly, (float(x), float(y)), True) >= -margin:
                        return True
        return False

    # ------------------------------------------------------------------ drawing
    def draw(self, frame, scale=1.0):
        s = frame.shape[0] / 1080.0
        lt = max(1, round(2 * s))
        color = (0, 0, 255) if self.belt_stopped else (0, 255, 255)
        cv2.polylines(frame, [self.poly], True, color, lt, cv2.LINE_AA)
        for t in self.tracks:
            if t.last != self.frame_no:
                continue
            x1, y1, x2, y2 = t.box
            col = (0, 255, 0) if t.confirmed else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, lt)
            cv2.putText(frame, f"U{t.tid} {t.max_conf:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * s, col, lt, cv2.LINE_AA)
        x0, y0 = self.poly[:, 0].min(), self.poly[:, 1].max() + round(30 * s)
        sig = f"{self.sig:.2f}" if self.sig is not None else "-"
        txt = f"UNITS {self.total}   belt {sig}" + ("   OCCLUDED" if self.occluded else "")
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, lt)
        cv2.rectangle(frame, (x0 - 4, y0 - th - 6), (x0 + tw + 4, y0 + base + 2), (0, 0, 0), -1)
        cv2.putText(frame, txt, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 255, 255), lt, cv2.LINE_AA)
        if self.belt_stopped:
            cv2.putText(frame, "CONVEYOR BELT STOPPED", (x0, y0 + round(40 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0 * s, (0, 0, 255), max(2, lt), cv2.LINE_AA)
