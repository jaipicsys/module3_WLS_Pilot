"""
Station logic: who is WORKING (ACTIVE) or IDLE, from pose -- same tracking as reid_standalone.

  * People + pose come from ONE yolo11s-pose inference per frame inside PersonTracker (tracking.person_model):
    each track carries its 17 COCO keypoints ("kpts"). No second pose model, no per-operator crops.
  * Every P-ID inside the station ROI is an operator of its own (operator_id = "P3" in the DB). There are no
    seat ROIs / binding any more.
  * WORKING vs IDLE = arm motion: how far the elbows and wrists moved over the last motion_window_seconds,
    measured relative to the shoulders (so walking alone is not "working") and divided by the person's torso
    length (so near and far people are judged alike).
        motion >= motion_threshold  -> ACTIVE at once
        motion <  motion_threshold  -> IDLE, but only after idle_confirm_seconds of continuous stillness
        too few good keypoints      -> no decision this frame, the current status is held
  * Not seen: the status is held for id_grace_seconds, then AWAY from the moment the P-ID was last seen.
  * Optional (off by default): VideoMAE (videomae_service.py). Unit counting is not part of this logic for now.
"""
import time
from collections import deque
from datetime import datetime
import re

import cv2
import numpy as np
import torch

import operator_db
import videomae_service
from config_utils import CONFIG, find_station_for_camera, get_shift_and_break
from face_blur import FaceBlurrer
from person_tracking import PersonTracker
from track_people_osnet_frozen import pid_name as tp_name

ACTIVE = "active_work"
IDLE = "idle"
AWAY = "away"
REASON_AWAY = "Away"

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_ACTIVE = (0, 200, 0)
COLOR_IDLE = (0, 165, 255)
COLOR_PENDING = (200, 200, 200)
COLOR_TRACK = (160, 160, 160)
COLOR_ROI = (255, 255, 0)

# COCO keypoints
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
WRISTS = (9, 10)

_UNSET = object()


def _cam_number(camera_id):
    digits = re.sub(r"\D", "", str(camera_id))
    return int(digits) if digits else None


class OperatorState:
    def __init__(self):
        self.status = None
        self.since = None
        self.segment_id = None
        self.candidate = None
        self.candidate_since = None
        self.last_seen = None
        self.present_since = None
        self.motion = None          # last motion value (for the overlay / log)
        self.hist = deque()         # (t, rel joint xy (J,2) with NaN for weak points, torso length)


class FrameLogic:
    def __init__(self, camera_id):
        self.camera_id = camera_id
        found = find_station_for_camera(camera_id)
        if found is None:
            raise ValueError(f"No station configured for camera '{camera_id}'")
        self.line_id, self.line, self.station_id, self.station = found

        cfg = CONFIG.get("operator_status", {})
        self.kp_conf = cfg.get("pose_kp_conf", 0.4)
        self.motion_kpts = list(cfg.get("motion_keypoints", [7, 8, 9, 10]))   # elbows + wrists
        self.motion_window = cfg.get("motion_window_seconds", 2.0)
        self.motion_thr = cfg.get("motion_threshold", 0.15)
        self.min_samples = cfg.get("motion_min_samples", 5)
        self.idle_confirm = cfg.get("idle_confirm_seconds", 5)
        self.idle_reason = cfg.get("idle_reason", "Others")
        self.overlay = str(cfg.get("overlay", "minimal")).lower()
        self.show_skeleton = bool(cfg.get("show_skeleton", True))
        self.debug_motion = bool(cfg.get("debug_motion", True))
        self.draw = CONFIG.get("enable_display", False)
        self.face_blur = FaceBlurrer(CONFIG.get("face_blur", {}))

        tcfg = CONFIG.get("tracking", {})
        self.id_grace = tcfg.get("id_grace_seconds", 30)
        self.reset_on_shift = tcfg.get("reset_on_shift_change", True)

        device = CONFIG.get("device", "auto")
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device, self.half = device, device != "cpu"
        print(f"[INFO] {camera_id}: running on {self.device}")

        # Same tracker as reid_standalone/run_video.py: PersonTracker(camera, device, half, roi=station ROI)
        roi = self.station.get("roi")
        self.tracker = PersonTracker(camera_id, self.device, self.half, roi=roi)
        self.station_roi = self.tracker.roi
        self.tracks = []

        self.state = {}             # "P3" -> OperatorState
        # Clock for the motion window / idle confirmation: "wall" (live camera) or "video" (frame_no / fps).
        # camera_worker sets "video" for an every_frame file test, so 2 s / 5 s mean video seconds even when
        # processing is slower than real time. Database times always stay on the wall clock.
        self.clock = "wall"
        self.frame_no = -1
        self._shift_id = _UNSET
        self._shift_checked = 0.0

        print(f"[INFO] {camera_id}: pose WORKING/IDLE for every P-ID in the station ROI - motion of keypoints "
              f"{self.motion_kpts} over {self.motion_window}s >= {self.motion_thr} x torso -> ACTIVE, "
              f"IDLE after {self.idle_confirm}s still")

        self.vm = videomae_service.attach(camera_id, always_active_ops=[],
                                          fps_source=lambda: (self.tracker.frame_idx, self.tracker.fps))

    # ---------------------------------------------------------------- main entry
    def process(self, frame, tracks=None):
        t0 = time.time()
        now = t0
        self.frame_no += 1
        self._check_shift(now)

        self.tracks = tracks if tracks is not None else self.tracker.update(frame)
        persons = [
            {"key": f"P{t['gid']}", "op": f"P{t['gid']}", "gid": t["gid"], "box": t["box"], "kpts": t.get("kpts")}
            for t in self.tracks
            if t["gid"] > 0 and not t.get("outside") and not t.get("inspection")
        ]
        tv = self.frame_no / float(self.tracker.fps or 13.0) if self.clock == "video" else now
        for p in persons:
            st = self.state.setdefault(p["key"], OperatorState())
            p["motion"] = self._motion(st, p, tv)

        if self.vm is not None:
            self.vm.observe(frame, persons, now)       # clean crops: before blur / drawing
            self.vm.fuse(persons, now)

        self._update_operators(persons, now, tv)
        t1 = time.time()

        if self.face_blur.enabled:
            frame = self.face_blur.apply(frame, self._pose_for_blur(), [t["box"] for t in self.tracks])

        if self.draw:
            self._draw(frame, persons)
        t2 = time.time()

        self._tn = getattr(self, "_tn", 0) + 1
        if self._tn % 100 == 0:
            print(f"[TIME] cam={self.camera_id} status={1000 * (t1 - t0):.0f}ms "
                  f"blur+draw={1000 * (t2 - t1):.0f}ms")
        return frame

    def on_stream_gap(self):
        """The stream dropped: P-IDs are kept (the same people come back after a reconnect)."""

    def reset_identities(self):
        """Forget all P-IDs. Open status rows are closed first (the same P-ID may be a different person next)."""
        now = time.time()
        for key, st in self.state.items():
            if st.segment_id is not None and st.since is not None:
                try:
                    operator_db.close_segment(st.segment_id, self._iso(now), now - st.since)
                except Exception as e:  # noqa: BLE001
                    print(f"[ERROR] closing {key} failed: {e}")
        self.state = {}
        self.tracker.reset()
        print(f"[BIND] {self.camera_id}: all P-IDs cleared")

    def _check_shift(self, now):
        """New shift = new people: the closed set of P-IDs starts again."""
        if not self.reset_on_shift or now - self._shift_checked < 5:
            return
        self._shift_checked = now
        shift, _ = get_shift_and_break(self.line, datetime.now())
        sid = shift["shift_id"] if shift else None
        if self._shift_id is _UNSET:
            self._shift_id = sid
            return
        if sid != self._shift_id:
            print(f"[BIND] {self.camera_id}: shift {self._shift_id} -> {sid}")
            self._shift_id = sid
            self.reset_identities()

    # ---------------------------------------------------------------- pose -> motion
    def _motion(self, st, p, now):
        """Arm motion over the last motion_window seconds, in torso lengths. None = not enough pose."""
        kp = p.get("kpts")
        if kp is not None:
            kp = np.asarray(kp, np.float32)
            ok = kp[:, 2] >= self.kp_conf
            sh = [kp[i, :2] for i in (L_SHOULDER, R_SHOULDER) if ok[i]]
            if sh:
                ref = np.mean(sh, axis=0)
                torsos = [np.hypot(*(kp[s, :2] - kp[h, :2])) for s, h in ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP))
                          if ok[s] and ok[h]]
                x1, y1, x2, y2 = p["box"]
                torso = float(np.mean(torsos)) if torsos else 0.35 * float(y2 - y1)
                rel = np.full((len(self.motion_kpts), 2), np.nan, np.float32)
                for j, k in enumerate(self.motion_kpts):
                    if ok[k]:
                        rel[j] = kp[k, :2] - ref
                if not np.isnan(rel).all() and torso > 1:
                    st.hist.append((now, rel, torso))
        while st.hist and now - st.hist[0][0] > self.motion_window:
            st.hist.popleft()
        if len(st.hist) < self.min_samples:
            st.motion = None
            return None
        rels = np.stack([h[1] for h in st.hist])              # (T, J, 2)
        torso = float(np.median([h[2] for h in st.hist]))
        best = 0.0
        for j in range(rels.shape[1]):
            pts = rels[:, j]
            pts = pts[~np.isnan(pts).any(axis=1)]
            if len(pts) >= 3:
                best = max(best, float(np.ptp(pts, axis=0).max()))
        st.motion = best / torso
        return st.motion

    # ---------------------------------------------------------------- active / idle / away
    def _update_operators(self, persons, now, tv):
        """now = wall time (DB rows, id grace), tv = clock of the motion window / idle confirmation."""
        seen = set()
        for p in persons:
            key = p["key"]
            seen.add(key)
            st = self.state.setdefault(key, OperatorState())
            if st.present_since is None:
                st.present_since = now
            st.last_seen = now
            m = p["motion"]
            if m is None:
                continue                                   # no reliable pose: hold the current status
            active = m >= self.motion_thr
            if self.vm is not None:
                active = self.vm.combine(p, active, now)
            self._update_status(key, st, ACTIVE if active else IDLE, now, tv)

        for key, st in self.state.items():
            if key in seen:
                continue
            st.present_since = None
            st.candidate = None
            st.hist.clear()
            if (st.last_seen is not None and now - st.last_seen >= self.id_grace
                    and st.status is not None and st.status != AWAY):
                self._commit(key, st, AWAY, st.last_seen)

    def _update_status(self, key, st, raw, now, tv):
        """ACTIVE is committed at once; IDLE only after idle_confirm seconds of continuous idle frames."""
        if raw == ACTIVE:
            st.candidate = None
            if st.status != ACTIVE:
                self._commit(key, st, ACTIVE, now)
            return
        if st.status == IDLE:
            st.candidate = None
            return
        if st.candidate != IDLE:
            st.candidate, st.candidate_since = IDLE, tv
            return
        if tv - st.candidate_since >= self.idle_confirm:
            self._commit(key, st, IDLE, now)

    def _commit(self, key, st, state, start_ts):
        if st.since is not None:
            start_ts = max(start_ts, st.since)
        m = f"{st.motion:.2f}" if st.motion is not None else "-"
        print(f"[STATUS] {self.camera_id} frame={self.frame_no:06d} t={self._vtime()} {key}: "
              f"{st.status} -> {state} (motion {m}, threshold {self.motion_thr})", flush=True)
        reason = REASON_AWAY if state == AWAY else self.idle_reason if state == IDLE else None
        try:
            if st.segment_id is not None:
                operator_db.close_segment(st.segment_id, self._iso(start_ts), start_ts - st.since)
            st.segment_id = operator_db.open_segment(
                self._build_row(state, reason, datetime.fromtimestamp(start_ts), key))
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] operator_status write failed: {e}")
        st.status, st.since, st.candidate = state, start_ts, None

    @staticmethod
    def _iso(ts):
        return datetime.fromtimestamp(ts).isoformat(sep=" ", timespec="seconds")

    def _vtime(self):
        t = max(0, self.frame_no) / float(getattr(self.tracker, "fps", None) or 13.0)
        return f"{int(t // 60):02d}:{t % 60:04.1f}"

    def _build_row(self, state, reason, start_dt, operator_id):
        shift, brk = get_shift_and_break(self.line, start_dt)
        return {
            "line_id": self.line_id,
            "product_name": self.line.get("product_name"),
            "shift_id": shift["shift_id"] if shift else None,
            "shift_timings": shift["timings"] if shift else None,
            "break_name": brk["break_name"] if brk else None,
            "break_timings": brk["timings"] if brk else None,
            "operation": self.station.get("operation"),
            "station_name": self.station.get("station_name"),
            "cam_id": _cam_number(self.camera_id),
            "start_time": self._iso(start_dt.timestamp()),
            "status": state,
            "reasons": reason,
            "operator_id": operator_id,
            "plant": CONFIG.get("plant"),
        }

    # ---------------------------------------------------------------- drawing
    def _pose_for_blur(self):
        """(boxes, kxy, kconf) of the tracked people, for face_blur: the tracker's own pose, no extra model."""
        with_kp = [t for t in self.tracks if t.get("kpts") is not None]
        if not with_kp:
            return None
        kp = np.stack([np.asarray(t["kpts"], np.float32) for t in with_kp])
        return np.stack([np.asarray(t["box"], np.float32) for t in with_kp]), kp[:, :, :2], kp[:, :, 2]

    def _status_style(self, key):
        st = self.state.get(key)
        if st is not None and st.status == ACTIVE:
            return COLOR_ACTIVE, "ACTIVE"
        if st is not None and st.status == IDLE:
            return COLOR_IDLE, "IDLE"
        return COLOR_PENDING, "..."

    def _draw(self, frame, persons):
        h, w = frame.shape[:2]
        s = h / 1080.0
        line_t = max(2, round(3 * s))
        fs, ft = 0.9 * s, max(1, round(2 * s))
        pad = max(4, round(8 * s))

        if self.station_roi is not None:
            cv2.polylines(frame, [self.station_roi], True, COLOR_ROI, line_t)

        if self.show_skeleton:
            for t in self.tracks:
                kp = t.get("kpts")
                if kp is None or t.get("outside"):
                    continue
                pts = [(int(x), int(y)) if c >= self.kp_conf else None for x, y, c in kp]
                for a, b in SKELETON:
                    if pts[a] and pts[b]:
                        cv2.line(frame, pts[a], pts[b], (255, 200, 0), max(1, round(2 * s)), cv2.LINE_AA)
                for i, pt in enumerate(pts):
                    if pt:
                        cv2.circle(frame, pt, max(2, round(4 * s)), (0, 0, 255) if i in WRISTS else (0, 255, 0), -1)

        shown = {p["gid"] for p in persons}
        for t in self.tracks:                              # tracked but without a P-ID yet ("? t5")
            if t["gid"] in shown or t.get("outside"):
                continue
            x1, y1, x2, y2 = map(int, t["box"])
            tag = tp_name(t["gid"]) if t["gid"] > 0 else f"? t{t['lid']}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_TRACK, max(1, round(2 * s)))
            cv2.putText(frame, tag, (x1 + 4, y1 + round(26 * s)), FONT, fs, COLOR_TRACK, ft, cv2.LINE_AA)

        n_act = n_idle = 0
        for p in persons:
            x1, y1, x2, y2 = map(int, p["box"])
            color, status = self._status_style(p["key"])
            n_act += status == "ACTIVE"
            n_idle += status == "IDLE"
            label = f"{p['key']}  {status}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_t, cv2.LINE_AA)
            (tw, th), base = cv2.getTextSize(label, FONT, fs, ft)
            bh = th + base + 2 * pad
            top = y1 - bh if y1 - bh >= 0 else y1
            cv2.rectangle(frame, (x1, top), (x1 + tw + 2 * pad, top + bh), color, -1)
            cv2.putText(frame, label, (x1 + pad, top + pad + th), FONT, fs, (0, 0, 0), ft, cv2.LINE_AA)
            if self.debug_motion:
                m = p.get("motion")
                txt = f"m={m:.2f}" if m is not None else "m=- (no pose)"
                cv2.putText(frame, txt, (x1 + pad, y2 - pad), FONT, 0.8 * s, color, ft, cv2.LINE_AA)
            if p.get("vm_text"):
                cv2.putText(frame, p["vm_text"], (x1 + pad, y2 + round(28 * s)), FONT, 0.7 * s, (255, 255, 255), ft)

        if self.overlay == "full":
            self.tracker.draw_debug(frame, self.tracks)

        # top-left panel: frame number / video time and the status counts
        lines = [f"Frame {self.frame_no}   t={self._vtime()}",
                 f"ACTIVE {n_act}   IDLE {n_idle}   (motion thr {self.motion_thr})"]
        (_, th), base = cv2.getTextSize("Ag", FONT, fs, ft)
        lh = th + base + pad
        pw = max(cv2.getTextSize(t, FONT, fs, ft)[0][0] for t in lines) + 2 * pad
        x0, y0 = pad, pad
        y1 = y0 + lh * len(lines) + pad
        roi = frame[y0:y1, x0:x0 + pw]
        frame[y0:y1, x0:x0 + pw] = cv2.addWeighted(roi, 0.3, np.zeros_like(roi), 0.7, 0)
        for i, t in enumerate(lines):
            cv2.putText(frame, t, (x0 + pad, y0 + pad + th + i * lh), FONT, fs, (255, 255, 255), ft, cv2.LINE_AA)
