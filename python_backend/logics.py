"""
Station logic: operator utilisation = ACTIVE / IDLE / AWAY per P-ID.

  * People + pose come from ONE pose-model inference per frame inside PersonTracker (tracking.person_model):
    each track carries its 17 COCO keypoints ("kpts"). Every P-ID inside the station ROI is an operator of its
    own (operator_id = "P3" in the DB).
  * Towels come from a second, small detector (operator_status.towel_model, classes towel / packed_towel).
  * ACTIVE = a wrist is on a towel: the wrist keypoint, or the hand point just beyond it (along the forearm),
    lies inside a towel / packed_towel box (slightly enlarged). ACTIVE is set at once.
    Fallback when towels are hidden (occlusion) or not detected: hand movement. Elbows + wrists, relative to the
    shoulders, moved at least motion_threshold x torso length within motion_window_seconds, with a wrist below
    the shoulders (working at table height, not touching the face / waving) -> ACTIVE as well.
  * IDLE   = no wrist on a towel for idle_confirm_seconds (10 s) in a row while inside the station ROI.
  * AWAY   = the operator is seen OUTSIDE the station ROI (for away_confirm_seconds), or not seen at all for
             id_grace_seconds. The AWAY row starts when they left.
  * Optional (off by default): VideoMAE (videomae_service.py).
  * Units (config "unit_count", unit_counter.py): towel detector + conveyor-belt pixel signal on belt_poly,
    every unit is one row in unit_count (unit_count_db.add_count). Uses the same towel model instance.
"""
import time
from datetime import datetime
import re

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import operator_db
import unit_count_db
import videomae_service
from config_utils import CONFIG, find_station_for_camera, get_shift_and_break, resolve_model_path
from face_blur import FaceBlurrer
from person_tracking import PersonTracker
from track_people_osnet_frozen import pid_name as tp_name
from unit_counter import BeltUnitCounter

ACTIVE = "active_work"
IDLE = "idle"
AWAY = "away"
REASON_AWAY = "Away"

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_ACTIVE = (0, 200, 0)
COLOR_IDLE = (0, 165, 255)
COLOR_AWAY = (128, 128, 128)
COLOR_PENDING = (200, 200, 200)
COLOR_TRACK = (160, 160, 160)
COLOR_ROI = (255, 255, 0)
COLOR_TOWEL = (255, 0, 255)

# COCO keypoints
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
WRISTS = (9, 10)
ARMS = ((7, 9), (8, 10))        # (elbow, wrist) left / right
SHOULDERS, HIPS = (5, 6), (11, 12)
MOTION_KPTS = (7, 8, 9, 10)     # elbows + wrists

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
        self.present_tv = None      # clock time (tv) this stretch inside the ROI began
        self.last_touch = None      # clock time (tv) a wrist was last on a towel (or the idle timer start)
        self.outside_since = None   # (tv, wall time) first seen outside the station ROI in this stretch
        self.touch = False          # wrist on a towel in the latest frame (overlay / log)
        self.last_seen_tv = None    # clock time (tv) last seen anywhere
        self.at_exit = False        # last seen walking at the edge of the station ROI / frame
        self.feet = []              # (tv, x, y) recent foot positions (walking check)
        self.hist = []              # (tv, elbows/wrists relative to the shoulders, torso length) - hand movement
        self.motion = None          # latest hand movement in torso lengths (None = not enough pose)
        self.why = None             # what made the latest ACTIVE: "wrist on towel" / "hand movement"


class FrameLogic:
    def __init__(self, camera_id):
        self.camera_id = camera_id
        found = find_station_for_camera(camera_id)
        if found is None:
            raise ValueError(f"No station configured for camera '{camera_id}'")
        self.line_id, self.line, self.station_id, self.station = found

        cfg = CONFIG.get("operator_status", {})
        self.kp_conf = cfg.get("pose_kp_conf", 0.4)
        self.idle_confirm = cfg.get("idle_confirm_seconds", 10)
        self.away_confirm = cfg.get("away_confirm_seconds", 2)
        # Leaving the station often means leaving the camera view: somebody last seen within exit_margin_px of
        # the station ROI border (or the frame border) who then vanishes is AWAY after away_confirm_seconds.
        # Vanishing in the middle of the station (hidden behind somebody) still waits id_grace_seconds.
        self.exit_margin = cfg.get("exit_margin_px", 250)
        self.exit_move = cfg.get("exit_move_px", 80)       # ... and walking: feet moved this much in 1.5 s
        self.idle_reason = cfg.get("idle_reason", "Others")
        self.towel_conf = cfg.get("towel_conf", 0.25)
        self.towel_imgsz = cfg.get("towel_imgsz", 960)
        self.towel_margin = cfg.get("towel_box_margin", 0.10)   # enlarge each towel box by this share of its size
        self.hand_extend = cfg.get("hand_extend", 0.35)         # hand point = wrist + this x (wrist - elbow)
        # Hand-movement fallback (towel hidden / not detected)
        self.motion_on = bool(cfg.get("motion_fallback", True))
        self.motion_thr = cfg.get("motion_threshold", 0.25)     # peak-to-peak movement / torso length
        self.motion_window = cfg.get("motion_window_seconds", 2.0)
        self.motion_min_samples = cfg.get("motion_min_samples", 5)
        self.motion_below = cfg.get("motion_wrist_below_shoulder", True)
        self.overlay = str(cfg.get("overlay", "minimal")).lower()
        self.show_skeleton = bool(cfg.get("show_skeleton", True))
        self.show_towels = bool(cfg.get("show_towels", True))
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
        self.tracker.keep_outside = True          # tracks outside the ROI come back flagged: needed for AWAY
        self.station_roi = self.tracker.roi
        self.tracks = []

        # Towel detector (towel / packed_towel)
        if not cfg.get("towel_model"):
            raise ValueError("operator_status.towel_model is not set in config.json")
        self.towel_model = YOLO(resolve_model_path(cfg["towel_model"]))
        names = {int(k): str(v) for k, v in self.towel_model.names.items()}
        want = cfg.get("towel_classes", ["towel", "packed_towel"])
        self.towel_classes = [k for k, v in names.items() if v in want or k in want]
        self.towel_names = names
        self.towel_model(np.zeros((640, 640, 3), np.uint8), imgsz=self.towel_imgsz, device=self.device,
                         verbose=False)                                       # warm-up
        self.towels = np.zeros((0, 6), np.float32)                            # x1 y1 x2 y2 conf cls

        self.state = {}             # "P3" -> OperatorState
        # Clock for idle / away confirmation: "wall" (live camera) or "video" (frame_no / fps). camera_worker
        # sets "video" for an every_frame file test, so 10 s means video seconds even when processing is slower
        # than real time. Database times always stay on the wall clock.
        self.clock = "wall"
        self.frame_no = -1
        self._shift_id = _UNSET
        self._shift_checked = 0.0

        print(f"[INFO] {camera_id}: utilisation per P-ID - ACTIVE = wrist on "
              f"{[names[c] for c in self.towel_classes]} (conf >= {self.towel_conf}), IDLE after "
              f"{self.idle_confirm}s without"
              + (f" (or hand movement >= {self.motion_thr} x torso in {self.motion_window}s)" if self.motion_on else "")
              + f", AWAY = outside the station ROI ({self.away_confirm}s) "
              f"or unseen {self.id_grace}s")

        self.vm = videomae_service.attach(camera_id, always_active_ops=[],
                                          fps_source=lambda: (self.tracker.frame_idx, self.tracker.fps))

        # Unit counting on the conveyor belt (towel detector + belt pixel signal), see unit_counter.py.
        # Same weights as the towel model above -> the loaded model is shared (one copy on the GPU).
        self.units = None
        ucfg = dict(CONFIG.get("unit_count", {}))
        if ucfg.get("enabled", False):
            upath = resolve_model_path(ucfg.get("model") or cfg["towel_model"])
            ucfg["model"] = upath
            shared = self.towel_model if upath == resolve_model_path(cfg["towel_model"]) else None
            self.units = BeltUnitCounter(ucfg, self.device, self.half, fps=self.tracker.fps or 13.0, model=shared)
            print(f"[INFO] {camera_id}: unit counting on the conveyor belt {self.units.c['belt_poly']} "
                  f"(towel model {upath.split('/')[-1]}{' shared' if shared is not None else ''} "
                  f"+ belt pixel signal)")

    # ---------------------------------------------------------------- main entry
    def process(self, frame, tracks=None):
        t0 = time.time()
        now = t0
        self.frame_no += 1
        self._check_shift(now)

        self.tracks = tracks if tracks is not None else self.tracker.update(frame)
        persons, outside = [], []
        for t in self.tracks:
            if t["gid"] <= 0 or t.get("inspection"):
                continue
            p = {"key": f"P{t['gid']}", "op": f"P{t['gid']}", "gid": t["gid"], "box": t["box"],
                 "kpts": t.get("kpts")}
            (outside if t.get("outside") else persons).append(p)

        self._frame_hw = frame.shape[:2]
        self.towels = self._detect_towels(frame)                 # clean frame: before blur / drawing
        for p in persons:
            p["touch"], p["touch_pts"] = self._wrist_on_towel(p)

        tv = self.frame_no / float(self.tracker.fps or 13.0) if self.clock == "video" else now
        if self.vm is not None:
            self.vm.observe(frame, persons, now)
            self.vm.fuse(persons, now)

        self._update_operators(persons, outside, now, tv)
        if self.units is not None:
            self._count_units(frame)                     # clean frame: before blur / drawing
        t1 = time.time()

        if self.face_blur.enabled:
            frame = self.face_blur.apply(frame, self._pose_for_blur(), [t["box"] for t in self.tracks])

        if self.draw:
            self._draw(frame, persons, outside, tv)
        t2 = time.time()

        self._tn = getattr(self, "_tn", 0) + 1
        if self._tn % 100 == 0:
            print(f"[TIME] cam={self.camera_id} towels+status={1000 * (t1 - t0):.0f}ms "
                  f"blur+draw={1000 * (t2 - t1):.0f}ms")
        return frame

    def on_stream_gap(self):
        """The stream dropped: P-IDs are kept (the same people come back after a reconnect). The packs that were
        on the belt are forgotten (the unit total of the shift is kept)."""
        if self.units is not None:
            self.units.reset_motion()

    # ---------------------------------------------------------------- units
    def _count_units(self, frame):
        self.units.fps = float(self.tracker.fps or 13.0)
        try:
            people = getattr(self.tracks, "all_kpts", None)   # everybody, also outside the station ROI
            people = [{"kpts": k} for k in people] if people is not None else self.tracks
            new = self.units.update(frame, self.frame_no, people)
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] {self.camera_id}: unit counter failed: {e}")
            return
        if not new:
            return
        now_dt = datetime.now()
        shift, brk = get_shift_and_break(self.line, now_dt)
        info = {
            "line_id": self.line_id,
            "product_name": self.line.get("product_name"),
            "shift_id": shift["shift_id"] if shift else None,
            "shift_timings": shift["timings"] if shift else None,
            "break_name": brk["break_name"] if brk else None,
            "break_timings": brk["timings"] if brk else None,
            "operation": self.station.get("operation"),
            "station_name": self.station.get("station_name"),
            "cam_id": _cam_number(self.camera_id),
            "plant": CONFIG.get("plant"),
        }
        first = self.units.total - len(new) + 1
        for k, u in enumerate(new):
            print(f"[UNIT] {self.camera_id} frame={self.frame_no:06d} t={self._vtime()} unit #{first + k} "
                  f"(on belt from frame {u['frame']}, {u['source']}, {u['conf']})", flush=True)
        try:
            unit_count_db.add_count(info, len(new), now_dt)
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] unit_count write failed: {e}")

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
            if self.units is not None:
                self.units.reset_all()                   # the on-screen total starts again (DB rows stay)

    # ---------------------------------------------------------------- towels + wrists
    def _detect_towels(self, frame):
        r = self.towel_model(frame, imgsz=self.towel_imgsz, conf=self.towel_conf, classes=self.towel_classes,
                             device=self.device, verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return np.zeros((0, 6), np.float32)
        return np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None],
                               r.boxes.cls.cpu().numpy()[:, None]], axis=1).astype(np.float32)

    def _wrist_on_towel(self, p):
        """(touching, [points that touch]). A point touches when it lies inside a towel box enlarged by
        towel_box_margin. Points: each visible wrist, and the hand point just beyond it along the forearm
        (the keypoint is the wrist joint; the hand holding the towel is a little further)."""
        kp = p.get("kpts")
        if kp is None or not len(self.towels):
            return False, []
        kp = np.asarray(kp, np.float32)
        pts = []
        for e, w in ARMS:
            if kp[w, 2] < self.kp_conf:
                continue
            W = kp[w, :2]
            pts.append(W)
            if self.hand_extend > 0 and kp[e, 2] >= self.kp_conf:
                pts.append(W + self.hand_extend * (W - kp[e, :2]))
        if not pts:
            return False, []
        b = self.towels[:, :4]
        mx = self.towel_margin * (b[:, 2] - b[:, 0])
        my = self.towel_margin * (b[:, 3] - b[:, 1])
        hits = []
        for q in pts:
            inside = ((q[0] >= b[:, 0] - mx) & (q[0] <= b[:, 2] + mx) &
                      (q[1] >= b[:, 1] - my) & (q[1] <= b[:, 3] + my))
            if inside.any():
                hits.append(q)
        return bool(hits), hits

    # ---------------------------------------------------------------- hand movement (fallback)
    def _hand_moving(self, st, p, tv):
        """True when the hands are working although no towel is seen under them: elbows / wrists, relative to
        the shoulder midpoint (so walking or swaying does not count), moved >= motion_threshold x torso length
        (peak-to-peak) in the last motion_window_seconds, and a visible wrist is below the shoulders now."""
        kp = p.get("kpts")
        below = False
        if kp is not None:
            kp = np.asarray(kp, np.float32)
            ok = kp[:, 2] >= self.kp_conf
            sh = [kp[i, :2] for i in SHOULDERS if ok[i]]
            if sh:
                ref = np.mean(sh, axis=0)
                torsos = [np.hypot(*(kp[s, :2] - kp[h, :2])) for s, h in zip(SHOULDERS, HIPS) if ok[s] and ok[h]]
                x1, y1, x2, y2 = p["box"]
                torso = float(np.mean(torsos)) if torsos else 0.35 * float(y2 - y1)
                rel = np.full((len(MOTION_KPTS), 2), np.nan, np.float32)
                for j, k in enumerate(MOTION_KPTS):
                    if ok[k]:
                        rel[j] = kp[k, :2] - ref
                if not np.isnan(rel).all() and torso > 1:
                    st.hist.append((tv, rel, torso))
                below = any(ok[w] and kp[w, 1] > ref[1] for w in WRISTS)
        while st.hist and tv - st.hist[0][0] > self.motion_window:
            st.hist.pop(0)
        if len(st.hist) < self.motion_min_samples:
            st.motion = None
            return False
        rels = np.stack([h[1] for h in st.hist])              # (T, J, 2)
        torso = float(np.median([h[2] for h in st.hist]))
        best = 0.0
        for j in range(rels.shape[1]):
            pts = rels[:, j]
            pts = pts[~np.isnan(pts).any(axis=1)]
            if len(pts) < self.motion_min_samples:
                continue
            # 3-sample median, then the 10-90 % range: one keypoint jumping for a frame (occluded arm) is not
            # movement; a hand really travelling across the table is
            sm = np.stack([np.median(pts[max(0, i - 1):i + 2], axis=0) for i in range(len(pts))])
            lo, hi = np.percentile(sm, 10, axis=0), np.percentile(sm, 90, axis=0)
            best = max(best, float((hi - lo).max()))
        st.motion = best / torso
        return st.motion >= self.motion_thr and (below or not self.motion_below)

    # ---------------------------------------------------------------- active / idle / away
    def _at_exit(self, st, box, tv):
        """Walking out: the box touches the frame border, or the feet are within exit_margin_px of the station
        ROI border AND moved at least exit_move_px in the last 1.5 s (a worker standing at the back of the table
        who is hidden for a moment is not walking, so is not taken as leaving)."""
        x1, y1, x2, y2 = [float(v) for v in box]
        fx, fy = (x1 + x2) / 2, y2
        st.feet.append((tv, fx, fy))
        while st.feet and tv - st.feet[0][0] > 1.5:
            st.feet.pop(0)
        H, W = getattr(self, "_frame_hw", (None, None))
        if W is not None and (x1 <= 5 or y1 <= 5 or x2 >= W - 5 or y2 >= H - 5):
            return True
        if self.station_roi is None:
            return False
        if cv2.pointPolygonTest(self.station_roi, (fx, fy), True) >= self.exit_margin:
            return False
        moved = max(np.hypot(fx - x, fy - y) for _, x, y in st.feet)
        return moved >= self.exit_move

    def _update_operators(self, persons, outside, now, tv):
        """now = wall time (DB rows, id grace), tv = clock of the idle / away confirmation."""
        seen = set()
        for p in persons:                                    # inside the station ROI
            key = p["key"]
            seen.add(key)
            st = self.state.setdefault(key, OperatorState())
            if st.present_since is None:
                st.present_since = now
            st.last_seen = now
            st.last_seen_tv = tv
            st.at_exit = self._at_exit(st, p["box"], tv)
            st.outside_since = None
            st.touch = p["touch"]
            moving = self._hand_moving(st, p, tv) if self.motion_on else False
            p["moving"] = moving
            active = p["touch"] or moving
            why = "wrist on towel" if p["touch"] else "hand movement"
            if st.present_tv is None:                        # (re)entered the station ROI
                st.present_tv = tv
                if st.last_touch is None or st.status in (None, AWAY):
                    st.last_touch = tv                       # idle timer starts when they come in
            if self.vm is not None:
                active = self.vm.combine(p, active, now)
            if active:
                st.last_touch = tv
                st.why = why
                if st.status != ACTIVE:
                    self._commit(key, st, ACTIVE, now)
                continue
            if st.status != IDLE and tv - st.last_touch >= self.idle_confirm:
                self._commit(key, st, IDLE, now)

        for p in outside:                                    # known operator seen outside the station ROI
            key = p["key"]
            seen.add(key)
            st = self.state.setdefault(key, OperatorState())
            st.last_seen = now
            st.last_seen_tv = tv
            st.at_exit = True
            st.present_since = None
            st.present_tv = None
            st.touch = False
            st.hist, st.motion = [], None
            if st.outside_since is None:
                st.outside_since = (tv, now)
            if st.status not in (None, AWAY) and tv - st.outside_since[0] >= self.away_confirm:
                self._commit(key, st, AWAY, st.outside_since[1])

        for key, st in self.state.items():                   # not seen at all
            if key in seen:
                continue
            st.present_since = None
            st.present_tv = None
            st.touch = False
            st.hist, st.motion = [], None
            if st.last_seen is None or st.status in (None, AWAY):
                continue
            walked_out = st.at_exit and st.last_seen_tv is not None and tv - st.last_seen_tv >= self.away_confirm
            if walked_out or now - st.last_seen >= self.id_grace:
                st.away_why = "left the station" if walked_out else f"not seen {self.id_grace}s"
                self._commit(key, st, AWAY, st.last_seen)

    def _commit(self, key, st, state, start_ts):
        if st.since is not None:
            start_ts = max(start_ts, st.since)
        why = ((st.why or "wrist on towel") if state == ACTIVE else
               f"no wrist on towel{' / hand movement' if self.motion_on else ''} for {self.idle_confirm}s"
               if state == IDLE else
               "outside station ROI" if st.outside_since is not None else getattr(st, "away_why", "not seen"))
        print(f"[STATUS] {self.camera_id} frame={self.frame_no:06d} t={self._vtime()} {key}: "
              f"{st.status} -> {state} ({why})", flush=True)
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
        if st is not None and st.status == AWAY:
            return COLOR_AWAY, "AWAY"
        return COLOR_PENDING, "..."

    def _label(self, frame, x1, y1, text, color, s, fs, ft, pad):
        (tw, th), base = cv2.getTextSize(text, FONT, fs, ft)
        bh = th + base + 2 * pad
        top = y1 - bh if y1 - bh >= 0 else y1
        cv2.rectangle(frame, (x1, top), (x1 + tw + 2 * pad, top + bh), color, -1)
        cv2.putText(frame, text, (x1 + pad, top + pad + th), FONT, fs, (0, 0, 0), ft, cv2.LINE_AA)

    def _draw(self, frame, persons, outside, tv):
        h, w = frame.shape[:2]
        s = h / 1080.0
        line_t = max(2, round(3 * s))
        fs, ft = 0.9 * s, max(1, round(2 * s))
        pad = max(4, round(8 * s))

        if self.station_roi is not None:
            cv2.polylines(frame, [self.station_roi], True, COLOR_ROI, line_t)

        if self.show_towels:
            for x1, y1, x2, y2, cf, cl in self.towels:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), COLOR_TOWEL, max(1, round(2 * s)))
                cv2.putText(frame, f"{self.towel_names.get(int(cl), '?')} {cf:.2f}", (int(x1), int(y1) - 4),
                            FONT, 0.55 * s, COLOR_TOWEL, max(1, round(1.5 * s)), cv2.LINE_AA)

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

        shown = {p["gid"] for p in persons} | {p["gid"] for p in outside}
        for t in self.tracks:                              # tracked but without a P-ID yet ("? t5")
            if t["gid"] in shown or t.get("outside"):
                continue
            x1, y1, x2, y2 = map(int, t["box"])
            tag = tp_name(t["gid"]) if t["gid"] > 0 else f"? t{t['lid']}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_TRACK, max(1, round(2 * s)))
            cv2.putText(frame, tag, (x1 + 4, y1 + round(26 * s)), FONT, fs, COLOR_TRACK, ft, cv2.LINE_AA)

        counts = {"ACTIVE": 0, "IDLE": 0, "AWAY": 0}
        for p in persons:
            x1, y1, x2, y2 = map(int, p["box"])
            color, status = self._status_style(p["key"])
            counts[status] = counts.get(status, 0) + 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_t, cv2.LINE_AA)
            self._label(frame, x1, y1, f"{p['key']}  {status}", color, s, fs, ft, pad)
            for q in p.get("touch_pts", []):               # wrist / hand on a towel: yellow ring
                cv2.circle(frame, (int(q[0]), int(q[1])), max(6, round(12 * s)), (0, 255, 255), max(2, round(3 * s)))
            st = self.state.get(p["key"])
            if p.get("touch"):
                txt = "on towel"
            elif p.get("moving"):
                txt = "hands moving"
            elif st is not None and st.last_touch is not None and st.status != IDLE:
                txt = f"idle in {max(0.0, self.idle_confirm - (tv - st.last_touch)):.0f}s"
            else:
                txt = ""
            if txt:
                cv2.putText(frame, txt, (x1 + pad, y2 - pad), FONT, 0.8 * s, color, ft, cv2.LINE_AA)

        for p in outside:                                  # known operators outside the station ROI
            x1, y1, x2, y2 = map(int, p["box"])
            color, status = self._status_style(p["key"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_AWAY, max(1, round(2 * s)), cv2.LINE_AA)
            self._label(frame, x1, y1, f"{p['key']}  {'AWAY' if status == 'AWAY' else 'leaving'}",
                        COLOR_AWAY, s, fs, ft, pad)
        counts["AWAY"] = sum(1 for st in self.state.values() if st.status == AWAY)

        if self.overlay == "full":
            self.tracker.draw_debug(frame, self.tracks)

        if self.units is not None:
            self.units.draw(frame)

        # top-left panel: frame number / video time and the status counts
        lines = [f"Frame {self.frame_no}   t={self._vtime()}",
                 f"ACTIVE {counts['ACTIVE']}   IDLE {counts['IDLE']}   AWAY {counts['AWAY']}"]
        if self.units is not None:
            lines.append(f"UNITS {self.units.total}" + ("   BELT STOPPED" if self.units.belt_stopped else ""))
        (_, th), base = cv2.getTextSize("Ag", FONT, fs, ft)
        lh = th + base + pad
        pw = max(cv2.getTextSize(t, FONT, fs, ft)[0][0] for t in lines) + 2 * pad
        x0, y0 = pad, pad
        y1 = y0 + lh * len(lines) + pad
        roi = frame[y0:y1, x0:x0 + pw]
        frame[y0:y1, x0:x0 + pw] = cv2.addWeighted(roi, 0.3, np.zeros_like(roi), 0.7, 0)
        for i, t in enumerate(lines):
            cv2.putText(frame, t, (x0 + pad, y0 + pad + th + i * lh), FONT, fs, (255, 255, 255), ft, cv2.LINE_AA)
