import re
import time
from datetime import datetime

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import operator_db
import unit_count_db
import videomae_service
from box_counter import PickCounter
from config_utils import (
    CONFIG,
    find_station_for_camera,
    get_shift_and_break,
    resolve_model_path,
)
from person_tracking import PersonTracker
from track_people_osnet_frozen import pid_name as tp_name  # P3 for operators, I1 for inspection persons
from track_people_osnet_frozen import iou_matrix as _iou_matrix
from face_blur import FaceBlurrer

ACTIVE = "active_work"
IDLE = "idle"
AWAY = "away"

REASON_AWAY = "Away"

# COCO keypoints: left wrist, right wrist
WRISTS = [9, 10]

FONT = cv2.FONT_HERSHEY_SIMPLEX

OBJECT_COLORS = {
    "towel": (255, 160, 0),
    "closed_box": (0, 165, 255),
    "box_with_towel": (0, 200, 255),
    "trolly_box": (255, 120, 0),
    "yellow_person": (0, 255, 255),
}
# "two" and "four" (the box-count value classes) get their own bright, easy-to-tell-apart colours, used
# only when box_debug is on -- so a saved clip or screenshot shows plainly which box is which class, and
# whether it overlaps the yellow person enough to be counted (a thick box = yes, thin = no).
BOX_VALUE_COLORS = {"two": (255, 80, 0), "four": (0, 0, 255)}  # BGR: "two" blue-orange, "four" red

COLOR_ACTIVE = (0, 200, 0)
COLOR_IDLE = (0, 165, 255)
COLOR_AWAY = (60, 60, 255)
COLOR_SEAT = (0, 255, 255)
COLOR_BOUND_ROI = (150, 150, 150)
COLOR_PENDING = (200, 200, 200)
COLOR_DEBUG = (255, 255, 255)
COLOR_NO_POSE = (130, 130, 130)
COLOR_YELLOW = (0, 255, 255)
COLOR_TRACK = (170, 170, 170)

_UNSET = object()

LOGICS = {
    "wrist_on_towel": {
        "method": "_logic_wrist_on_towel",
        "needs_pose": True,
        "idle_reason": "Waiting for materials",
    },
    "wrist_on_towel_or_box": {
        "method": "_logic_wrist_on_towel_or_box",
        "needs_pose": True,
        "idle_reason": "Waiting for materials",
    },
    "box_with_towel_overlap": {
        "method": "_logic_box_with_towel_overlap",
        "needs_pose": False,
        "idle_reason": "Others",
    },
    "always_active": {
        "method": "_logic_always_active",
        "needs_pose": False,
        "idle_reason": None,
    },
    "box_near": {
        "method": "_logic_box_near",
        "needs_pose": False,
        "idle_reason": "Waiting for box",
    },
}


def _cam_number(camera_id):
    digits = re.sub(r"\D", "", str(camera_id))
    return int(digits) if digits else None


def _poly(points):
    return np.array(points, dtype=np.int32).reshape(-1, 1, 2)


def _inside(poly, point):
    return cv2.pointPolygonTest(
        poly, (float(point[0]), float(point[1])), False
    ) >= 0


def _overlap_ratio(person_box, obj_box):
    """Share of obj_box that lies inside person_box (0..1)."""
    ix1 = max(person_box[0], obj_box[0])
    iy1 = max(person_box[1], obj_box[1])
    ix2 = min(person_box[2], obj_box[2])
    iy2 = min(person_box[3], obj_box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1.0, (obj_box[2] - obj_box[0]) * (obj_box[3] - obj_box[1]))
    return inter / area


def _boxes_touch(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


class OperatorState:
    def __init__(self):
        self.status = None
        self.since = None
        self.segment_id = None
        self.candidate = None
        self.candidate_since = None
        self.last_seen = None
        self.last_touch = None
        self.present_since = None


class OperatorBinding:
    """Which P-ID uses this operator's logic. Decided once, from the ROI."""

    def __init__(self):
        self.gid = None          # P-ID that uses this operator's logic (None = not decided)
        self.cand = None         # P-ID being timed inside the ROI
        self.cand_since = None
        self.cand_last = None


class FrameLogic:
    """
    1. Operators = tracked people (P-IDs) -> ACTIVE / IDLE / AWAY.
       The operator ROIs are used ONLY at the start: the P-ID that settles in
       OP1's ROI (same ID for bind_seconds) gets OP1's logic, for the rest of
       the shift, wherever it moves. operator_status.operator_id = the P-ID
       ("P2"), not the operator name.
       If the P-ID is not seen (ID switch, occlusion), its status is held for
       id_grace_seconds (30 s). Back within that time -> continues. Not back
       -> AWAY from the moment it was last seen.
    2. Units: the yellow person overlaps a closed box -> +1 (no pose).
    """

    def __init__(self, camera_id):
        self.camera_id = camera_id

        found = find_station_for_camera(camera_id)
        if found is None:
            raise ValueError(f"No station configured for camera '{camera_id}'")
        self.line_id, self.line, self.station_id, self.station = found

        cfg = CONFIG.get("operator_status", {})
        self.person_conf = cfg.get("person_conf", 0.3)
        self.pose_conf = cfg.get("pose_conf", 0.5)
        self.wrist_conf = cfg.get("wrist_conf", 0.3)
        self.pose_min_kp = cfg.get("pose_min_keypoints", 6)
        # "crop" (default): pose on a padded crop per operator that needs it.
        # "full_frame": one pose pass on the whole frame, matched to every operator by IoU.
        self.pose_mode = str(cfg.get("pose_mode", "crop")).lower()
        self.pose_match_iou = cfg.get("pose_match_iou", 0.3)
        self.pose_kp_conf = cfg.get("pose_kp_conf", 0.4)
        self.towel_name = cfg.get("towel_class", "Towel").lower()
        self.towel_conf = cfg.get("towel_conf", 0.3)
        self.towel_margin = cfg.get("towel_margin", 0.05)
        self.bwt_name = cfg.get("box_with_towel_class", "box_with_towel").lower()
        self.bwt_conf = cfg.get("box_with_towel_conf", 0.3)
        self.overlap_min = cfg.get("box_overlap_min", 0.05)
        self.near_names = [n.lower() for n in
                           cfg.get("near_box_classes", ["Closed_Box", "box_with_towel"])]
        self.near_conf = cfg.get("near_box_conf", 0.3)
        self.near_margin = cfg.get("near_box_margin", 0.3)
        self.wobj_names = [n.lower() for n in
                           cfg.get("wrist_box_classes", ["box_with_towel", "Closed_Box"])]
        self.wobj_conf = cfg.get("wrist_box_conf", 0.3)
        self.hold = cfg.get("active_hold_seconds", 3)
        self.debounce = cfg.get("debounce_seconds", 0)
        # ACTIVE -> IDLE only after the idle condition has lasted this long; IDLE -> ACTIVE is immediate.
        self.idle_confirm = cfg.get("idle_confirm_seconds", 5)
        self.away_seconds = cfg.get("away_seconds", 5)
        self.debug_draw = cfg.get("debug_draw", False)
        # "minimal" (default): operator status boxes + units counter only. "full": every debug annotation.
        self.overlay = str(cfg.get("overlay", "minimal")).lower()
        # Head blur on the output video (config.json -> "face_blur"); reuses the full-frame pose pass
        self.face_blur = FaceBlurrer(CONFIG.get("face_blur", {}))
        self._pose_all = None
        self.ignore_names = [n.lower() for n in cfg.get("ignore_classes", [])]
        self.draw = CONFIG.get("enable_display", False)

        # ---- ID binding ----
        tcfg = CONFIG.get("tracking", {})
        self.bind_seconds = tcfg.get("bind_seconds", 5)
        self.bind_gap = tcfg.get("bind_gap_seconds", 2)
        self.id_grace = max(tcfg.get("id_grace_seconds", 30), self.away_seconds)
        self.reset_on_shift = tcfg.get("reset_on_shift_change", True)

        # ---- operators ----
        self.ops = {}
        for oid, o in self.station.get("operators", {}).items():
            if not o.get("enabled", True):
                continue
            if len(o.get("roi") or []) < 3:
                print(f"[WARNING] {camera_id}: {oid} has no ROI, skipped")
                continue
            logic = o.get("logic", "wrist_on_towel")
            if logic not in LOGICS:
                raise ValueError(f"{oid}: unknown logic '{logic}'. Available: {list(LOGICS)}")
            spec = LOGICS[logic]
            self.ops[oid] = {
                "roi": _poly(o["roi"]),
                "centre": np.array(o["roi"], dtype=float).mean(axis=0),
                "logic": getattr(self, spec["method"]),
                "logic_name": logic,
                "needs_pose": spec["needs_pose"],
                "idle_reason": spec["idle_reason"],
                "wrist_conf": o.get("wrist_conf", self.wrist_conf),
                "towel_margin": o.get("towel_margin", self.towel_margin),
                "overlap_min": o.get("box_overlap_min", self.overlap_min),
                "pose_min_kp": o.get("pose_min_keypoints", self.pose_min_kp),
                "near_margin": o.get("near_box_margin", self.near_margin),
                "hold": o.get("active_hold_seconds", self.hold),
            }
        if not self.ops:
            raise ValueError(f"Station {self.station_id}: no enabled operators")

        # ---- unit counting (no person/pose check any more: see _count_units) ----
        # person_class / person_conf / overlap_min no longer gate a count -- ANY detected "two"/"four"
        # box counts on its own, whoever (if anyone) is holding it. They are still read here only so an
        # existing config does not error; yellow_name/yellow_conf are otherwise unused now.
        bc = self.station.get("box_count") or {}
        self.yellow_name = bc.get("person_class", "Yellow_Person").lower()
        self.yellow_conf = bc.get("person_conf", 0.4)
        box_classes_cfg = bc.get("box_classes", ["Closed_Box"])
        if isinstance(box_classes_cfg, dict):                              # {"two": 2, "four": 4}: each class's unit value
            self.box_values = {str(k).lower(): v for k, v in box_classes_cfg.items()}
        else:                                                              # a plain list (older configs): each box is worth 1
            self.box_values = {str(k).lower(): 1 for k in box_classes_cfg}
        self.box_names = list(self.box_values)
        self.box_conf = bc.get("box_conf", 0.4)
        self.pick_overlap_min = bc.get("overlap_min", 0.1)
        self.box_debug = bool(bc.get("debug", False))
        # Rule 1: a "two"/"four" box only counts when it sits INSIDE a trolley (share of the box's area
        # inside the trolley box >= trolley_overlap_min); anything outside a trolley is a false detection.
        # Rule 2: when no trolley has been in the station ROI for trolley_gone_seconds, the trolley has
        # left: the counter state is reset, so the next trolley's first reading counts in full (4 -> +4).
        self.trolley_name = str(bc.get("trolley_class", "Trolly_Box")).lower()
        self.trolley_conf = bc.get("trolley_conf", 0.4)
        self.trolley_overlap_min = bc.get("trolley_overlap_min", 0.5)
        self.trolley_gone_s = bc.get("trolley_gone_seconds", 3)
        self.count_roi = _poly(self.station["roi"]) if len(self.station.get("roi") or []) >= 3 else None
        self._trolley_seen_frame = None   # last frame a trolley was inside the station ROI (None = none yet / gone)
        self._trolley_present = False

        self.counter = PickCounter(
            overlap_frames=bc.get("overlap_frames", 5),
            release_s=bc.get("release_s", 2),
            max_value=max(self.box_values.values()) if self.box_values else None,
        )
        self._cin = {"yellow": [], "boxes": [], "trolleys": []}
        self._pick = None
        # ---- box-count debugging (box_count.debug = true): frame-numbered log + video annotation ----
        self.frame_no = -1            # 0-based index of the frame being processed (= source frame in every_frame mode)
        self._last_read_sig = None    # what was read last frame: a log line is printed only when it changes
        self._count_flash = None      # (frame_no, units, reason) of the last count, shown on the video for ~2 s

        # ---- device ----
        device = CONFIG.get("device", "auto")
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.half = self.device != "cpu"
        print(f"[INFO] {camera_id}: running on {self.device}")

        # ---- models ----
        op_cfg = CONFIG["operations"][self.station["operation"]]
        self.det_conf = op_cfg.get("conf_thresh", 0.6)
        # operations.<op>.imgsz: detector input size (multiple of 32). Not set = model's own (training) size.
        self.det_imgsz = op_cfg.get("imgsz")
        self.detect_conf = min(
            self.det_conf, self.towel_conf,
            self.bwt_conf, self.near_conf, self.yellow_conf, self.box_conf,
            self.wobj_conf, self.trolley_conf,
        )

        det_weights = resolve_model_path(op_cfg["model"])
        self.det_model = YOLO(det_weights)
        self.pose_model = YOLO(resolve_model_path(CONFIG["pose_model"]))

        self.names = self.det_model.names
        lower = {i: n.lower() for i, n in self.names.items()}

        person_ids = [i for i, n in lower.items() if n == "person"]
        if not person_ids:
            raise ValueError(f"'Person' class not found in model: {self.names}")
        self.person_class = person_ids[0]

        for what, names in (("Towel", [self.towel_name]),
                            ("box_with_towel", [self.bwt_name]),
                            ("box_count person_class", [self.yellow_name]),
                            ("box_count box_classes", self.box_names),
                            ("box_count trolley_class", [self.trolley_name]),
                            ("near_box_classes", self.near_names),
                            ("wrist_box_classes", self.wobj_names),
                            ("ignore_classes", self.ignore_names)):
            bad = [n for n in names if n not in lower.values()]
            if bad:
                raise ValueError(f"{what} {bad} not in model: {self.names}")

        if self.yellow_name in self.ignore_names:
            raise ValueError("Yellow_Person must not be in ignore_classes")

        # People now come from the tracker, so the detector skips its person class.
        ignore_ids = {i for i, n in lower.items() if n in self.ignore_names}
        ignore_ids.add(self.person_class)
        self.detect_classes = [i for i in self.names if i not in ignore_ids]

        # ---- person tracking (stable P-IDs) ----
        self.tracker = PersonTracker(
            camera_id, self.device, self.half,
            fallback_weights=det_weights, fallback_class=self.person_class,
            roi=self.station.get("roi"),
        )
        self.station_roi = self.tracker.roi

        # ---- single pass (config: tracking.single_pass) ----
        # The tracker's YOLO run also returns the station objects, so _detect() skips det_model.
        # Only possible when the tracker and the operation use the SAME weights.
        self.single_pass = bool(tcfg.get("single_pass", False))
        self.single_pass_fallbacks = 0
        if self.single_pass:
            import os
            if os.path.realpath(self.tracker.weights) != os.path.realpath(det_weights):
                raise ValueError("tracking.single_pass needs tracking.person_model and the operation "
                                 f"model to be the same file ({self.tracker.weights} vs {det_weights})")
            self.tracker.enable_single_pass(self.detect_classes, self.detect_conf)
        self.tracks = []
        self.bindings = {oid: OperatorBinding() for oid in self.ops}
        self._shift_id = _UNSET
        self._shift_checked = 0.0

        print(f"[INFO] {camera_id}: operators "
              f"{ {k: v['logic_name'] for k, v in self.ops.items()} }, "
              f"bind after {self.bind_seconds}s in ROI, "
              f"counting {self.box_names} inside '{self.trolley_name}' (>= {self.trolley_overlap_min}), "
              f"reset when no trolley in station ROI for {self.trolley_gone_s}s")

        # Keyed by P-ID label ("P2"). camera_worker may replace this dict on a
        # stream gap; entries are created on demand, so that is fine.
        self.state = {}
        self.raw = []

        # ---- VideoMAE action model: a second opinion for ACTIVE / IDLE (optional: config.json -> "videomae") ----
        # None when it is switched off or could not start: then nothing below changes.
        self.vm = videomae_service.attach(
            camera_id,
            always_active_ops=[oid for oid, o in self.ops.items() if o["logic_name"] == "always_active"],
            fps_source=lambda: (self.tracker.frame_idx, self.tracker.fps),
        )

    # ---------------- main entry ----------------

    def process(self, frame, tracks=None):
        t0 = time.time()
        now = t0
        self.frame_no += 1
        self._check_shift(now)

        self.tracks = tracks if tracks is not None else self.tracker.update(frame)
        t1 = time.time()
        self._update_bindings(now)

        self._pose_all = None
        persons, towels, bwts, near, wobjs, objects, boxes = self._detect(frame)
        t2 = time.time()

        ctx = {"towels": towels, "bwts": bwts, "near": near, "wobjs": wobjs}
        for p in persons:
            o = self.ops[p["op"]]
            o["logic"](p, ctx, o)

        if self.vm is not None:
            self.vm.observe(frame, persons, now)  # clean crops: before anything is drawn on the frame
            self.vm.fuse(persons, now)            # latest VideoMAE answers; the rule is applied in _update_operators

        self._update_operators(persons, now)
        self._count_units(now)

        if self.face_blur.enabled:
            # after VideoMAE has taken its clean crops, before any annotation is drawn
            frame = self.face_blur.apply(frame, self._pose_all, [t["box"] for t in self.tracks])

        if self.draw:
            self._draw(frame, persons, towels, bwts, near, wobjs, objects, boxes, now)
        t3 = time.time()

        self._tn = getattr(self, "_tn", 0) + 1
        if self._tn % 100 == 0:
            print(f"[TIME] cam={self.camera_id} track={1000*(t1-t0):.0f}ms "
                  f"detect+pose={1000*(t2-t1):.0f}ms rest+draw={1000*(t3-t2):.0f}ms")

        return frame

    def on_stream_gap(self):
        """Called by the camera worker when the stream drops.
        P-IDs and bindings are kept: the same people come back after a reconnect."""
        self.counter.reset()

    def reset_identities(self):
        """Forget all P-IDs and bindings (ROIs decide again). Open status rows
        are closed first, because the same P-ID may be a different person next."""
        now = time.time()
        for key, st in self.state.items():
            if st.segment_id is not None and st.since is not None:
                try:
                    operator_db.close_segment(st.segment_id, self._iso(now), now - st.since)
                except Exception as e:
                    print(f"[ERROR] closing {key} failed: {e}")
        self.state = {}
        self.tracker.reset()
        self.bindings = {oid: OperatorBinding() for oid in self.ops}
        print(f"[BIND] {self.camera_id}: all bindings cleared, ROIs decide again")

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

    # ---------------- ID <-> operator binding ----------------

    def _roi_dist(self, o, box):
        """Distance from the ROI centre if the box centre or feet are inside, else None."""
        x1, y1, x2, y2 = box
        centre = ((x1 + x2) / 2, (y1 + y2) / 2)
        feet = ((x1 + x2) / 2, y2)
        if _inside(o["roi"], centre) or _inside(o["roi"], feet):
            sx, sy = o["centre"]
            return float(np.hypot(centre[0] - sx, centre[1] - sy))
        return None

    def _update_bindings(self, now):
        """
        Only for operators that have no P-ID yet. The P-ID in the operator's ROI
        (nearest the centre) is timed; the same ID for bind_seconds -> that P-ID
        uses this operator's logic from now on. A different ID restarts the timer;
        a dropout up to bind_gap_seconds does not. Once bound, never changed
        (until a shift reset).
        """
        open_ops = [oid for oid, b in self.bindings.items() if b.gid is None]
        if not open_ops:
            return

        # Inspection persons are tracked (they have P-IDs) but are never operators.
        visible = {t["gid"]: t for t in self.tracks
                   if t["gid"] > 0 and not t.get("inspection")}
        taken = {b.gid for b in self.bindings.values() if b.gid is not None}

        pairs = []
        for oid in open_ops:
            for gid, t in visible.items():
                if gid in taken:
                    continue
                d = self._roi_dist(self.ops[oid], t["box"])
                if d is not None:
                    pairs.append((d, gid, oid))
        pairs.sort()

        chosen, used = {}, set()
        for _, gid, oid in pairs:
            if oid in chosen or gid in used:
                continue
            chosen[oid] = gid
            used.add(gid)

        for oid in open_ops:
            b = self.bindings[oid]
            cand = chosen.get(oid)

            if cand is None:
                if b.cand is not None and now - b.cand_last > self.bind_gap:
                    b.cand = None
                continue

            if cand != b.cand:
                b.cand, b.cand_since, b.cand_last = cand, now, now  # ID changed: restart
                continue

            b.cand_last = now
            if now - b.cand_since >= self.bind_seconds:
                b.gid, b.cand = cand, None
                taken.add(cand)
                print(f"[BIND] {self.camera_id}: P{cand} uses {oid} logic "
                      f"({self.ops[oid]['logic_name']})")

    # ---------------- detection ----------------

    def _object_detections(self, frame):
        """(xyxy, classes, confs) of the station objects for THIS frame: from the tracker's single
        pass when available, otherwise from the separate detector (two-pass mode)."""
        objs = getattr(self.tracks, "objects", None) if self.single_pass else None
        if objs is not None:
            xyxy, classes, confs = objs
            return xyxy, [int(c) for c in classes], confs
        if self.single_pass:
            self.single_pass_fallbacks += 1
            if self.single_pass_fallbacks in (1, 100, 1000):
                print(f"[WARNING] {self.camera_id}: single-pass objects missing, used the detector "
                      f"({self.single_pass_fallbacks}x)")
        result = self.det_model.predict(
            frame,
            conf=self.detect_conf,
            classes=self.detect_classes,
            device=self.device,
            half=self.half,
            verbose=False,
            **({"imgsz": self.det_imgsz} if self.det_imgsz else {}),
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 4), np.float32), [], np.zeros(0, np.float32)
        return (boxes.xyxy.cpu().numpy(), boxes.cls.int().cpu().tolist(),
                boxes.conf.cpu().numpy())

    def _detect(self, frame):
        xyxy, classes, confs = self._object_detections(frame)

        towels, bwts, near, wobjs = [], [], [], []
        objects, boxes_out = [], []
        yellow, c_boxes, trolleys = [], [], []
        self.raw = []

        if len(classes) > 0:
            for box, cls, conf in zip(xyxy, classes, confs):
                name = self.names[cls]
                lname = name.lower()
                self.raw.append((name, float(conf), box))

                if cls == self.person_class:
                    continue  # people come from the tracker

                if lname == self.towel_name:
                    if conf >= self.towel_conf:
                        towels.append({"box": box, "conf": float(conf), "touched": False})
                    continue

                if lname == self.yellow_name:
                    if conf >= self.yellow_conf:
                        yellow.append({"box": box, "conf": float(conf)})
                    continue

                if lname == self.trolley_name and conf >= self.trolley_conf:
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    in_roi = self.count_roi is None or _inside(self.count_roi, (cx, cy))
                    trolleys.append({"box": box, "conf": float(conf), "in_roi": in_roi})

                drawn = False

                if lname in self.box_names and conf >= self.box_conf:
                    c_boxes.append({"box": box, "value": self.box_values.get(lname, 0), "conf": float(conf), "name": lname})
                    boxes_out.append({"name": name, "conf": float(conf), "box": box})
                    drawn = True

                if lname == self.bwt_name and conf >= self.bwt_conf:
                    bwts.append({"box": box, "conf": float(conf), "touched": False})

                if lname in self.near_names and conf >= self.near_conf:
                    near.append({"name": name, "box": box, "conf": float(conf),
                                 "touched": False})

                if lname in self.wobj_names and conf >= self.wobj_conf:
                    wobjs.append({"name": name, "box": box, "conf": float(conf),
                                  "touched": False})

                if not drawn and lname != self.bwt_name and conf >= self.det_conf:
                    objects.append({"name": name, "conf": float(conf), "box": box})

        self._cin = {"yellow": yellow, "boxes": c_boxes, "trolleys": trolleys}

        persons = self._assign_operators()

        if self.pose_mode == "full_frame":
            # ONE pose pass on the whole frame, keypoints given to EVERY operator.
            self._pose_full_frame(frame, persons)
        else:
            for p in persons:
                if self.ops[p["op"]]["needs_pose"]:
                    p["kxy"], p["kconf"] = self._pose_on_crop(frame, p["box"])

        return persons, towels, bwts, near, wobjs, objects, boxes_out

    def _pose_full_frame(self, frame, persons):
        """operator_status.pose_mode = "full_frame": run the pose model once on the full frame and
        give each operator the pose whose box overlaps its tracked box best (IoU >= pose_match_iou)."""
        blur = self.face_blur.enabled
        if not persons and not blur:
            return
        # With face blur on, the same pass also keeps low-confidence people (det_conf) for blurring;
        # only detections >= pose_conf are matched to operators, exactly as before.
        conf = min(self.pose_conf, self.face_blur.det_conf) if blur else self.pose_conf
        res = self.pose_model.predict(
            frame, conf=conf, device=self.device,
            half=self.half, verbose=False,
        )[0]
        if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
            return
        pb = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        pc = res.boxes.conf.cpu().numpy()
        kxy = res.keypoints.xy.cpu().numpy()
        kconf = (res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None
                 else np.ones(kxy.shape[:2], np.float32))
        if blur:
            self._pose_all = (pb, kxy, kconf)
        keep = pc >= self.pose_conf
        pb, kxy, kconf = pb[keep], kxy[keep], kconf[keep]
        if not persons or len(pb) == 0:
            return
        tb = np.array([p["box"] for p in persons], np.float32)
        ious = _iou_matrix(tb, pb)                      # persons x poses
        # greedy one-to-one: best overlaps first
        used_p, used_k = set(), set()
        for flat in np.argsort(-ious, axis=None):
            i, j = np.unravel_index(flat, ious.shape)
            if ious[i, j] < self.pose_match_iou:
                break
            if i in used_p or j in used_k:
                continue
            used_p.add(i); used_k.add(j)
            persons[i]["kxy"], persons[i]["kconf"] = kxy[j], kconf[j]

    def _assign_operators(self):
        """Every bound P-ID that is visible, with the operator whose logic it uses."""
        by_gid = {t["gid"]: i for i, t in enumerate(self.tracks) if t["gid"] > 0}
        out = []
        for oid, b in self.bindings.items():
            if b.gid is None or b.gid not in by_gid:
                continue
            i = by_gid[b.gid]
            t = self.tracks[i]
            out.append({
                "box": t["box"], "op": oid, "gid": b.gid, "key": f"P{b.gid}",
                "track_idx": i, "working": False,
                "kxy": None, "kconf": None, "pose_ok": False,
            })
        return out

    def _pose_on_crop(self, frame, box):
        """Pose of ONE operator; with overlap, take the pose nearest to this box."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        pad_x, pad_y = (x2 - x1) * 0.1, (y2 - y1) * 0.1
        cx1, cy1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
        cx2, cy2 = int(min(w, x2 + pad_x)), int(min(h, y2 + pad_y))

        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None, None

        res = self.pose_model.predict(
            crop, conf=self.pose_conf, device=self.device,
            half=self.half, verbose=False,
        )[0]

        if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
            return None, None

        ox, oy = (x1 + x2) / 2 - cx1, (y1 + y2) / 2 - cy1
        pb = res.boxes.xyxy.cpu().numpy()
        centres = np.stack(
            [(pb[:, 0] + pb[:, 2]) / 2, (pb[:, 1] + pb[:, 3]) / 2], axis=1
        )
        best = int(np.argmin(np.hypot(centres[:, 0] - ox, centres[:, 1] - oy)))

        xy = res.keypoints.xy[best].cpu().numpy() + np.array([cx1, cy1])
        conf = (
            res.keypoints.conf[best].cpu().numpy()
            if res.keypoints.conf is not None
            else np.ones(len(xy))
        )
        return xy, conf

    # ---------------- operator logics ----------------

    def _wrist_hits(self, p, o, targets):
        """Mark p working if a trusted wrist is inside any target box."""
        p["working"] = False
        p["pose_ok"] = False

        if p["kxy"] is None:
            return

        confident = int((p["kconf"] > self.pose_kp_conf).sum())
        if confident < o["pose_min_kp"]:
            return
        p["pose_ok"] = True

        margin = (p["box"][3] - p["box"][1]) * o["towel_margin"]

        for k in WRISTS:
            if p["kconf"][k] <= o["wrist_conf"]:
                continue
            wx, wy = p["kxy"][k]
            for t in targets:
                tx1, ty1, tx2, ty2 = t["box"]
                if (tx1 - margin <= wx <= tx2 + margin
                        and ty1 - margin <= wy <= ty2 + margin):
                    p["working"] = True
                    t["touched"] = True

    def _logic_wrist_on_towel(self, p, ctx, o):
        """Real pose AND a wrist on a towel -> working."""
        self._wrist_hits(p, o, ctx["towels"])

    def _logic_wrist_on_towel_or_box(self, p, ctx, o):
        """Real pose AND a wrist on a towel or on a box -> working."""
        self._wrist_hits(p, o, ctx["towels"] + ctx["wobjs"])

    def _logic_box_with_towel_overlap(self, p, ctx, o):
        """A box_with_towel overlaps the person's box."""
        p["working"] = False
        for b in ctx["bwts"]:
            if _overlap_ratio(p["box"], b["box"]) >= o["overlap_min"]:
                p["working"] = True
                b["touched"] = True

    def _logic_always_active(self, p, ctx, o):
        """Visible means ACTIVE."""
        p["working"] = True

    def _logic_box_near(self, p, ctx, o):
        """A box is near him -> working. No box near -> waiting (IDLE)."""
        p["working"] = False

        x1, y1, x2, y2 = p["box"]
        m = (y2 - y1) * o["near_margin"]
        zone = (x1 - m, y1 - m, x2 + m, y2 + m)

        for b in ctx["near"]:
            if _boxes_touch(zone, b["box"]):
                p["working"] = True
                b["touched"] = True

    # ---------------- unit counting ----------------

    def _count_units(self, now):
        # No person check any more: ANY detected "two"/"four" box counts on its own, whoever (if anyone)
        # is holding it. If more than one countable box is visible in the same frame at once, the
        # highest-confidence detection is the one read (in practice only one is ever visible here).
        # Rule 2: trolley presence in the station ROI. A trolley missing for a few frames (detector
        # flicker) is not "gone"; only trolley_gone_seconds without one resets the counter.
        fps = getattr(self.tracker, "fps", None) or 13.0
        roi_trolleys = [t for t in self._cin.get("trolleys") or [] if t["in_roi"]]
        if roi_trolleys:
            if not self._trolley_present:
                self._trolley_present = True
                if self.box_debug:
                    print(f"[TROLLEY] {self.camera_id} frame={self.frame_no:06d} t={self._vtime()} "
                          f"trolley IN station ROI (conf {max(t['conf'] for t in roi_trolleys):.2f})", flush=True)
            self._trolley_seen_frame = self.frame_no
        elif self._trolley_present and self.frame_no - self._trolley_seen_frame >= self.trolley_gone_s * fps:
            self._trolley_present = False
            c = self.counter
            print(f"[TROLLEY] {self.camera_id} frame={self.frame_no:06d} t={self._vtime()} trolley LEFT station ROI "
                  f"(last seen frame {self._trolley_seen_frame}) -> counter state reset "
                  f"(was locked={c.locked} committed={c._committed} sealed={c._last_sealed}; total stays {c.total})",
                  flush=True)
            c.new_trolley()

        # Rule 1: only boxes inside a trolley (that is in the ROI) count; the rest are drawn as ignored.
        boxes, ignored = [], []
        for b in self._cin["boxes"]:
            r = max((_overlap_ratio(t["box"], b["box"]) for t in roi_trolleys), default=0.0)
            b["in_trolley"] = r
            (boxes if r >= self.trolley_overlap_min else ignored).append(b)
        pick = None
        if boxes:
            best = max(boxes, key=lambda b: b["conf"])
            pick = {"box": best["box"], "value": best["value"]}

        self._pick = pick

        overlapping = pick is not None     # kept as the name PickCounter.update() expects
        value = pick["value"] if pick else None
        c = self.counter
        before = (c.locked, c._committed, c._last_sealed, c.total)
        n = self.counter.update(now, overlapping, value)

        if n > 0:
            reason = "UPGRADE open box" if before[0] else "NEW box"
            self._count_flash = (self.frame_no, n, reason)
        if self.box_debug:
            sig = (value, tuple(sorted(b["name"] for b in boxes)), tuple(sorted(b["name"] for b in ignored)))
            if n > 0 or sig != self._last_read_sig:
                seen = ", ".join(f"{b['name']} {b['conf']:.2f}" for b in sorted(boxes, key=lambda b: -b["conf"]))
                if ignored:
                    seen += " | IGNORED outside trolley: " + ", ".join(
                        f"{b['name']} {b['conf']:.2f} in={b['in_trolley']:.2f}" for b in ignored)
                tag = f"COUNT +{n} ({self._count_flash[2]})" if n > 0 else "no count"
                print(f"[BOXLOG] {self.camera_id} frame={self.frame_no:06d} t={self._vtime()} "
                      f"seen=[{seen}] read={value} | {tag} | "
                      f"before: locked={before[0]} committed={before[1]} sealed={before[2]} total={before[3]} "
                      f"-> after: locked={c.locked} committed={c._committed} sealed={c._last_sealed} total={c.total}",
                      flush=True)
            self._last_read_sig = sig

        if n <= 0:
            return

        now_dt = datetime.now()
        shift, _ = get_shift_and_break(self.line, now_dt)
        info = {
            "line_id": self.line_id,
            "product_name": self.line.get("product_name"),
            "shift_id": shift["shift_id"] if shift else None,
            "shift_timings": shift["timings"] if shift else None,
            "operation": self.station.get("operation"),
            "station_name": self.station.get("station_name"),
            "cam_id": _cam_number(self.camera_id),
            "plant": CONFIG.get("plant"),
        }
        try:
            unit_count_db.add_count(info, n, now_dt)
            print(f"[COUNT] {self.camera_id}: frame={self.frame_no:06d} t={self._vtime()} +{n} unit, "
                  f"session total {self.counter.total}", flush=True)
        except Exception as e:
            print(f"[ERROR] unit_count write failed: {e}")

    # ---------------- active / idle / away ----------------

    def _update_operators(self, persons, now):
        by_op = {p["op"]: p for p in persons}

        for oid, b in self.bindings.items():
            if b.gid is None:
                continue
            o = self.ops[oid]
            key = f"P{b.gid}"
            st = self.state.setdefault(key, OperatorState())
            p = by_op.get(oid)

            if p is not None:
                if st.present_since is None:
                    st.present_since = now

                st.last_seen = now
                if p["working"]:
                    st.last_touch = now

                active = st.last_touch is not None and now - st.last_touch <= o["hold"]
                if self.vm is not None:
                    active = self.vm.combine(p, active, now)  # VideoMAE has no hold: its idle is idle at once
                raw = ACTIVE if active else IDLE
                self._update_status(oid, key, st, raw, now)
                continue

            st.present_since = None
            # A frame or two without this P-ID (ID flicker) neither confirms nor cancels a pending idle;
            # a real absence ends in AWAY, which clears it (_commit).

            # Not seen: hold the status for id_grace seconds (ID may come back).
            # AWAY then starts at the last time the P-ID was seen.
            if (st.last_seen is not None
                    and now - st.last_seen >= self.id_grace
                    and st.status is not None
                    and st.status != AWAY):
                self._commit(oid, key, st, AWAY, st.last_seen)

    def _update_status(self, oid, key, st, raw, now):
        """Asymmetric switching:
        - ACTIVE is committed at once (from IDLE, AWAY or a new operator).
        - IDLE is committed only after the idle condition has held continuously for
          idle_confirm_seconds; any active frame in between cancels it.
        The DB and the video get exactly this switched state at the moment it switches:
        an idle segment starts when it is confirmed (idle onset + idle_confirm_seconds),
        and the active segment before it runs until then. Nothing is back-dated."""
        if raw == ACTIVE:
            st.candidate = None
            if st.status != ACTIVE:
                self._commit(oid, key, st, ACTIVE, now)
            return

        if st.status == IDLE:
            st.candidate = None
            return

        if st.candidate != IDLE:
            st.candidate = IDLE
            st.candidate_since = now
            return

        if now - st.candidate_since >= self.idle_confirm:
            self._commit(oid, key, st, IDLE, now)

    def _commit(self, oid, key, st, state, start_ts):
        """oid = operator whose logic is used (idle reason), key = P-ID stored in the DB."""
        if st.since is not None:
            start_ts = max(start_ts, st.since)
        print(f"[STATUS] {self.camera_id} {key} ({oid} logic): {st.status} -> {state}")

        reason = (REASON_AWAY if state == AWAY
                  else self.ops[oid]["idle_reason"] if state == IDLE else None)
        try:
            if st.segment_id is not None:
                operator_db.close_segment(
                    st.segment_id, self._iso(start_ts), start_ts - st.since
                )
            st.segment_id = operator_db.open_segment(
                self._build_row(state, reason, datetime.fromtimestamp(start_ts), key)
            )
        except Exception as e:
            print(f"[ERROR] operator_status write failed: {e}")

        st.status = state
        st.since = start_ts
        st.candidate = None

    @staticmethod
    def _iso(ts):
        return datetime.fromtimestamp(ts).isoformat(sep=" ", timespec="seconds")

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

    # ---------------- drawing ----------------

    def _vtime(self):
        """Video time of the current frame (mm:ss.s), from the frame number and the tracker fps."""
        fps = getattr(self.tracker, "fps", None) or 13.0
        t = max(0, self.frame_no) / float(fps)
        return f"{int(t // 60):02d}:{t % 60:04.1f}"

    def _draw_box_debug(self, frame, draw_boxes=True):
        """box_count.debug: every "two"/"four" detection (class + conf; the one READ this frame is thick
        and marked READ), plus a panel with frame number, video time, counter state and the last count."""
        h, w = frame.shape[:2]
        s = h / 1080.0
        fs, ft = 0.9 * s, max(2, round(2 * s))

        pick_box = self._pick["box"] if self._pick is not None else None
        for t in self._cin.get("trolleys") or []:
            x1, y1, x2, y2 = map(int, t["box"])
            tc = (255, 255, 0) if t["in_roi"] else (128, 128, 128)
            cv2.rectangle(frame, (x1, y1), (x2, y2), tc, max(2, round(3 * s)))
            cv2.putText(frame, f"TROLLEY {t['conf']:.2f}" + ("" if t["in_roi"] else " (out of ROI)"),
                        (x1 + 4, y2 - 8), FONT, fs, tc, ft, cv2.LINE_AA)
        if draw_boxes:
            for b in self._cin.get("boxes") or []:
                x1, y1, x2, y2 = map(int, b["box"])
                inside = b.get("in_trolley", 0.0) >= self.trolley_overlap_min
                color = BOX_VALUE_COLORS.get(b["name"], (255, 0, 255)) if inside else (128, 128, 128)
                is_pick = pick_box is not None and np.array_equal(b["box"], pick_box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, round((7 if is_pick else 2) * s)))
                label = f"{b['name'].upper()}={b['value']} {b['conf']:.2f}" + (
                    " READ" if is_pick else "" if inside else f" IGNORED (in trolley {b.get('in_trolley', 0.0):.2f})")
                (tw, th), base = cv2.getTextSize(label, FONT, fs, ft)
                top = max(0, y1 - th - base - 8)
                cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + base + 8), color, -1)
                cv2.putText(frame, label, (x1 + 4, top + th + 4), FONT, fs, (255, 255, 255), ft, cv2.LINE_AA)

        c = self.counter
        lines = [
            f"Frame {self.frame_no}   t={self._vtime()}",
            f"read={self._pick['value'] if self._pick else '-'}  open_box={c.locked}  "
            f"committed={c._committed}  sealed={c._last_sealed}",
            f"total={c.total}   trolley={'IN ROI' if self._trolley_present else 'none'}",
        ]
        flash = self._count_flash
        flash_on = flash is not None and self.frame_no - flash[0] < 2 * (getattr(self.tracker, "fps", 13) or 13)
        if flash_on:
            lines.append(f"+{flash[1]} {flash[2]} @ frame {flash[0]}")

        pad = max(6, round(10 * s))
        (_, th), base = cv2.getTextSize("Ag", FONT, fs, ft)
        lh = th + base + pad
        pw = max(cv2.getTextSize(t, FONT, fs, ft)[0][0] for t in lines) + 2 * pad
        x0, y0 = pad, pad
        y1 = y0 + lh * len(lines) + pad
        roi = frame[y0:y1, x0:x0 + pw]
        frame[y0:y1, x0:x0 + pw] = cv2.addWeighted(roi, 0.3, np.zeros_like(roi), 0.7, 0)
        for i, t in enumerate(lines):
            color = (0, 255, 0) if (flash_on and i == len(lines) - 1) else (255, 255, 255)
            cv2.putText(frame, t, (x0 + pad, y0 + pad + th + i * lh), FONT, fs, color, ft, cv2.LINE_AA)

    def _draw_pick(self, frame):
        pick = self._pick
        if pick is not None:
            x1, y1, x2, y2 = map(int, pick["box"])
            color = COLOR_ACTIVE
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 6)

            label = f"value={pick['value']}"
            # (counting is instant now: a box commits or corrects the moment it is read, no run-up to show)
            if self.counter.locked:
                label += " (counted)"
            cv2.putText(frame, label, (x1, max(30, y1 - 12)), FONT, 1.0, color, 3)

        h = frame.shape[0]
        cv2.putText(
            frame,
            f"Units counted: {self.counter.total}",
            (30, h - 40), FONT, 1.5, (255, 255, 255), 4,
        )

    def _status_style(self, key):
        st = self.state.get(key) or OperatorState()
        if st.status == ACTIVE:
            return COLOR_ACTIVE, "ACTIVE"
        if st.status == IDLE:
            return COLOR_IDLE, "IDLE"
        return COLOR_PENDING, "..."

    def _draw_minimal(self, frame, persons):
        """Clean output: one box + status tag per operator and the unit count at the top centre.
        Sizes scale with the frame height (tuned at 1080p) so they stay readable after record_scale."""
        h, w = frame.shape[:2]
        s = h / 1080.0
        box_t = max(2, round(3 * s))
        fs, ft = 0.9 * s, max(1, round(2 * s))
        pad = max(4, round(8 * s))

        for p in persons:
            x1, y1, x2, y2 = map(int, p["box"])
            color, status = self._status_style(p["key"])
            label = f"{p['op']}  {status}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_t, cv2.LINE_AA)

            (tw, th), base = cv2.getTextSize(label, FONT, fs, ft)
            bh = th + base + 2 * pad
            top = y1 - bh if y1 - bh >= 0 else y1          # no room above: put the tag inside the box
            cv2.rectangle(frame, (x1, top), (x1 + tw + 2 * pad, top + bh), color, -1)
            cv2.putText(frame, label, (x1 + pad, top + pad + th), FONT, fs, (0, 0, 0), ft, cv2.LINE_AA)

        # Units produced: top centre on a dark translucent panel
        text = f"Units produced: {self.counter.total}"
        ufs, uft = 1.2 * s, max(2, round(3 * s))
        upad = max(6, round(14 * s))
        (tw, th), base = cv2.getTextSize(text, FONT, ufs, uft)
        x0 = (w - tw) // 2 - upad
        y0 = max(4, round(12 * s))
        x1, y1 = x0 + tw + 2 * upad, y0 + th + base + 2 * upad
        roi = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
        cv2.putText(frame, text, (x0 + upad, y0 + upad + th), FONT, ufs, (255, 255, 255), uft, cv2.LINE_AA)

    def _draw(self, frame, persons, towels, bwts, near, wobjs, objects, boxes, now):
        if self.overlay != "full":
            self._draw_minimal(frame, persons)
            if self.box_debug:
                self._draw_box_debug(frame)
            return
        if self.box_debug:
            self._draw_box_debug(frame, draw_boxes=False)   # "full" already draws the two/four boxes below

        self._draw_pick(frame)

        if self.debug_draw:
            for name, conf, box in self.raw:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_DEBUG, 1)
                cv2.putText(frame, f"{name} {conf:.2f}",
                            (x1, min(frame.shape[0] - 5, y2 + 22)),
                            FONT, 0.7, COLOR_DEBUG, 2)

        # Station ROI: the only area where people are tracked
        if self.station_roi is not None:
            cv2.polylines(frame, [self.station_roi], True, (255, 255, 255), 2)

        # ROIs: yellow while waiting for a P-ID, thin grey once decided
        for oid, o in self.ops.items():
            b = self.bindings[oid]
            if b.gid is not None:
                st = self.state.get(f"P{b.gid}")
                tag, color, thick = f"{oid} -> P{b.gid}", COLOR_BOUND_ROI, 1
                if st is not None and st.status == AWAY:
                    tag, color = f"{tag} AWAY", COLOR_AWAY
            elif b.cand is not None:
                tag = f"{oid} P{b.cand}? {int(now - b.cand_since)}/{int(self.bind_seconds)}s"
                color, thick = COLOR_SEAT, 3
            else:
                tag, color, thick = f"{oid} (waiting)", COLOR_SEAT, 3
            cv2.polylines(frame, [o["roi"]], True, color, thick)
            cx, cy = o["centre"]
            cv2.putText(frame, tag, (int(cx) - 60, int(cy)), FONT, 0.9, color, 2)

        for ob in objects:
            x1, y1, x2, y2 = map(int, ob["box"])
            color = OBJECT_COLORS.get(ob["name"].lower(), (200, 200, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Closed boxes (the counted class). With box_debug on, "two" and "four" (the box-count value
        # classes) are drawn in their own bright colour. No person/overlap check feeds the count any
        # more, so there is nothing to compare against here: the box that was actually READ this frame
        # (self._pick, the highest-confidence countable box) is drawn thick, any other countable box
        # visible at the same time is drawn thin.
        pick_box = self._pick["box"] if self._pick is not None else None
        for b in boxes:
            x1, y1, x2, y2 = map(int, b["box"])
            lname = b["name"].lower()
            if getattr(self, "box_debug", False) and lname in BOX_VALUE_COLORS:
                color = BOX_VALUE_COLORS[lname]
                is_pick = pick_box is not None and np.array_equal(b["box"], pick_box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 7 if is_pick else 2)
                cv2.putText(frame, f"{b['name'].upper()} {b['conf']:.2f}" + (" (read)" if is_pick else ""),
                            (x1, max(30, y1 - 10)), FONT, 0.9, color, 3)
            else:
                color = OBJECT_COLORS.get(lname, (0, 165, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{b['name']} {b['conf']:.2f}",
                            (x1, max(30, y1 - 10)), FONT, 0.8, color, 2)

        for b in bwts:
            x1, y1, x2, y2 = map(int, b["box"])
            color = COLOR_ACTIVE if b["touched"] else OBJECT_COLORS["box_with_towel"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 5 if b["touched"] else 2)
            cv2.putText(frame, f"box_with_towel {b['conf']:.2f}",
                        (x1, max(30, y1 - 10)), FONT, 0.9, color, 2)

        for b in near:
            if b["touched"]:
                x1, y1, x2, y2 = map(int, b["box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_ACTIVE, 5)

        for b in wobjs:
            if b["touched"]:
                x1, y1, x2, y2 = map(int, b["box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_ACTIVE, 5)

        for t in towels:
            x1, y1, x2, y2 = map(int, t["box"])
            color = COLOR_ACTIVE if t["touched"] else OBJECT_COLORS["towel"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 5 if t["touched"] else 2)

        # Tracked people who are not an operator right now (thin grey)
        assigned = {p["track_idx"] for p in persons}
        for i, t in enumerate(self.tracks):
            if i in assigned:
                continue
            x1, y1, x2, y2 = map(int, t["box"])
            tag = tp_name(t["gid"]) if t["gid"] > 0 else f"? t{t['lid']}"
            if t.get("outside"):
                tag += " (out)"
            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_TRACK, 2)
            cv2.putText(frame, tag, (x1 + 4, y1 + 26), FONT, 0.8, COLOR_TRACK, 2)

        for p in persons:
            x1, y1, x2, y2 = map(int, p["box"])
            oid = p["op"]
            st = self.state.get(p["key"]) or OperatorState()
            who = f"{p['key']} [{oid}]"

            if st.status == ACTIVE:
                color, label = COLOR_ACTIVE, f"{who}  ACTIVE"
            elif st.status == IDLE:
                color, label = COLOR_IDLE, f"{who}  IDLE"
            else:
                color, label = COLOR_PENDING, f"{who}  ..."

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 5)
            (tw, th), _ = cv2.getTextSize(label, FONT, 1.2, 3)
            top = max(0, y1 - th - 24)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 20, top + th + 24), color, -1)
            cv2.putText(frame, label, (x1 + 10, top + th + 8),
                        FONT, 1.2, (0, 0, 0), 3)
            if p.get("vm_text"):
                cv2.putText(frame, p["vm_text"], (x1 + 10, top + th + 56), FONT, 0.9, (255, 255, 255), 2)

            if p["kxy"] is not None:
                dot = COLOR_NO_POSE if not p["pose_ok"] else (
                    COLOR_ACTIVE if p["working"] else (0, 0, 255))
                wc = self.ops[oid]["wrist_conf"]
                for k in WRISTS:
                    if p["kconf"][k] > wc:
                        x, y = p["kxy"][k]
                        cv2.circle(frame, (int(x), int(y)), 10, dot, -1)

        # ReID diagnostics from track_people_osnet_frozen.py: appearance distances,
        # confidence, pending threshold, recent switch reason and event history.
        self.tracker.draw_debug(frame, self.tracks)