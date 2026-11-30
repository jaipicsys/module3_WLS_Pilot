#!/usr/bin/env python3
"""
Self-test of the standalone package WITHOUT your models and without a GPU.

It makes a small synthetic video (coloured rectangles = people) and replaces only two things with simple stand-ins:
  * the YOLO detector  (finds the coloured rectangles and gives them tracker ids like BoT-SORT would)
  * the OSNet encoder  (the colour of a box is its 'appearance')
Everything else is the REAL code: run_video.py -> person_tracking.PersonTracker -> GlobalIDManager.

Scene: operator A drifts on the left; operator B stands, leaves through the right edge, returns 210 frames later;
operator C walks right to left and passes A; an 'inspector' (second class) walks for a while.
Expected: 3 operator IDs, 1 inspector ID, and B gets the SAME ID after returning.

    python selftest.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PALETTE = {0: (0, 0, 230), 1: (0, 200, 0), 2: (230, 0, 0), 3: (0, 230, 230)}   # BGR: red A, green B, blue C, yellow inspector
W, H, FPS, N = 960, 540, 13, 780


# ----------------------------------------------------------------------------- stand-ins
class _T:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class _Boxes:
    def __init__(self, xyxy, conf, cls, ids):
        self.xyxy, self.conf, self.cls = _T(np.array(xyxy, np.float32).reshape(-1, 4)), _T(np.array(conf)), _T(np.array(cls))
        self.id = _T(np.array(ids)) if len(ids) else None

    def __len__(self):
        return len(self.xyxy.a)


class _Result:
    def __init__(self, boxes):
        self.boxes, self.speed = boxes, {"preprocess": 1.0, "inference": 5.0, "postprocess": 1.0}


class FakeYOLO:
    names = {0: "person", 1: "inspector"}

    def __init__(self, path, *a, **k):
        self._tracks, self._next, self._frame = {}, 1, 0

    def track(self, frame, persist=True, tracker=None, classes=None, conf=0.3, **kw):
        self._frame += 1
        dets = []
        for idx, col in PALETTE.items():
            mask = cv2.inRange(frame, np.array(col) - 5, np.array(col) + 5)
            if cv2.countNonZero(mask) < 400:
                continue
            x, y, w, h = cv2.boundingRect(mask)
            cls = 1 if idx == 3 else 0
            if classes is None or cls in classes:
                dets.append((x, y, x + w, y + h, 0.9, cls))
        out, used = [], set()
        for d in dets:                                         # like a tracker: nearest recent box keeps its id, else a NEW id
            cx, cy = (d[0] + d[2]) / 2, (d[1] + d[3]) / 2
            best, bd = None, 90.0
            for tid, (tx, ty, last, tcls) in self._tracks.items():
                dist = np.hypot(cx - tx, cy - ty)
                if tid not in used and last >= self._frame - 3 and tcls == d[5] and dist < bd:
                    best, bd = tid, dist
            if best is None:
                best, self._next = self._next, self._next + 1
            used.add(best)
            self._tracks[best] = (cx, cy, self._frame, d[5])
            out.append((d, best))
        if not out:
            return [_Result(_Boxes([], [], [], []))]
        return [_Result(_Boxes([d[:4] for d, _ in out], [d[4] for d, _ in out], [d[5] for d, _ in out], [t for _, t in out]))]


class FakeEncoder:
    def __init__(self, path, device):
        pass

    def __call__(self, frame, boxes_xyxy):
        res = []
        for b in np.asarray(boxes_xyxy).reshape(-1, 4):
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            v = np.full(8, 1e-3, np.float32)
            if crop.size:
                best = max(PALETTE, key=lambda i: cv2.countNonZero(cv2.inRange(crop, np.array(PALETTE[i]) - 5, np.array(PALETTE[i]) + 5)))
                v[best] = 1.0
            res.append(v / np.linalg.norm(v))
        return res


# ----------------------------------------------------------------------------- synthetic scene
def person_boxes(t):
    """(palette index, x centre, y bottom) of everybody visible at frame t."""
    # A drifts slowly on the left (y 380); C walks right to left on a lower line (y 470) and passes A near the end.
    # B's way back (y 420, from the right edge to x 450) crosses nobody.
    out = [(0, 100 + 250 * t / N, 380), (2, 860 - 700 * t / N, 470)]
    if t < 250:
        out.append((1, 450, 420))
    elif t < 310:
        out.append((1, 450 + (t - 250) * 10, 420))
    elif t >= 520:
        out.append((1, max(450, 1000 - (t - 520) * 10), 420))
    if 150 <= t < 450:
        out.append((3, 200 + (t - 150) * 0.5, 200))
    return out


def make_video(path):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for t in range(N):
        f = np.full((H, W, 3), 90, np.uint8)
        for idx, cx, yb in sorted(person_boxes(t), key=lambda p: p[2]):       # lower on the screen = in front
            cv2.rectangle(f, (int(cx - 30), int(yb - 150)), (int(cx + 30), int(yb)), PALETTE[idx], -1)
        w.write(f)
    w.release()


# ----------------------------------------------------------------------------- test
RESULTS = []


def check(name, cond, extra=""):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name} {extra}")


def main():
    import types
    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeYOLO
    sys.modules["ultralytics"] = fake
    import track_people_osnet_frozen as tp
    tp.Encoder = FakeEncoder
    import pandas as pd
    import run_video

    tmp = Path(tempfile.mkdtemp())
    video = tmp / "scene.mp4"
    make_video(video)
    (tmp / "det.pt").write_bytes(b"x")
    (tmp / "osnet.pt").write_bytes(b"x")
    base = ["--video", str(video), "--weights", str(tmp / "det.pt"), "--reid-model", str(tmp / "osnet.pt"), "--log-every", "0",
            "--classes", "person,inspector", "--non-operator-classes", "inspector", "--no-video",
            "--set", "learn_s=10", "gallery_size=15"]
    print(f"synthetic video: {N} frames, {W}x{H} at {FPS} fps (working folder {tmp})\n")

    r = run_video.main(base + ["--out-dir", str(tmp / "out_full")])
    tracks = pd.read_csv(r["tracks"])
    events = open(r["events"]).read()
    ops = sorted(g for g in tracks.global_id.unique() if 0 < g < 1000)
    insp = sorted(g for g in tracks.global_id.unique() if g >= 1000)
    check("every frame was processed", r["frames"] == N, f"({r['frames']} of {N})")
    check("tracks file has the app's columns incl. cls", list(tracks.columns)[-1] == "cls" and "app_dist" in tracks.columns)
    check("exactly 3 operator IDs (A, B, C)", len(ops) == 3, f"{ops}")
    check("the second class got its own pool (I1)", insp == [1001], f"{insp}")
    before = tracks[(tracks.frame.between(100, 240)) & (abs(tracks.foot_x - 450) < 40) & (abs(tracks.foot_y - 420) < 12)].global_id.mode()
    after = tracks[(tracks.frame >= 600) & (abs(tracks.foot_x - 450) < 40) & (abs(tracks.foot_y - 420) < 12)].global_id.mode()
    check("B has the SAME ID after leaving and returning", len(before) and len(after) and before.iloc[0] == after.iloc[0] > 0, f"(before {before.tolist()}, after {after.tolist()})")
    check("a RELINK line is in the events file", "RELINK" in events)
    check("a '=== SUMMARY ===' block closes the events file", "=== SUMMARY ===" in events)
    info = json.load(open(r["out"] / "run_info.json"))
    check("run_info.json records the settings used", info["tracker_settings_used"]["learn_s"] == 10 and info["frames"] == N and info["person_classes"] == [0, 1])

    # a name that is not in the detector: clear message with the detector's class names
    try:
        run_video.main(base + ["--classes", "nonsense", "--out-dir", str(tmp / "out_bad")])
        check("wrong class name stops with a message", False)
    except SystemExit as e:
        msg = str(e.code)
        check("wrong class name stops with a message that lists the detector's classes", "nonsense" in msg and "person" in msg, "")

    # a tracker setting that does not exist
    try:
        run_video.main(base + ["--set", "learn_ss=10", "--out-dir", str(tmp / "out_bad2")])
        check("unknown --set key stops", False)
    except SystemExit as e:
        check("unknown --set key stops with a message", "learn_ss" in str(e.code))

    # ROI: only the left part of the frame -> fewer people reach the output, but every box is still tracked and logged
    r2 = run_video.main(base + ["--roi", "0,0 300,0 300,540 0,540", "--out-dir", str(tmp / "out_roi")])
    tracks2 = pd.read_csv(r2["tracks"])
    check("ROI limits what is returned to the station logic", r2["visible_total"] < r["visible_total"], f"({r2['visible_total']} < {r['visible_total']})")
    check("... while every detected box is still tracked and logged", len(tracks2) == len(tracks), f"({len(tracks2)} rows)")

    # the APP's own config.json (many unrelated keys, absolute paths, other class names) can be used as --config
    app_cfg = {"device": "auto", "rtsp_urls": {"cam1": "x.mp4"}, "record_video": True, "file_playback": "every_frame",
               "pose_model": "/nonexistent/pose.pt", "operations": {"Packing": {"model": "/nonexistent/det.pt", "conf_thresh": 0.6}},
               "tracking": {"person_model": str(tmp / "det.pt"), "reid_model": str(tmp / "osnet.pt"), "max_ids": 12, "max_insp_ids": 6,
                            "person_classes": ["Person", "Inspection_Person"], "non_operator_classes": ["Inspection_Person"], "fps": 13,
                            "log_segment_minutes": 60, "log_retention_days": 7,
                            "overrides": {"gallery_mode": "frozen", "learn_s": 240, "gallery_size": 60, "confirm_min_conf": 0.5,
                                          "swap_strong_margin": 0.25, "swap_votes": 3, "refresh_every_s": 0}},
               "lines": {"line_1": {"stations": {"ST01": {"camera": "cam1", "roi": [[211, 524], [1360, 294], [1709, 429]]}}}}}
    json.dump(app_cfg, open(tmp / "app_config.json", "w"))
    r4 = run_video.main(["--video", str(video), "--config", str(tmp / "app_config.json"), "--classes", "person,inspector",
                         "--non-operator-classes", "inspector", "--max-frames", "100", "--no-video", "--log-every", "0", "--out-dir", str(tmp / "out_appcfg")])
    used = r4["info"]["tracker_settings_used"]
    check("the app's own config.json works as --config (its tracker settings are applied)",
          used["learn_s"] == 240 and used["gallery_size"] == 60 and used["swap_strong_margin"] == 0.25 and used["swap_votes"] == 3
          and used["max_ids"] == 12 and used["gallery_mode"] == "frozen" and used["refresh_every_s"] == 0, f"(learn_s {used['learn_s']}, max_ids {used['max_ids']})")

    # the SHIPPED YOLOv8n config: your exact tracker settings, one class ('person'), no inspector pool
    r5 = run_video.main(["--video", str(video), "--config", str(HERE / "config_yolov8n.json"), "--weights", str(tmp / "det.pt"),
                         "--reid-model", str(tmp / "osnet.pt"), "--no-video", "--log-every", "0", "--out-dir", str(tmp / "out_yolov8n")])
    t5 = pd.read_csv(r5["tracks"])
    ops5 = sorted(g for g in t5.global_id.unique() if g > 0)
    u5 = r5["info"]["tracker_settings_used"]
    check("config_yolov8n.json: one class, no inspector pool, 3 operators", r5["info"]["person_classes"] == [0] and r5["info"]["non_operator_classes"] == []
          and all(g < 1000 for g in ops5) and len(ops5) == 3, f"(IDs {ops5})")
    check("config_yolov8n.json: your exact settings are used", u5["learn_s"] == 240 and u5["gallery_size"] == 60 and u5["confirm_min_conf"] == 0.5
          and u5["swap_strong_margin"] == 0.25 and u5["max_ids"] == 12)

    # the overlay video is written when asked
    r3 = run_video.main(["--video", str(video), "--weights", str(tmp / "det.pt"), "--reid-model", str(tmp / "osnet.pt"), "--log-every", "0", "--classes", "person,inspector",
                         "--non-operator-classes", "inspector", "--set", "learn_s=10", "--max-frames", "60", "--scale", "0.5", "--out-dir", str(tmp / "out_vid")])
    mp4 = r3["out"] / "scene_tracked.mp4"
    cap = cv2.VideoCapture(str(mp4))
    check("overlay video written (60 frames, half size)", mp4.exists() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60 and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == W // 2)

    print("\nSELF-TEST", "PASSED" if all(RESULTS) else "FAILED")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
