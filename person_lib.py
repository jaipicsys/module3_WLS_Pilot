"""Person-centred clips: YOLO person detection + BoT-SORT tracking, then a crop
that FOLLOWS the tracked person (so a step outside the ROI is still seen).

Tracks are cached per video in tracks/<name>__<hash>.csv with columns
  frame,track_id,x1,y1,x2,y2,conf
To use your own tracker (OSNet / BoT-SORT script), write that same CSV for a video
and it is used instead of running YOLO here.
"""
import csv
import hashlib
import os
from collections import deque

import cv2
import numpy as np

from common import HOP_SEC, T, WIN_SEC

YOLO_MODEL = os.environ.get("YOLO_MODEL", "yolo11m.pt")      # your person detector
TRACKER = os.environ.get("TRACKER", "botsort.yaml")         # ultralytics BoT-SORT config
EXPAND = 1.5          # crop = person box enlarged 1.5x (keeps hands, towels, box in view)
SMOOTH = 0.6          # box smoothing between frames (0 = none)
MAX_GAP_S = 1.0       # keep following a lost track for up to 1 s
MIN_SEEN = 0.75       # a window needs the person in >= 75% of its frames
SIZE = 224


def person_class(model):
    """Index of the person class in the detector (env YOLO_PERSON_CLASS overrides)."""
    if os.environ.get("YOLO_PERSON_CLASS"):
        return int(os.environ["YOLO_PERSON_CLASS"])
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    for k, v in names.items():
        if str(v).lower() in ("person", "people", "human", "worker", "operator"):
            return int(k)
    if len(names) == 1:
        return int(next(iter(names)))
    raise SystemExit(f"No person class found in {YOLO_MODEL}: classes are {names}. "
                     "Set YOLO_PERSON_CLASS=<index>.")


def _vid_key(path):
    st = os.stat(path)
    return hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()[:10]


def track_file(path, cache_dir="tracks"):
    """Cache name = video + detector, so switching YOLO models never reuses old tracks.
    (Files from before this change, without a detector tag, are still used for welspun_v1.)"""
    det = os.path.splitext(os.path.basename(YOLO_MODEL))[0]
    base = os.path.join(cache_dir, f"{os.path.splitext(os.path.basename(path))[0]}__{_vid_key(path)}")
    old = base + ".csv"
    if det == "welspun_v1" and os.path.exists(old):
        return old
    return f"{base}__{det}.csv"


def track_video(path, cache_dir="tracks", conf=0.3):
    """{frame: [(track_id, np.array([x1,y1,x2,y2])), ...]} for every person in the video."""
    tf = track_file(path, cache_dir)
    if not os.path.exists(tf):
        from ultralytics import YOLO
        model = YOLO(YOLO_MODEL)
        person = person_class(model)
        rows = []
        for i, r in enumerate(model.track(source=path, stream=True, persist=True, tracker=TRACKER,
                                          classes=[person], conf=conf, verbose=False)):
            if r.boxes is None or r.boxes.id is None:
                continue
            for b, tid, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(),
                                 r.boxes.conf.cpu().numpy()):
                rows.append([i, int(tid)] + [round(float(v), 1) for v in b] + [round(float(c), 3)])
        os.makedirs(cache_dir, exist_ok=True)
        with open(tf, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "conf"])
            w.writerows(rows)
    tracks = {}
    with open(tf, newline="") as f:
        for r in csv.DictReader(f):
            tracks.setdefault(int(r["frame"]), []).append(
                (int(r["track_id"]), np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")])))
    return tracks


def frame_size(path):
    cap = cv2.VideoCapture(path)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return W, H


def roi_overlap(tracks, roi, W, H):
    """{track_id: (mean share of its box inside the ROI, frames seen)}."""
    s = 4
    mask = np.zeros((H // s + 1, W // s + 1), np.uint8)
    cv2.fillPoly(mask, [(np.asarray(roi) / s).astype(np.int32)], 1)
    tot, cnt = {}, {}
    for dets in tracks.values():
        for tid, b in dets:
            x1, y1, x2, y2 = np.clip((b / s).astype(int), 0, [mask.shape[1], mask.shape[0]] * 2)
            area = max((x2 - x1) * (y2 - y1), 1)
            tot[tid] = tot.get(tid, 0.0) + mask[y1:y2, x1:x2].sum() / area
            cnt[tid] = cnt.get(tid, 0) + 1
    return {t: (tot[t] / cnt[t], cnt[t]) for t in tot}


def pick_track(tracks, roi, W, H, min_overlap=0.2):
    """The person working at this ROI: most frames x overlap with the polygon."""
    ov = roi_overlap(tracks, roi, W, H)
    if not ov:
        return None, 0.0
    best = max(ov, key=lambda t: ov[t][0] * ov[t][1])
    return (best, ov[best][0]) if ov[best][0] >= min_overlap else (None, ov[best][0])


def _crop(frame, box):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * EXPAND
    a, b = int(cx - s / 2), int(cy - s / 2)
    s = int(s)
    out = np.zeros((s, s, 3), np.uint8)
    xa, ya, xb, yb = max(a, 0), max(b, 0), min(a + s, W), min(b + s, H)
    if xb > xa and yb > ya:
        out[ya - b:yb - b, xa - a:xb - a] = frame[ya:yb, xa:xb]
    return cv2.resize(out, (SIZE, SIZE))


def tube_windows(path, tracks, tids=None, hop_sec=HOP_SEC, short_ok=True):
    """Yield (time_s, track_id, window[T,224,224,3], box) for each followed person.
    One pass over the video; all tracks share the same window times."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    span = max(T, int(round(WIN_SEC * fps)))
    idx = np.linspace(0, span - 1, T).round().astype(int)
    hop = max(1, int(round(hop_sec * fps)))
    state, emitted, n = {}, set(), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        present = {tid: b for tid, b in tracks.get(n, []) if tids is None or tid in tids}
        for tid, b in present.items():
            s = state.setdefault(tid, {"box": b, "buf": deque(maxlen=span), "seen": deque(maxlen=span), "last": n})
            s["box"], s["last"] = SMOOTH * s["box"] + (1 - SMOOTH) * b, n
        for tid in list(state):
            s = state[tid]
            if n - s["last"] > MAX_GAP_S * fps:
                del state[tid]
                continue
            s["buf"].append(_crop(f, s["box"]))
            s["seen"].append(tid in present)
        n += 1
        if n >= span and (n - span) % hop == 0:
            for tid, s in state.items():
                if len(s["buf"]) == span and sum(s["seen"]) >= MIN_SEEN * span:
                    emitted.add(tid)
                    yield (n - span / 2) / fps, tid, np.stack([s["buf"][i] for i in idx]), s["box"].copy()
    cap.release()
    if short_ok:                                  # clips shorter than one window: one stretched window
        for tid, s in state.items():
            if tid not in emitted and sum(s["seen"]) >= T // 2:
                frames = list(s["buf"])
                j = np.linspace(0, len(frames) - 1, T).round().astype(int)
                yield len(frames) / 2 / fps, tid, np.stack([frames[i] for i in j]), s["box"].copy()