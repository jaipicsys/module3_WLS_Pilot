"""Pose-based activity features: YOLO11-pose keypoints per tracked person
(BoT-SORT, same tracker as before) -> 2-s windows -> movement/posture features.

Poses are cached per video + pose model in pose/poses/<video>__<id>__<model>.npz.
"""
import hashlib
import os

import cv2
import numpy as np

POSE_MODEL = os.environ.get("POSE_MODEL", "yolo11m-pose.pt")
TRACKER = os.environ.get("TRACKER", "botsort.yaml")
KP_CONF = 0.3          # keypoints below this confidence are treated as missing
WIN_SEC = 2.0
MIN_COVER = 0.5        # a window needs the person in >= 50% of its frames

# COCO-17 keypoints
NOSE, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP = 0, 5, 6, 7, 8, 9, 10, 11, 12
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def _vid_key(path):
    st = os.stat(path)
    return hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()[:10]


def video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(3)), int(cap.get(4))
    cap.release()
    return fps, W, H


CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poses")   # pose/poses/


def pose_track(path, cache_dir=CACHE_DIR, conf=0.3):
    """{track_id: {"f": frames[n], "box": [n,4], "kp": [n,17,3]}} for every person."""
    det = os.path.splitext(os.path.basename(POSE_MODEL))[0]
    cf = os.path.join(cache_dir, f"{os.path.splitext(os.path.basename(path))[0]}__{_vid_key(path)}__{det}.npz")
    if not os.path.exists(cf):
        from ultralytics import YOLO
        model = YOLO(POSE_MODEL)
        F, I, B, K = [], [], [], []
        for i, r in enumerate(model.track(source=path, stream=True, persist=True, tracker=TRACKER,
                                          classes=[0], conf=conf, verbose=False)):
            if r.boxes is None or r.boxes.id is None or r.keypoints is None:
                continue
            ids = r.boxes.id.cpu().numpy().astype(int)
            F += [i] * len(ids)
            I += list(ids)
            B.append(r.boxes.xyxy.cpu().numpy())
            K.append(r.keypoints.data.cpu().numpy())
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(cf, f=np.array(F, int), id=np.array(I, int),
                            box=np.concatenate(B) if B else np.zeros((0, 4)),
                            kp=np.concatenate(K) if K else np.zeros((0, 17, 3)))
    d = np.load(cf)
    tracks = {}
    for tid in np.unique(d["id"]):
        m = d["id"] == tid
        o = np.argsort(d["f"][m])
        tracks[int(tid)] = {"f": d["f"][m][o], "box": d["box"][m][o], "kp": d["kp"][m][o]}
    return tracks


def roi_overlap(tracks, roi, W, H):
    """{track_id: (mean share of the box inside the ROI, frames)}."""
    s = 4
    mask = np.zeros((H // s + 1, W // s + 1), np.uint8)
    cv2.fillPoly(mask, [(np.asarray(roi) / s).astype(np.int32)], 1)
    out = {}
    for tid, t in tracks.items():
        b = np.clip((t["box"] / s).astype(int), 0, [mask.shape[1], mask.shape[0]] * 2)
        ins = [mask[y1:y2, x1:x2].sum() / max((x2 - x1) * (y2 - y1), 1) for x1, y1, x2, y2 in b]
        out[tid] = (float(np.mean(ins)), len(b))
    return out


def pick_track(tracks, roi, W, H, min_overlap=0.2):
    ov = roi_overlap(tracks, roi, W, H)
    if not ov:
        return None, 0.0
    best = max(ov, key=lambda t: ov[t][0] * ov[t][1])
    return (best, ov[best][0]) if ov[best][0] >= min_overlap else (None, ov[best][0])


def windows(track, fps, hop_sec=0.5, short_ok=True):
    """Yield (centre_time_s, slice) of 2-s windows along one track."""
    f = track["f"]
    if len(f) == 0:
        return
    w, hop = int(round(WIN_SEC * fps)), max(1, int(round(hop_sec * fps)))
    emitted = False
    for start in range(int(f[0]), int(f[-1]) - w + 2, hop):
        a, b = np.searchsorted(f, start), np.searchsorted(f, start + w)
        if b - a >= MIN_COVER * w:
            emitted = True
            yield (start + w / 2) / fps, slice(a, b)
    if short_ok and not emitted and len(f) >= 8:          # clip shorter than 2 s: use all of it
        yield (f[0] + f[-1]) / 2 / fps, slice(0, len(f))


def _nan(fn, x):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = fn(x)
    return 0.0 if v is None or not np.isfinite(v) else float(v)


FEATURE_NAMES = []


def features(track, sl, fps):
    """Movement and posture features of one person over one window.
    Coordinates are relative to the box centre and divided by the box height,
    so they do not depend on camera distance or resolution."""
    kp, box, fr = track["kp"][sl], track["box"][sl], track["f"][sl]
    h = np.maximum(box[:, 3] - box[:, 1], 1.0)
    cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2
    X = (kp[..., 0] - cx[:, None]) / h[:, None]
    Y = (kp[..., 1] - cy[:, None]) / h[:, None]
    bad = kp[..., 2] < KP_CONF
    X[bad], Y[bad] = np.nan, np.nan
    dt = np.maximum(np.diff(fr), 1) / fps
    feats, names = [], []

    def add(name, v):
        names.append(name)
        feats.append(v)

    for j, n in [(NOSE, "nose"), (LSH, "lshoulder"), (RSH, "rshoulder"), (LEL, "lelbow"), (REL, "relbow"),
                 (LWR, "lwrist"), (RWR, "rwrist"), (LHIP, "lhip"), (RHIP, "rhip")]:
        add(f"{n}_x_mean", _nan(np.nanmean, X[:, j])); add(f"{n}_y_mean", _nan(np.nanmean, Y[:, j]))
        add(f"{n}_x_std", _nan(np.nanstd, X[:, j])); add(f"{n}_y_std", _nan(np.nanstd, Y[:, j]))
    shx, shy = np.nanmean(X[:, [LSH, RSH]], 1), np.nanmean(Y[:, [LSH, RSH]], 1)
    hpx, hpy = np.nanmean(X[:, [LHIP, RHIP]], 1), np.nanmean(Y[:, [LHIP, RHIP]], 1)
    for w, sh, el, n in [(LWR, LSH, LEL, "l"), (RWR, RSH, REL, "r")]:
        vx, vy = np.diff(X[:, w]) / dt, np.diff(Y[:, w]) / dt
        sp = np.sqrt(vx ** 2 + vy ** 2)
        add(f"{n}wrist_speed_mean", _nan(np.nanmean, sp)); add(f"{n}wrist_speed_max", _nan(np.nanmax, sp))
        add(f"{n}wrist_speed_std", _nan(np.nanstd, sp)); add(f"{n}wrist_vy_absmean", _nan(np.nanmean, np.abs(vy)))
        add(f"{n}wrist_path", _nan(np.nansum, sp * dt))
        ok = ~np.isnan(X[:, w])
        add(f"{n}wrist_net_move", float(np.hypot(X[ok, w][-1] - X[ok, w][0], Y[ok, w][-1] - Y[ok, w][0])) if ok.sum() > 1 else 0.0)
        rel = Y[:, w] - Y[:, sh]
        add(f"{n}wrist_above_sh_mean", _nan(np.nanmean, rel)); add(f"{n}wrist_above_sh_min", _nan(np.nanmin, rel))
        add(f"{n}wrist_above_sh_max", _nan(np.nanmax, rel))
        ext = np.hypot(X[:, w] - X[:, sh], Y[:, w] - Y[:, sh])
        add(f"{n}arm_ext_mean", _nan(np.nanmean, ext)); add(f"{n}arm_ext_max", _nan(np.nanmax, ext))
        add(f"{n}arm_ext_std", _nan(np.nanstd, ext))
        a = np.stack([X[:, sh] - X[:, el], Y[:, sh] - Y[:, el]], 1)
        b = np.stack([X[:, w] - X[:, el], Y[:, w] - Y[:, el]], 1)
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-6)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        add(f"{n}elbow_angle_mean", _nan(np.nanmean, ang)); add(f"{n}elbow_angle_std", _nan(np.nanstd, ang))
        add(f"{n}wrist_seen", float(ok.mean()))
    torso = np.degrees(np.arctan2(shx - hpx, -(shy - hpy)))          # 0 = upright
    add("torso_bend_mean", _nan(np.nanmean, np.abs(torso))); add("torso_bend_std", _nan(np.nanstd, torso))
    ww = np.hypot(X[:, LWR] - X[:, RWR], Y[:, LWR] - Y[:, RWR])
    add("wrists_dist_mean", _nan(np.nanmean, ww)); add("wrists_dist_std", _nan(np.nanstd, ww))
    bsp = np.hypot(np.diff(cx), np.diff(cy)) / h[1:] / dt
    add("body_speed_mean", _nan(np.nanmean, bsp)); add("body_speed_max", _nan(np.nanmax, bsp))
    add("box_h_change", float(np.std(h) / np.mean(h)))
    if not FEATURE_NAMES:
        FEATURE_NAMES.extend(names)
    return np.array(feats, np.float32)


def draw_pose(frame, kp, col):
    for a, b in SKELETON:
        if kp[a, 2] >= KP_CONF and kp[b, 2] >= KP_CONF:
            cv2.line(frame, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), col, 2)
    for j in range(17):
        if kp[j, 2] >= KP_CONF:
            r = 5 if j in (LWR, RWR) else 3
            cv2.circle(frame, tuple(kp[j, :2].astype(int)), r, (0, 255, 255) if j in (LWR, RWR) else col, -1)
