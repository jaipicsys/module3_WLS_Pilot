#!/usr/bin/env python3
"""
Standalone run of the app's tracker on ONE video.

It uses the app's own PersonTracker (person_tracking.py): your YOLO detector + BoT-SORT + OSNet appearance +
the ID manager (track_people_osnet_frozen.py), frame by frame, exactly as the app does for a camera. No Flask,
no database, no station logic, no pose model. Nothing of the tracking logic is rewritten here: this file only
reads the video, hands each frame to the tracker and writes what comes out.

Every frame is processed (nothing is dropped), so a run is repeatable.

Examples
  python run_video.py --video other_site.mp4 --weights /path/my_detector.pt --reid-model /path/osnet_x1_0_msmt17.pt
  python run_video.py --video clip.mp4 --weights det.pt --reid-model osnet.pt --classes person
  python run_video.py --video clip.mp4 --weights det.pt --reid-model osnet.pt --classes Person,Inspection_Person \\
        --non-operator-classes Inspection_Person --roi "211,524 1360,294 1709,429 1784,689 1735,872 1411,758 622,1073 297,1069"
  python run_video.py --video clip.mp4 --weights det.pt --reid-model osnet.pt --set conf=0.25 imgsz=1280 learn_s=120

What matters for a DIFFERENT detection model
  --classes        which of the model's classes are people (names or ids, comma separated). The model's class names are
                   printed if a name is wrong. Default: tracking.person_classes in config.json.
  --non-operator-classes   classes that get their own ID pool (I1, I2 ...) and never take a P-ID (optional).
  --set conf=...   detector settings of the tracker: conf (lowest confidence), imgsz, ... Any tracker setting can be
                   changed this way; they are the same names as in tracking.overrides of the app's config.json.
  --roi            polygon in pixels of THIS video. Without it the whole frame is used.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="video file (or rtsp:// url)")
    ap.add_argument("--weights", default=None, help="detection model (.pt); default = tracking.person_model in the config")
    ap.add_argument("--reid-model", default=None, help="OSNet weights (.pt or .onnx); default = tracking.reid_model in the config")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--classes", default=None, help="people classes of the detector, e.g. person  or  Person,Inspection_Person  or  0")
    ap.add_argument("--non-operator-classes", default=None, help="classes with their own ID pool, e.g. Inspection_Person")
    ap.add_argument("--person-class", type=int, default=None, help="class id when --classes is not given")
    ap.add_argument("--roi", default=None, help='polygon "x,y x,y x,y ..." in pixels of this video')
    ap.add_argument("--roi-file", default=None, help="json file with a list of [x, y] points")
    ap.add_argument("--max-ids", type=int, default=None, help="closed set: the most people (P-IDs) ever given")
    ap.add_argument("--max-insp-ids", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="tracker settings, e.g. conf=0.25 imgsz=1280 learn_s=120")
    ap.add_argument("--device", default=None, help="auto | cpu | cuda:0 | 0 (default: device in the config, auto = GPU if there is one)")
    ap.add_argument("--camera-id", default="cam1", help="name used in the file names")
    ap.add_argument("--out-dir", default=None, help="default: results_<video name>")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (quick test)")
    ap.add_argument("--overlay-width", type=int, default=1920,
                    help="the overlay is drawn on a canvas this wide, so boxes and text stay readable on a big video "
                         "(2688x1520 becomes 1920x1086). 0 = keep the original size")
    ap.add_argument("--label-scale", type=float, default=1.0, help="size of the ID labels and box lines (1.5 = a third bigger)")
    ap.add_argument("--scale", type=float, default=1.0, help="shrink the written video further (0.5 = half of the canvas)")
    ap.add_argument("--no-video", action="store_true", help="do not write the overlay video")
    ap.add_argument("--no-pose", action="store_true", help="do not draw skeletons (when --weights is a pose model)")
    ap.add_argument("--show", action="store_true", help="show the video while running (q = stop)")
    ap.add_argument("--log-every", type=int, default=200, help="progress line every N frames")
    return ap.parse_args(argv)


def parse_set(items):
    out = {}
    for it in items:
        if "=" not in it:
            sys.exit(f"--set needs KEY=VALUE, got '{it}'")
        k, v = it.split("=", 1)
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v
    return out


def parse_roi(text, path):
    pts = None
    if path:
        pts = json.load(open(path, encoding="utf-8"))
    elif text:
        pts = [[float(a) for a in p.split(",")] for p in text.replace(";", " ").split()]
    if pts is None:
        return None
    if len(pts) < 3 or any(len(p) != 2 for p in pts):
        sys.exit("the ROI needs at least 3 points, each as x,y")
    return [[int(round(x)), int(round(y))] for x, y in pts]


def split_list(text):
    return [c.strip() for c in text.split(",") if c.strip()] if text is not None else None


def find_file(name, models_dir):
    for cand in (Path(name), HERE / models_dir / name, HERE / name):
        if cand.exists():
            return str(cand.resolve())
    return None


SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]   # COCO 17 keypoints


def draw_pose(vis, tracks, s, cv2, kp_conf=0.4):
    """Skeleton of every tracked person, from the keypoints of the same single YOLO-pose inference."""
    k = max(1.0, vis.shape[1] / 1920.0)
    for t in tracks:
        kp = t.get("kpts")
        if kp is None or t.get("outside"):
            continue
        pts = [(int(round(x * s)), int(round(y * s))) if c >= kp_conf else None for x, y, c in kp]
        for a, b in SKELETON:
            if a < len(pts) and b < len(pts) and pts[a] and pts[b]:
                cv2.line(vis, pts[a], pts[b], (255, 200, 0), max(1, int(round(2 * k))), cv2.LINE_AA)
        for i, p in enumerate(pts):
            if p:
                cv2.circle(vis, p, max(2, int(round(4 * k))), (0, 0, 255) if i in (9, 10) else (0, 255, 0), -1)  # wrists red


def draw_tracks(vis, tracks, s, tp, cv2, np, trails, mgr, label_scale, trail_len):
    """Boxes, ID labels and foot trails, drawn like the standalone script does (tp.color_for, tp.pid_name).
    Pure drawing: nothing here feeds back into the tracker. s = canvas width / video width."""
    k = max(1.0, vis.shape[1] / 1920.0) * label_scale
    line, fs, font = max(2, int(round(3 * k))), 0.9 * k, cv2.FONT_HERSHEY_SIMPLEX
    tag = {"relinked": " RELINK", "swapped": " SWAP", "reassigned": " MOVE"}
    for t in tracks:
        gid, lid = t["gid"], t["lid"]
        x1, y1, x2, y2 = [int(round(float(v) * s)) for v in t["box"]]
        outside = bool(t.get("outside"))
        col = (160, 160, 160) if outside else tp.color_for(gid)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 1 if outside else line)
        label = (tp.pid_name(gid) if gid > 0 else f"? t{lid}") + ("" if outside else tag.get(t["state"], "")) + (" (out)" if outside else "")
        (tw, th), _ = cv2.getTextSize(label, font, fs, 2)
        top = y1 - th - 10
        if top < 0:                                    # box at the top edge: put the label inside the box
            top = y1
        cv2.rectangle(vis, (x1, top), (x1 + tw + 8, top + th + 10), col, -1)
        cv2.putText(vis, label, (x1 + 4, top + th + 3), font, fs, (0, 0, 0), 2, cv2.LINE_AA)
        if gid > 0 and trail_len and not outside:
            trails.setdefault(gid, __import__("collections").deque(maxlen=trail_len)).append((int((x1 + x2) / 2), y2))
    if trail_len:
        for gid, tr in trails.items():
            p = mgr.people.get(gid) if mgr is not None else None
            if p is not None and p.local_id is not None and len(tr) > 1:
                cv2.polylines(vis, [np.array(tr, np.int32)], False, tp.color_for(gid), max(2, int(round(2 * k))))


def main(argv=None):
    a = parse_args(argv)
    import config_utils                                   # the package's own tiny module
    cfg = json.load(open(a.config, encoding="utf-8"))
    config_utils.CONFIG.clear()
    config_utils.CONFIG.update(cfg)
    C = config_utils.CONFIG
    tr = C.setdefault("tracking", {})
    models_dir = C.get("models_dir", "models")

    # ---- command-line choices override the config ----
    for key, val, label in (("person_model", a.weights, "detection model (--weights)"), ("reid_model", a.reid_model, "OSNet weights (--reid-model)")):
        name = val or tr.get(key)
        if not name:
            sys.exit(f"no {label}: give it on the command line or set tracking.{key} in the config")
        path = find_file(name, models_dir)
        if not path:
            sys.exit(f"{label} not found: {name}")
        tr[key] = path
    if a.classes is not None:
        tr["person_classes"] = split_list(a.classes)
    if a.non_operator_classes is not None:
        tr["non_operator_classes"] = split_list(a.non_operator_classes)
    if a.person_class is not None:
        tr["person_class"] = a.person_class
    if a.max_ids is not None:
        tr["max_ids"] = a.max_ids
    if a.max_insp_ids is not None:
        tr["max_insp_ids"] = a.max_insp_ids
    if a.set:
        tr.setdefault("overrides", {}).update(parse_set(a.set))
    tr["auto_fps"] = False                                # the video's own fps is used (set_source_fps below)
    if a.device:
        C["device"] = a.device

    is_stream = a.video.lower().startswith(("rtsp://", "rtmp://", "http://", "https://"))
    if not is_stream and not os.path.exists(a.video):
        sys.exit(f"video not found: {a.video}")
    stem = "stream" if is_stream else Path(a.video).stem
    out = Path(a.out_dir or f"results_{stem}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    roi = parse_roi(a.roi, a.roi_file)

    device = C.get("device", "auto")
    if device == "auto":
        try:
            import torch
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            device = "cpu"
    half = device != "cpu"

    import cv2
    import numpy as np
    import person_tracking                                # imported only now: it reads the config at import time
    import track_people_osnet_frozen as tp
    person_tracking.BASE_DIR = out                        # tracking_runtime/ and logs/ go into the output folder

    print(f"[run] video={a.video}\n[run] detector={tr['person_model']}\n[run] reid={tr['reid_model']}\n[run] device={device}  "
          f"roi={'yes' if roi else 'no (whole frame)'}  batch_inference={'ON' if (C.get('batch_inference') or {}).get('enabled') else 'off'}")
    try:
        tracker = person_tracking.PersonTracker(a.camera_id, device, half, roi=roi)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"\nERROR: {exc}\n(Class names are those of YOUR detector: pass --classes with names from the list above; "
                 f"tracker setting names must exist in the app: see --set.)")

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    tracker.set_source_fps(fps)
    print(f"[run] {W}x{H} @ {tracker.fps:.2f} fps, {total or '?'} frames")

    writer, trails = None, {}
    want_video = not a.no_video
    roi_pts = np.array(roi, np.float32) if roi else None
    trail_len = int(getattr(tracker.args, "trail", 0) or 0)

    n, visible_total, t0 = 0, 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (a.max_frames and n >= a.max_frames):
                break
            tracks = tracker.update(frame)
            visible_total += len(tracks)
            n += 1
            if want_video or a.show:
                if a.overlay_width and W > a.overlay_width:
                    sc = a.overlay_width / W
                    vis = cv2.resize(frame, (a.overlay_width, int(round(H * sc))), interpolation=cv2.INTER_AREA)
                else:
                    sc, vis = 1.0, frame
                if roi_pts is not None:
                    cv2.polylines(vis, [np.round(roi_pts * sc).astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), max(2, int(round(3 * max(1.0, vis.shape[1] / 1920.0)))))
                if not a.no_pose:
                    draw_pose(vis, tracks, sc, cv2)
                draw_tracks(vis, tracks, sc, tp, cv2, np, trails, tracker.mgr, a.label_scale, trail_len)
                tracker.draw_debug(vis, [dict(t, box=np.asarray(t["box"], np.float32) * sc) for t in tracks])
                shown = cv2.resize(vis, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA) if a.scale != 1.0 else vis
                if want_video and writer is None:
                    writer = cv2.VideoWriter(str(out / f"{stem}_tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), tracker.fps, (shown.shape[1], shown.shape[0]))
                if writer is not None:
                    writer.write(shown)
                if a.show:
                    cv2.imshow("tracker", shown)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if a.log_every and n % a.log_every == 0 and tracker.mgr is not None:
                ppl = tracker.mgr.people
                print(f"[run] frame {n}{'/' + str(total) if total else ''}  {n / (time.time() - t0):.1f} fps  "
                      f"P-IDs {sum(1 for g in ppl if g < getattr(tp, 'INSP_BASE', 1000))}  "
                      f"inspector IDs {sum(1 for g in ppl if g >= getattr(tp, 'INSP_BASE', 1000))}", flush=True)
    except KeyboardInterrupt:
        print("\n[run] stopped by you - finishing the files")
    finally:
        try:
            tracker.write_summary()
        except Exception as exc:  # noqa: BLE001
            print(f"[run] summary failed: {exc}")
        cap.release()
        if writer is not None:
            writer.release()
        if a.show:
            cv2.destroyAllWindows()

    elapsed = time.time() - t0
    run_dir = out / "tracking_runtime"
    tracks_f = sorted(run_dir.glob(f"{a.camera_id}_*_tracks.txt"))[-1:]
    events_f = sorted(run_dir.glob(f"{a.camera_id}_*_events.txt"))[-1:]
    settings = {k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v)) for k, v in vars(tracker.args).items()}
    info = {"command": " ".join(sys.argv), "video": a.video, "frames": n, "seconds": round(elapsed, 1), "avg_fps": round(n / max(elapsed, 1e-9), 2),
            "video_fps": tracker.fps, "resolution": [W, H], "device": device, "detector": tr["person_model"], "reid_model": tr["reid_model"],
            "person_classes": tracker.person_classes, "non_operator_classes": sorted(tracker.non_operator_classes), "roi": roi,
            "batch_inference": C.get("batch_inference"), "tracker_settings_used": settings}
    json.dump(info, open(out / "run_info.json", "w"), indent=1)
    ppl = tracker.mgr.people if tracker.mgr is not None else {}
    print(f"\n[run] done: {n} frames in {elapsed:.0f} s ({info['avg_fps']} fps).  "
          f"P-IDs {sum(1 for g in ppl if g < getattr(tp, 'INSP_BASE', 1000))}, inspector IDs {sum(1 for g in ppl if g >= getattr(tp, 'INSP_BASE', 1000))}")
    print(f"[run] results in {out}")
    for f in tracks_f + events_f:
        print(f"      {f.relative_to(out)}")
    if want_video and (out / f"{stem}_tracked.mp4").exists():
        print(f"      {stem}_tracked.mp4")
    print("      run_info.json  (every tracker setting that was used)")
    return {"frames": n, "visible_total": visible_total, "out": out, "tracks": tracks_f[0] if tracks_f else None,
            "events": events_f[0] if events_f else None, "info": info}


if __name__ == "__main__":
    main()