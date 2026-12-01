"""Write the ROI crop of every clip in a folder as a small video, so you can
watch exactly what the model sees (only the person inside the ROI).

  python preview_crops.py --dir data_stack_towels/train/background \
      --roi '[[444,484],[470,746],[664,682],[586,453]]' --out preview/train_bg
"""
import argparse
import os

import cv2

from common import ROI, list_videos, make_crop, parse_roi

ap = argparse.ArgumentParser()
ap.add_argument("--dir", help="folder with clips")
ap.add_argument("--files", nargs="+", help="or: individual clip paths")
ap.add_argument("--roi", help="ROI as JSON (default: ROI in common.py)")
ap.add_argument("--out", default="preview")
ap.add_argument("--no-mask", action="store_true")
a = ap.parse_args()

roi = parse_roi(a.roi) if a.roi else ROI
crop = make_crop(roi, not a.no_mask)
os.makedirs(a.out, exist_ok=True)
if not a.dir and not a.files:
    raise SystemExit("Give --dir or --files")
for path in (a.files or []) + (list_videos(a.dir) if a.dir else []):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    name = os.path.splitext(os.path.basename(path))[0]
    dst = os.path.join(a.out, f"{name}.mp4")
    wr = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (448, 448))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        c = cv2.resize(crop(f), (448, 448))
        cv2.putText(c, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        wr.write(c)
        n += 1
    wr.release()
    print(f"{dst}  ({n / fps:.1f} s)")