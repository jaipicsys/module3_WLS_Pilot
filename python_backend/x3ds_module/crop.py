"""Person-box crop, byte-identical to how person_multi.joblib was trained.

This mirrors person_lib._crop() from the Activity_Identification_x3ds project.
Do NOT "improve" it: the classifier only works on crops that look exactly like
its training data.

Two details differ from videomae_service.crop_person() and both matter:
  1. the crop is ZERO-PADDED when the enlarged box runs off the frame edge,
     it is not clipped to the frame (clipping changes the person's scale);
  2. the box is SMOOTHED over time (SMOOTH), as it was during training.
"""
import cv2
import numpy as np

SIZE = 182        # X3D-S input size
EXPAND = 1.5      # crop = person box enlarged 1.5x (keeps hands, towels, box in view)
SMOOTH = 0.6      # box smoothing between frames (0 = none)


def crop_person(frame_bgr, box, expand=EXPAND, size=SIZE):
    """person box -> size x size BGR crop, zero-padded at the frame edges.

    box is (x1, y1, x2, y2) in original pixel coordinates. Returns None when the
    box is degenerate.
    """
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    s = max(x2 - x1, y2 - y1) * expand
    a, b = int(cx - s / 2), int(cy - s / 2)
    s = int(s)
    if s < 8:
        return None
    out = np.zeros((s, s, 3), np.uint8)
    xa, ya = max(a, 0), max(b, 0)
    xb, yb = min(a + s, W), min(b + s, H)
    if xb > xa and yb > ya:
        out[ya - b:yb - b, xa - a:xb - a] = frame_bgr[ya:yb, xa:xb]
    return cv2.resize(out, (size, size))


def smooth_box(prev, new, alpha=SMOOTH):
    """Exponentially smooth the box, as person_lib does while building windows."""
    new = np.asarray(new, np.float32)
    if prev is None:
        return new
    return alpha * np.asarray(prev, np.float32) + (1.0 - alpha) * new
