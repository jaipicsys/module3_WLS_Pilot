"""Face/head anonymisation for the saved / streamed output video.

Same method as EigenState/Face_Blur/face_blur.py:
  - head box from the 5 COCO head keypoints (nose, eyes, ears) of a pose detection,
    falling back to the top part of the person box when the head keypoints are weak;
  - elliptical, feathered, double-pass Gaussian blur on that head box;
  - boxes are held for a few frames to avoid flicker on missed detections.

The difference: no extra model pass. It reuses the pipeline's full-frame pose result
(logics.py, pose_mode "full_frame") and the tracked person boxes, so it costs only the blur.
Config: config.json -> "face_blur".
"""
import cv2
import numpy as np

HEAD_KPTS = [0, 1, 2, 3, 4]  # nose, l_eye, r_eye, l_ear, r_ear (COCO)


def head_box(person_box, kxy=None, kconf=None, kpt_conf=0.4, pad=1.0):
    """face_blur.head_boxes() for one person: keypoint head box, else top of the person box."""
    x1, y1, x2, y2 = person_box
    pw, ph = x2 - x1, y2 - y1
    if kxy is not None and kconf is not None:
        k = kxy[HEAD_KPTS]
        good = k[kconf[HEAD_KPTS] > kpt_conf]
        if len(good) >= 2:
            cx, cy = good[:, 0].mean(), good[:, 1].mean()
            spread = max(np.ptp(good[:, 0]), np.ptp(good[:, 1]))
            size = max(spread * 2.2, pw * 0.35, 18)
            size = min(size, pw * 0.9) if pw > 40 else size
            size *= pad
            return (cx - size / 2, cy - size * 0.6, cx + size / 2, cy + size * 0.5)
    hw = pw * 0.6
    cx = (x1 + x2) / 2
    hh = min(ph * 0.22, hw * 1.3)
    return (cx - hw / 2, y1 - hh * 0.05, cx + hw / 2, y1 + hh)


def blur_regions(frame, boxes, ksize_factor=0.5, work_px=48):
    """Elliptical, feathered, double-pass Gaussian blur (same as Face_Blur/face_blur.py).
    work_px: the blur is computed on a copy of the head region shrunk to at most this size and
    scaled back up - visually the same for a blur this strong, ~5-10x cheaper on big heads."""
    H, W = frame.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(int(x1), 0), max(int(y1), 0)
        x2, y2 = min(int(x2), W), min(int(y2), H)
        w, h = x2 - x1, y2 - y1
        if w < 4 or h < 4:
            continue
        roi = frame[y1:y2, x1:x2]
        s = min(1.0, work_px / max(w, h)) if work_px else 1.0
        sw, sh = max(2, round(w * s)), max(2, round(h * s))
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1.0 else roi
        k = int(max(w, h) * ksize_factor) | 1
        k = max(k, 15)
        ks = max(3, int(k * s) | 1)
        blurred = cv2.GaussianBlur(small, (ks, ks), 0)
        blurred = cv2.GaussianBlur(blurred, (ks, ks), 0)  # double pass = stronger
        mask = np.zeros((sh, sw), np.uint8)
        cv2.ellipse(mask, (sw // 2, sh // 2), (sw // 2, sh // 2), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(sw, sh) * 0.05 + 1)
        if s < 1.0:
            blurred = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        a = (mask.astype(np.float32) / 255.0)[..., None]
        frame[y1:y2, x1:x2] = (blurred * a + roi * (1 - a)).astype(np.uint8)
    return frame


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


class FaceBlurrer:
    def __init__(self, cfg):
        self.enabled = bool(cfg.get("enabled", False))
        self.det_conf = float(cfg.get("det_conf", 0.15))      # pose detections used for blurring
        self.kpt_conf = float(cfg.get("kpt_conf", 0.4))
        self.pad = float(cfg.get("pad", 1.0))
        self.ksize_factor = float(cfg.get("ksize_factor", 0.5))
        self.hold = int(cfg.get("hold_frames", 5))
        self.work_px = int(cfg.get("work_px", 48))
        self.use_tracks = bool(cfg.get("use_tracked_persons", True))
        self._tracks = []  # [box, ttl]

    def apply(self, frame, pose=None, person_boxes=()):
        """pose = (boxes Nx4, kxy Nx17x2, kconf Nx17) of the full-frame pose pass, or None.
        person_boxes = tracked person boxes; those without a pose get the top-of-box fallback."""
        dets = []
        pboxes = []
        if pose is not None:
            pb, kxy, kconf = pose
            for i in range(len(pb)):
                dets.append(head_box(pb[i], kxy[i], kconf[i], self.kpt_conf, self.pad))
            pboxes = list(pb)
        if self.use_tracks:
            for b in person_boxes:
                if all(iou(b, q) < 0.3 for q in pboxes):
                    dets.append(head_box(b, pad=self.pad))

        new = [[d, self.hold] for d in dets]
        for box, ttl in self._tracks:
            if ttl > 1 and all(iou(box, d) < 0.2 for d in dets):
                new.append([box, ttl - 1])
        self._tracks = new
        return blur_regions(frame, [t[0] for t in new], self.ksize_factor, self.work_px)
