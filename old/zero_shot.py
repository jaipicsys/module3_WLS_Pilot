"""Zero-shot VideoMAE on the whole frame + WHERE it looks.

For every 2-s window (one per second) the pretrained classifier gives its top
class, and a Grad-CAM style heat-map over VideoMAE's 14x14 patch grid shows
which part of the frame drove that class. The hottest region is drawn as a box.

  python zero_shot_cam.py

Outputs (in OUT_DIR):
  zero_shot_cam.mkv        video: heat-map + box + top-3 classes
  zero_shot_cam.csv        per window: top-3 classes, scores, box (x1,y1,x2,y2)
"""
import csv
import os

import cv2
import numpy as np
import torch

from common import MEAN, STD, iter_windows

VIDEO = "/home/yasmin/EigenState/Excavator/tracking/input/packing.mp4"
MODEL_ID = "MCG-NJU/videomae-base-finetuned-kinetics"     # or "MCG-NJU/videomae-base-finetuned-ssv2"
OUT_DIR = "/home/yasmin/EigenState/Activity_Identification/output"
HOP_SEC = 1.0
BOX_THR = 0.6          # box = region where heat >= 60% of its max

from transformers import VideoMAEForVideoClassification

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = VideoMAEForVideoClassification.from_pretrained(MODEL_ID).to(dev).eval()
labels = model.config.id2label
cfg = model.config
T_TOK = cfg.num_frames // cfg.tubelet_size          # 8
G = cfg.image_size // cfg.patch_size                # 14
os.makedirs(OUT_DIR, exist_ok=True)


def whole_frame(frame):
    return cv2.resize(frame, (cfg.image_size, cfg.image_size))


def explain(windows):
    """Return (probs[B, C], cams[B, G, G]) for a batch of windows."""
    x = np.stack(windows)[..., ::-1].astype(np.float32) / 255.0
    x = torch.from_numpy((x - MEAN) / STD).permute(0, 1, 4, 2, 3).to(dev)
    # The map only needs gradients w.r.t. the LAST layer's tokens, so the heavy
    # encoder runs without gradients (same memory as normal inference).
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
        seq = model.videomae(pixel_values=x).last_hidden_state      # B, T*G*G, D
    seq = seq.float().detach().requires_grad_(True)
    pooled = model.fc_norm(seq.mean(1)) if model.fc_norm is not None else seq[:, 0]
    logits = model.classifier(pooled)
    top = logits.argmax(1)
    model.zero_grad()
    logits.gather(1, top[:, None]).sum().backward()
    cam = torch.relu((seq.grad * seq).sum(-1))                       # B, T*G*G
    cam = cam.reshape(len(windows), T_TOK, G, G).mean(1)             # average over time
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
    return torch.softmax(logits.detach().float(), -1).cpu().numpy(), cam.detach().cpu().numpy()


times, probs, cams, buf, tbuf = [], [], [], [], []
for t, w in iter_windows(VIDEO, whole_frame, hop_sec=HOP_SEC):
    buf.append(w)
    tbuf.append(t)
    if len(buf) == 4:
        p, c = explain(buf)
        probs.append(p); cams.append(c); times += tbuf; buf, tbuf = [], []
        if len(times) % 60 == 0:
            print(f"\r  {times[-1] / 60:5.1f} min", end="", flush=True)
if buf:
    p, c = explain(buf)
    probs.append(p); cams.append(c); times += tbuf
print()
times, probs, cams = np.array(times), np.concatenate(probs), np.concatenate(cams)
top3 = np.argsort(-probs, 1)[:, :3]

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
W, H = int(cap.get(3)), int(cap.get(4))


def box_of(cam):
    """Upsample heat-map to the frame and return the box of the hottest region."""
    big = cv2.resize(cam, (W, H), interpolation=cv2.INTER_CUBIC)
    mask = (big >= BOX_THR * big.max()).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return big, None
    k = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    x, y, w, h = stats[k, :4]
    return big, (int(x), int(y), int(x + w), int(y + h))


heat, boxes = [], []
for c in cams:
    big, b = box_of(c)
    heat.append(cv2.resize(big, (W // 4, H // 4)))      # keep small in memory
    boxes.append(b)

with open(os.path.join(OUT_DIR, "zero_shot_cam.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["time_s", "top1", "p1", "top2", "p2", "top3", "p3", "x1", "y1", "x2", "y2"])
    for t, idx, p, b in zip(times, top3, probs, boxes):
        w.writerow([f"{t:.1f}"] + [x for i in idx for x in (labels[i], f"{p[i]:.3f}")]
                   + (list(b) if b else ["", "", "", ""]))

out = cv2.VideoWriter(os.path.join(OUT_DIR, "zero_shot_cam.mkv"),
                      cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
n = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    k = int(np.abs(times - n / fps).argmin())
    hm = cv2.applyColorMap((cv2.resize(heat[k], (W, H)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    f = cv2.addWeighted(f, 0.65, hm, 0.35, 0)
    b = boxes[k]
    if b:
        cv2.rectangle(f, b[:2], b[2:], (0, 255, 255), 3)
        cv2.putText(f, f"{labels[top3[k, 0]]} {probs[k, top3[k, 0]]:.2f}", (b[0], max(b[1] - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.rectangle(f, (10, H - 135), (620, H - 10), (0, 0, 0), -1)       # top-3 panel, bottom-left
    for j, i in enumerate(top3[k]):
        cv2.putText(f, f"{labels[i]}  {probs[k, i]:.2f}", (20, H - 100 + 38 * j),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    out.write(f)
    n += 1
    if n % int(fps * 60) == 0:
        print(f"\r  writing: {n / fps / 60:4.0f} min", end="", flush=True)
out.release()
print("\nSaved", os.path.join(OUT_DIR, "zero_shot_cam.mkv"))