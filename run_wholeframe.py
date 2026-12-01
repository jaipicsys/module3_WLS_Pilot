"""Run the trained model on the WHOLE frame (no ROIs, no tiles) and show WHERE
the predicted activity is: the frame areas whose video patches pushed the model
towards that class are boxed and labelled.

How the areas are found: VideoMAE cuts the 2-s clip into 8 x 14 x 14 patches; the
classifier works on their average, so each patch's share of the class score can
be read off exactly (patch features . classifier weights). Patches with the
largest share for the predicted class form the boxes.

  HF_HUB_OFFLINE=1 python run_wholeframe.py
"""
import csv
import os

import cv2
import joblib
import numpy as np
import torch

from common import MEAN, STD, Encoder, backbone_of, iter_windows

VIDEO = "/home/yasmin/EigenState/Activity_Identification/input/caaO2_cut.mkv"
MODEL = "/home/yasmin/EigenState/Activity_Identification/models/v4-kinetics.joblib"
OUT_VIDEO = "/home/yasmin/EigenState/Activity_Identification/output/caaO2_wholeframe.mkv"
OUT_CSV = "/home/yasmin/EigenState/Activity_Identification/output/caaO2_wholeframe.csv"
HOP_SEC = 1.0
BOX_THR = 0.6        # an area = patches with >= 60% of the strongest patch's share
MIN_AREA = 0.005     # ignore areas smaller than 0.5% of the frame
MAX_BOXES = 4

M = joblib.load(MODEL)
pipe, CLASSES = M["clf"], M["classes"]
scaler, lr = pipe.steps[0][1], pipe.steps[-1][1]
enc = Encoder(backbone_of(M))
cfg = enc.model.config
TT, G = cfg.num_frames // cfg.tubelet_size, cfg.image_size // cfg.patch_size
# classifier weights in the space of raw VideoMAE features
W_EFF = np.zeros((len(CLASSES), lr.coef_.shape[1]))
W_EFF[lr.classes_] = lr.coef_ / scaler.scale_
print("model:", MODEL, "| classes:", CLASSES)


@torch.no_grad()
def run(windows):
    x = np.stack(windows)[..., ::-1].astype(np.float32) / 255.0
    x = torch.from_numpy((x - MEAN) / STD).permute(0, 1, 4, 2, 3).to(enc.dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=enc.dev == "cuda"):
        seq = enc.model(pixel_values=x).last_hidden_state
    seq = seq.float().cpu().numpy()                         # B, TT*G*G, 768
    feats = seq.mean(1)
    p = np.zeros((len(feats), len(CLASSES)))
    p[:, lr.classes_] = pipe.predict_proba(feats)
    maps = []
    for b in range(len(feats)):
        c = p[b].argmax()
        v = W_EFF[c] - p[b] @ W_EFF                         # evidence for c against the others
        s = np.maximum(seq[b] @ v, 0).reshape(TT, G, G).mean(0)
        maps.append(s / (s.max() + 1e-8))
    return p, np.stack(maps)


times, P, MAPS, buf, tbuf = [], [], [], [], []
for t, w in iter_windows(VIDEO, lambda f: cv2.resize(f, (224, 224)), hop_sec=HOP_SEC):
    buf.append(w)
    tbuf.append(t)
    if len(buf) == 8:
        p, m = run(buf)
        P.append(p); MAPS.append(m); times += tbuf; buf, tbuf = [], []
        print(f"\r  {times[-1] / 60:5.1f} min", end="", flush=True)
if buf:
    p, m = run(buf)
    P.append(p); MAPS.append(m); times += tbuf
print()
times, P, MAPS = np.array(times), np.concatenate(P), np.concatenate(MAPS)

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
W, H = int(cap.get(3)), int(cap.get(4))


def boxes_of(m):
    big = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    mask = (big >= BOX_THR * big.max()).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    comps = sorted(range(1, n), key=lambda k: -st[k, cv2.CC_STAT_AREA])
    out = []
    for k in comps[:MAX_BOXES]:
        x, y, w, h, a = st[k]
        if a >= MIN_AREA * W * H:
            out.append((int(x), int(y), int(x + w), int(y + h)))
    return big, out


heat, BOXES = [], []
for m in MAPS:
    big, b = boxes_of(m)
    heat.append(cv2.resize(big, (W // 4, H // 4)))
    BOXES.append(b)

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
with open(OUT_CSV, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["time_s", "label", "prob", "boxes_x1y1x2y2"] + CLASSES)
    for t, p, b in zip(times, P, BOXES):
        c = CLASSES[p.argmax()]
        w.writerow([f"{t:.1f}", c, f"{p.max():.3f}", ";".join(" ".join(map(str, bb)) for bb in b)]
                   + [f"{v:.3f}" for v in p])

print("\nMinutes per predicted class:")
for j, c in enumerate(CLASSES):
    print(f"  {c:15s} {(P.argmax(1) == j).sum() * HOP_SEC / 60:5.1f}")

out = cv2.VideoWriter(OUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
n = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    k = int(np.abs(times - n / fps).argmin())
    p, c = P[k], CLASSES[P[k].argmax()]
    if c != "background":
        hm = cv2.applyColorMap((cv2.resize(heat[k], (W, H)) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        f = cv2.addWeighted(f, 0.75, hm, 0.25, 0)
        for (x1, y1, x2, y2) in BOXES[k]:
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 255, 255), 3)
            txt = f"{c} {p.max():.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(f, (x1, max(y1 - th - 10, 0)), (x1 + tw + 8, max(y1, th + 10)), (0, 0, 0), -1)
            cv2.putText(f, txt, (x1 + 4, max(y1 - 6, th + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    order = list(np.argsort(-p))
    cv2.rectangle(f, (10, H - 20 - 26 * len(CLASSES)), (330, H - 10), (0, 0, 0), -1)
    for r, j in enumerate(order):
        col = (0, 255, 255) if r == 0 else (220, 220, 220)
        cv2.putText(f, f"{CLASSES[j]:14s} {p[j]:.2f}", (20, H - 26 * len(CLASSES) + 26 * r),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2 if r == 0 else 1)
    out.write(f)
    n += 1
out.release()
print("Saved", OUT_VIDEO, "and", OUT_CSV)