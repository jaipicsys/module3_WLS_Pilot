"""Test a multi-class model on the 'test' rows of the manifest.

  python test_multi.py --model models/v2-multi.joblib
  python test_multi.py --model models/v2-multi.joblib --vis-dir vis_multi
By default it reads the manifest file the model was trained from (current
contents) and the ROIs saved in the model; override with --manifest / --ops.
"""
import argparse
import os

import cv2
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from common import Encoder, load_manifest, load_operators, make_crop, video_features

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--manifest", help="default: the manifest the model was trained from")
ap.add_argument("--ops", help="default: ROIs saved in the model")
ap.add_argument("--vis-dir")
ap.add_argument("--split", default="test", choices=["test", "val"])
ap.add_argument("--json", help="save per-class metrics + confusion matrix here")
a = ap.parse_args()

M = joblib.load(a.model)
if M.get("type") != "multi" or "manifest" not in M:
    raise SystemExit("Not a manifest-based multi-class model.")
CLASSES, clf = M["classes"], M["clf"]
OPS = load_operators(a.ops, False) if a.ops else {k: np.array(v, np.int32) for k, v in M["ops"].items()}
man = a.manifest or M["manifest"]
rows = [r for r in load_manifest(man) if r["split"] == a.split]
print(f"classes: {CLASSES}\nmanifest: {man}  ({len(rows)} {a.split} rows)")
from common import backbone_of
enc = Encoder(backbone_of(M))
print("backbone:", enc.model_id)


def full_proba(X):
    out = np.zeros((len(X), len(CLASSES)))
    out[:, clf.classes_] = clf.predict_proba(X)
    return out


Y, P, res = [], [], []
for r in rows:
    if r["label"] not in CLASSES:
        print(f"skip (label not in model): line {r['line']} {r['label']}")
        continue
    if r["operator"] not in OPS or not os.path.isfile(r["path"]):
        print(f"skip (unknown operator or missing file): line {r['line']}")
        continue
    roi = OPS[r["operator"]]
    t, x = video_features(r["path"], enc, make_crop(roi, True))
    if len(x) == 0:
        continue
    p = full_proba(x)
    Y += [CLASSES.index(r["label"])] * len(p)
    P.append(p)
    res.append((f"{r['operator']}/{os.path.basename(r['path'])}", r["label"], len(p), p.mean(0)))
    if a.vis_dir:
        out_dir = os.path.join(a.vis_dir, r["operator"])
        os.makedirs(out_dir, exist_ok=True)
        cap = cv2.VideoCapture(r["path"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        W, H = int(cap.get(3)), int(cap.get(4))
        wr = cv2.VideoWriter(os.path.join(out_dir, os.path.basename(r["path"])),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        n = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            j = int(np.abs(t - n / fps).argmin())
            c = CLASSES[p[j].argmax()]
            col = (160, 160, 160) if c == "background" else (0, 200, 0)
            cv2.polylines(f, [roi], True, col, 3)
            cv2.putText(f, f"{r['operator']}: {c} {p[j].max():.2f}",
                        (int(roi[:, 0].min()), int(max(roi[:, 1].min() - 10, 25))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            wr.write(f)
            n += 1
        wr.release()

if not res:
    raise SystemExit("No usable test rows.")
Y, P = np.array(Y), np.concatenate(P)
pred = P.argmax(1)
print("\nWINDOW level:")
print(classification_report(Y, pred, labels=range(len(CLASSES)), target_names=CLASSES,
                            digits=3, zero_division=0))
print("confusion (rows = true, cols = predicted):", CLASSES)
print(confusion_matrix(Y, pred, labels=range(len(CLASSES))))

print("\nCLIP level (prediction = class with highest mean probability):")
print(f"  {'clip':40s} {'true':14s} {'pred':14s} {'win':>4s}  "
      + " ".join(f"{c[:10]:>10s}" for c in CLASSES))
ok = 0
for name, lab, n, mp in res:
    pr = CLASSES[mp.argmax()]
    ok += pr == lab
    print(f"  {name:40s} {lab:14s} {pr:14s} {n:4d}  " + " ".join(f"{v:10.2f}" for v in mp)
          + ("  ✓" if pr == lab else "  ✗"))
print(f"\nClip accuracy: {ok}/{len(res)}")

from sklearn.metrics import f1_score, precision_recall_fscore_support
pr, rc, f1, sup = precision_recall_fscore_support(Y, pred, labels=range(len(CLASSES)), zero_division=0)
macro = f1_score(Y, pred, labels=range(len(CLASSES)), average="macro", zero_division=0)
print(f"Macro-F1 (window level): {macro:.3f}")
if a.json:
    import json
    json.dump({"model": a.model, "backbone": M.get("backbone"), "split": a.split, "classes": CLASSES,
               "per_class": {c: {"precision": round(float(p), 3), "recall": round(float(r), 3),
                                 "f1": round(float(f), 3), "windows": int(s)}
                             for c, p, r, f, s in zip(CLASSES, pr, rc, f1, sup)},
               "macro_f1": round(float(macro), 3), "window_accuracy": round(float((pred == Y).mean()), 3),
               "clip_accuracy": f"{ok}/{len(res)}",
               "confusion": confusion_matrix(Y, pred, labels=range(len(CLASSES))).tolist()},
              open(a.json, "w"), indent=2)
    print("Saved", a.json)