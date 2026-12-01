"""Train ONE model that recognises ALL action classes (+ background), from a
manifest of video paths.

manifest.csv  (create with make_manifest.py, then edit in Excel/any editor):
  split,label,operator,path,notes
  train,pack_towels,OP4,data/train/pack_towels/1.mkv,
  train,background,OP4,data/train/background/op1_1.mkv,
  test,stack_towels,OP1,data_stack_towels/test/stack_towels/op1_9.mkv,
  #train,background,OP1,some/clip.mkv,excluded: starts with #

- label    = what the person IN THAT OPERATOR'S ROI is doing ("background" = none of the classes)
- operator = name from operators.json (its ROI is used to crop the clip)
- The same clip can appear for several operators, each with its own label.

  python train_multi.py --manifest manifest.csv --ops operators.json --out models/v2-multi.joblib
"""
import argparse
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (NEG, Encoder, cached_features, check_manifest, load_manifest,
                    load_operators, make_crop)

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--ops", default="operators.json")
ap.add_argument("--out", required=True, help="e.g. models/v2-multi.joblib")
ap.add_argument("--C", type=float, default=0.1)
ap.add_argument("--no-cv", action="store_true", help="skip leave-one-clip-out check")
a = ap.parse_args()

OPS = load_operators(a.ops, enabled_only=False)
rows = load_manifest(a.manifest)
errors, warns = check_manifest(rows, OPS)
for w in warns:
    print("WARNING:", w)
if errors:
    print("\n".join("ERROR: " + e for e in errors))
    raise SystemExit(f"Fix {len(errors)} problem(s) in {a.manifest} first.")

train = [r for r in rows if r["split"] == "train"]
labels = sorted({r["label"] for r in train} - {NEG})
CLASSES = [NEG] + labels
if not any(r["label"] == NEG for r in train):
    raise SystemExit("No 'background' rows in train.")
if not labels:
    raise SystemExit("No action classes in train.")

print("\nTraining clips per operator (rows) and label (columns):")
print(f"  {'operator':10s}" + "".join(f"{c:>15s}" for c in CLASSES))
for op in sorted({r["operator"] for r in train}):
    print(f"  {op:10s}" + "".join(
        f"{sum(1 for r in train if r['operator'] == op and r['label'] == c):15d}" for c in CLASSES))

enc = Encoder()
print("backbone:", enc.model_id)
X, y, groups = [], [], []
for r in train:
    roi = OPS[r["operator"]]
    tag = "mask_" + "_".join(map(str, roi.flatten()))
    _, x = cached_features(r["path"], enc, make_crop(roi, True), "cache", tag)
    if len(x) == 0:
        print(f"WARNING: no frames read from {r['path']}")
        continue
    X.append(x)
    y += [CLASSES.index(r["label"])] * len(x)
    groups += [f"{r['operator']}/{os.path.basename(r['path'])}"] * len(x)
X, y, groups = np.concatenate(X), np.array(y), np.array(groups)
print("\nwindows: " + ", ".join(f"{c}={int((y == k).sum())}" for k, c in enumerate(CLASSES)))


def new_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=a.C, class_weight="balanced", max_iter=5000))


def full_proba(clf, X):
    out = np.zeros((len(X), len(CLASSES)))
    out[:, clf.classes_] = clf.predict_proba(X)
    return out


if not a.no_cv:
    oof = np.zeros((len(y), len(CLASSES)))
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        oof[te] = full_proba(new_model().fit(X[tr], y[tr]), X[te])
    pred = oof.argmax(1)
    print("\nLeave-one-clip-out (window level):")
    print(classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES,
                                digits=3, zero_division=0))
    print("confusion (rows = true, cols = predicted):", CLASSES)
    print(confusion_matrix(y, pred, labels=range(len(CLASSES))))
    print("\nClips predicted wrong (by mean probability):")
    bad = 0
    for g in dict.fromkeys(groups):
        m = groups == g
        p = oof[m].mean(0)
        if p.argmax() != y[m][0]:
            bad += 1
            print(f"  {g:45s} true={CLASSES[y[m][0]]:14s} pred={CLASSES[p.argmax()]:14s} "
                  + " ".join(f"{c}={v:.2f}" for c, v in zip(CLASSES, p)))
    print("  none" if bad == 0 else f"  {bad} clip(s)")

clf = new_model().fit(X, y)

val = [r for r in rows if r["split"] == "val" and r["label"] in CLASSES]
if val:
    from common import video_features
    Yv, Pv, wrong = [], [], []
    for r in val:
        roi = OPS[r["operator"]]
        tag = "mask_" + "_".join(map(str, roi.flatten()))
        _, x = cached_features(r["path"], enc, make_crop(roi, True), "cache", tag)
        if len(x) == 0:
            continue
        p = full_proba(clf, x)
        Yv += [CLASSES.index(r["label"])] * len(p)
        Pv.append(p)
        if p.mean(0).argmax() != CLASSES.index(r["label"]):
            wrong.append((f"{r['operator']}/{os.path.basename(r['path'])}", r["label"],
                          CLASSES[p.mean(0).argmax()]))
    Yv, Pv = np.array(Yv), np.concatenate(Pv)
    print(f"\nVALIDATION ({len(val)} clips, window level):")
    print(classification_report(Yv, Pv.argmax(1), labels=range(len(CLASSES)), target_names=CLASSES,
                                digits=3, zero_division=0))
    print("confusion (rows = true, cols = predicted):", CLASSES)
    print(confusion_matrix(Yv, Pv.argmax(1), labels=range(len(CLASSES))))
    print(f"val clips wrong: {len(wrong)}/{len(val)}")
    for w in wrong:
        print(f"  {w[0]:40s} true={w[1]:14s} pred={w[2]}")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
joblib.dump({"type": "multi", "classes": CLASSES, "clf": clf, "mask": True, "backbone": enc.model_id,
             "manifest": os.path.abspath(a.manifest), "manifest_rows": rows,
             "ops": {k: v.tolist() for k, v in OPS.items()}}, a.out)
print(f"\nSaved {a.out}   classes: {CLASSES}")