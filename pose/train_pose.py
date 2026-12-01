"""Train pick_place from body/hand MOVEMENT (YOLO11-pose keypoints), not pixels.

For every manifest row (no background rows by default): pose-track the clip,
pick the person at that row's operator ROI, cut 2-s windows of their keypoints,
compute movement/posture features (wrist speed, arm extension, elbow angles,
torso bend, ...) and train pick_place vs the other activities.
Reports validation + test (same splits as manifest.csv) and the most useful features.

  POSE_MODEL=/path/yolo11m-pose.pt python pose/train_pose.py --out models/pose_pick_place.joblib
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # project folder: common.py
import argparse
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

import pose_lib as P
from common import check_manifest, load_manifest, load_operators

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--ops", default="operators.json")
ap.add_argument("--cls", default="pick_place")
ap.add_argument("--out", required=True)
ap.add_argument("--operators", nargs="+", help="use only these operators' rows")
ap.add_argument("--keep-background", action="store_true", help="also use background rows as negatives")
ap.add_argument("--thr", type=float, default=0.5)
a = ap.parse_args()

OPS = load_operators(a.ops, enabled_only=False)
rows = load_manifest(a.manifest)
errors, _ = check_manifest(rows, OPS)
if errors:
    raise SystemExit("\n".join("ERROR: " + e for e in errors))
if a.operators:
    rows = [r for r in rows if r["operator"] in a.operators]
if not a.keep_background:
    rows = [r for r in rows if r["label"] != "background"]
pos = sum(r["label"] == a.cls for r in rows)
print(f"pose model: {P.POSE_MODEL} | class: {a.cls} | rows: {len(rows)} ({pos} {a.cls}, {len(rows) - pos} other activities)")
if pos == 0 or pos == len(rows):
    raise SystemExit("Need both pick_place rows and other-activity rows.")

data, skipped = {"train": [], "val": [], "test": []}, []
for k, r in enumerate(rows):
    tracks = P.pose_track(r["path"])
    fps, W, H = P.video_info(r["path"])
    tid, ov = P.pick_track(tracks, OPS[r["operator"]], W, H)
    X = []
    if tid is not None:
        X = [P.features(tracks[tid], sl, fps) for _, sl in P.windows(tracks[tid], fps, hop_sec=0.5)]
    if not X:
        skipped.append((r, ov))
        continue
    data[r["split"]].append((r, np.stack(X)))
    print(f"\r  clips processed: {k + 1}/{len(rows)}", end="", flush=True)
print(f"\nclips used: " + ", ".join(f"{s}={len(v)}" for s, v in data.items()) + f" | skipped: {len(skipped)}")
for r, ov in skipped:
    print(f"  skip {r['split']:5s} {r['operator']} {os.path.basename(r['path'])} (ROI overlap {ov:.2f})")


def xy(items):
    X = np.concatenate([x for _, x in items])
    y = np.concatenate([np.full(len(x), int(r["label"] == a.cls)) for r, x in items])
    return X, y


Xtr, ytr = xy(data["train"])
print(f"train windows: {a.cls}={int(ytr.sum())}, other={int((1 - ytr).sum())}, features={Xtr.shape[1]}")
clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                             random_state=0, n_jobs=-1).fit(Xtr, ytr)

names = ["other", a.cls]
for split in ("val", "test"):
    if not data[split]:
        continue
    X, y = xy(data[split])
    p = clf.predict_proba(X)[:, 1]
    print(f"\n{split.upper()} (window level, thr {a.thr}):")
    print(classification_report(y, (p >= a.thr).astype(int), labels=[0, 1], target_names=names, digits=3, zero_division=0))
    print("confusion [rows=true other,pick | cols=pred other,pick]:\n", confusion_matrix(y, (p >= a.thr).astype(int), labels=[0, 1]))
    ok = 0
    for r, x in data[split]:
        mp = clf.predict_proba(x)[:, 1].mean()
        good = (mp >= a.thr) == (r["label"] == a.cls)
        ok += good
        print(f"  {r['operator'] + '/' + os.path.basename(r['path']):40s} {r['label'][:13]:13s} {mp:5.2f} {'✓' if good else '✗'}")
    print(f"  clips correct: {ok}/{len(data[split])}")

imp = sorted(zip(P.FEATURE_NAMES, clf.feature_importances_), key=lambda x: -x[1])[:12]
print("\nMost useful movement features:")
for n, v in imp:
    print(f"  {n:24s} {v:.3f}")

joblib.dump({"type": "pose", "cls": a.cls, "clf": clf, "features": list(P.FEATURE_NAMES), "thr": a.thr,
             "pose_model": os.path.basename(P.POSE_MODEL), "win_sec": P.WIN_SEC}, a.out)
print(f"\nSaved {a.out}")
