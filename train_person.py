"""Train ONE action (default pick_place) on PERSON-centred clips.

For every manifest row: detect + track people in the clip (YOLO + BoT-SORT), pick
the person working at that row's operator ROI, follow that person through the
clip (also when they step outside the ROI), cut 2-s windows around them and
learn pick_place vs everything else. Same train / val / test split as manifest.csv.

  YOLO_MODEL=/path/to/your_yolo.pt python train_person.py --out models/person_pick_place.joblib
  ... --preview preview_person     # also save what the model sees per clip
"""
import argparse
import hashlib
import os

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import person_lib as PL
from common import Encoder, check_manifest, load_manifest, load_operators

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--ops", default="operators.json")
ap.add_argument("--cls", default="pick_place", help="the one action to learn")
ap.add_argument("--out", required=True)
ap.add_argument("--C", type=float, default=0.1)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--preview", help="folder: save the person crops the model sees")
ap.add_argument("--operators", nargs="+", help="use only these operators' rows, e.g. OP1 OP2 OP3 OP4")
ap.add_argument("--drop", nargs="+", default=[], help="labels to leave out, e.g. background")
a = ap.parse_args()

OPS = load_operators(a.ops, enabled_only=False)
rows = load_manifest(a.manifest)
errors, warns = check_manifest(rows, OPS)
if errors:
    raise SystemExit("\n".join("ERROR: " + e for e in errors))
if a.operators:
    rows = [r for r in rows if r["operator"] in a.operators]
    print("operators:", ", ".join(a.operators), f"({len(rows)} manifest rows)")
if a.drop:
    rows = [r for r in rows if r["label"] not in a.drop]
    print("left out:", ", ".join(a.drop), f"({len(rows)} manifest rows remain)")
enc = Encoder()
print(f"class: {a.cls} | backbone: {enc.model_id} | detector: {PL.YOLO_MODEL} | tracker: {PL.TRACKER}")


def person_features(r):
    """Features of the person at r's operator ROI, cached."""
    roi = OPS[r["operator"]]
    key = hashlib.md5(f"{os.path.abspath(r['path'])}|{roi.tobytes().hex()}|{PL.EXPAND}|{enc.model_id}".encode()).hexdigest()[:12]
    cf = os.path.join("cache_person", f"{os.path.basename(r['path'])}__{r['operator']}__{key}.npz")
    if os.path.exists(cf):
        d = np.load(cf)
        return d["x"], int(d["tid"]), float(d["ov"])
    tracks = PL.track_video(r["path"])
    W, H = PL.frame_size(r["path"])
    tid, ov = PL.pick_track(tracks, roi, W, H)
    x, wins = np.zeros((0, 768), np.float32), []
    if tid is not None:
        wins = [w for _, _, w, _ in PL.tube_windows(r["path"], tracks, tids={tid})]
        if wins:
            x = np.concatenate([enc(wins[i:i + 8]) for i in range(0, len(wins), 8)])
    os.makedirs("cache_person", exist_ok=True)
    np.savez(cf, x=x, tid=-1 if tid is None else tid, ov=ov)
    if a.preview and wins:
        os.makedirs(a.preview, exist_ok=True)
        out = cv2.VideoWriter(os.path.join(a.preview, f"{r['operator']}_{os.path.splitext(os.path.basename(r['path']))[0]}.mp4"),
                              cv2.VideoWriter_fourcc(*"mp4v"), 8, (PL.SIZE, PL.SIZE))
        for w in wins:
            for fr in w:
                out.write(fr)
        out.release()
    return x, (-1 if tid is None else tid), ov


data = {"train": [], "val": [], "test": []}
skipped = []
for r in rows:
    x, tid, ov = person_features(r)
    if len(x) == 0:
        skipped.append((r, tid, ov))
        continue
    data[r["split"]].append((r, x))
print(f"\nclips used: " + ", ".join(f"{k}={len(v)}" for k, v in data.items()) + f" | skipped: {len(skipped)}")
for r, tid, ov in skipped:
    why = "no person at this ROI" if tid == -1 else "person seen too briefly"
    print(f"  skip {r['split']:5s} {r['operator']} {os.path.basename(r['path'])}: {why} (overlap {ov:.2f})")


def xy(items):
    X = np.concatenate([x for _, x in items])
    y = np.concatenate([np.full(len(x), int(r["label"] == a.cls)) for r, x in items])
    return X, y


Xtr, ytr = xy(data["train"])
print(f"train windows: {a.cls}={int(ytr.sum())}, other={int((1 - ytr).sum())}")
clf = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, class_weight="balanced", max_iter=5000)).fit(Xtr, ytr)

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
    print(f"  {'clip':42s} {'true':12s} {'mean_p':>7s} pred")
    for r, x in data[split]:
        mp = clf.predict_proba(x)[:, 1].mean()
        good = (mp >= a.thr) == (r["label"] == a.cls)
        ok += good
        print(f"  {r['operator'] + '/' + os.path.basename(r['path']):42s} {r['label'][:12]:12s} {mp:7.2f} "
              f"{'pick' if mp >= a.thr else '-':5s} {'✓' if good else '✗'}")
    print(f"  clips correct: {ok}/{len(data[split])}")

joblib.dump({"type": "person", "cls": a.cls, "clf": clf, "backbone": enc.model_id,
             "expand": PL.EXPAND, "thr": a.thr, "operators": a.operators}, a.out)
print(f"\nSaved {a.out}")