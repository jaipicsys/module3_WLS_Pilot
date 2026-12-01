"""Train ALL actions at once on PERSON-centred clips (VideoMAE features + one classifier).

Same as train_person.py (YOLO + BoT-SORT, crop follows the person, 2-s windows,
same train/val/test split from manifest.csv), but the model learns every label in
the manifest, e.g. pick_place, pass_carton, make_carton, tape_carton, inspect_count
and background (= idle). Uses the same feature cache (cache_person/) as train_person.py,
so clips already seen are not re-encoded.

  export YOLO_MODEL=$PWD/models/welspun_v1.pt YOLO_PERSON_CLASS=0 HF_HUB_OFFLINE=1
  python train_person_multi.py --out models/person_multi.joblib
"""
import argparse
import hashlib
import os
from collections import Counter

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
ap.add_argument("--out", required=True)
ap.add_argument("--C", type=float, default=0.1)
ap.add_argument("--operators", nargs="+", help="use only these operators' rows (default: all)")
ap.add_argument("--drop", nargs="+", default=[], help="labels to leave out, e.g. pass_carton")
a = ap.parse_args()

OPS = load_operators(a.ops, enabled_only=False)
rows = load_manifest(a.manifest)
errors, warns = check_manifest(rows, OPS)
if errors:
    raise SystemExit("\n".join("ERROR: " + e for e in errors))
if a.operators:
    rows = [r for r in rows if r["operator"] in a.operators]
rows = [r for r in rows if r["label"] not in a.drop]
enc = Encoder()
print(f"backbone: {enc.model_id} | detector: {PL.YOLO_MODEL} | rows: {len(rows)}")
print("  " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(r["label"] for r in rows).items())))


def person_features(r):
    """Same cache key as train_person.py -> reuses its cache_person/ files."""
    roi = OPS[r["operator"]]
    key = hashlib.md5(f"{os.path.abspath(r['path'])}|{roi.tobytes().hex()}|{PL.EXPAND}|{enc.model_id}".encode()).hexdigest()[:12]
    cf = os.path.join("cache_person", f"{os.path.basename(r['path'])}__{r['operator']}__{key}.npz")
    if os.path.exists(cf):
        d = np.load(cf)
        return d["x"], int(d["tid"]), float(d["ov"])
    tracks = PL.track_video(r["path"])
    W, H = PL.frame_size(r["path"])
    tid, ov = PL.pick_track(tracks, roi, W, H)
    x = np.zeros((0, 768), np.float32)
    if tid is not None:
        wins = [w for _, _, w, _ in PL.tube_windows(r["path"], tracks, tids={tid})]
        if wins:
            x = np.concatenate([enc(wins[i:i + 8]) for i in range(0, len(wins), 8)])
    os.makedirs("cache_person", exist_ok=True)
    np.savez(cf, x=x, tid=-1 if tid is None else tid, ov=ov)
    return x, (-1 if tid is None else tid), ov


data = {"train": [], "val": [], "test": []}
skipped = []
for i, r in enumerate(rows, 1):
    print(f"\r  clips: {i}/{len(rows)}", end="", flush=True)
    x, tid, ov = person_features(r)
    if len(x) == 0:
        skipped.append((r, tid, ov))
        continue
    data[r["split"]].append((r, x))
print(f"\nclips used: " + ", ".join(f"{k}={len(v)}" for k, v in data.items()) + f" | skipped: {len(skipped)}")
for r, tid, ov in skipped:
    why = "no person at this ROI" if tid == -1 else "person seen too briefly"
    print(f"  skip {r['split']:5s} {r['operator']} {os.path.basename(r['path'])}: {why} (overlap {ov:.2f})")

CLASSES = sorted({r["label"] for r, _ in data["train"]})


def xy(items):
    items = [(r, x) for r, x in items if r["label"] in CLASSES]
    X = np.concatenate([x for _, x in items])
    y = np.concatenate([np.full(len(x), CLASSES.index(r["label"])) for r, x in items])
    return X, y, items


Xtr, ytr, _ = xy(data["train"])
print("train windows: " + ", ".join(f"{c}={int((ytr == i).sum())}" for i, c in enumerate(CLASSES)))
clf = make_pipeline(StandardScaler(), LogisticRegression(C=a.C, class_weight="balanced", max_iter=5000)).fit(Xtr, ytr)

for split in ("val", "test"):
    if not data[split]:
        continue
    X, y, items = xy(data[split])
    pred = clf.predict(X)
    print(f"\n{split.upper()} (window level):")
    print(classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0))
    print("confusion (rows = true, cols = predicted):  " + " | ".join(c[:8] for c in CLASSES))
    for c, row in zip(CLASSES, confusion_matrix(y, pred, labels=range(len(CLASSES)))):
        print(f"  {c[:14]:14s} " + " ".join(f"{v:5d}" for v in row))
    ok = 0
    print(f"\n  {'clip':42s} {'true':14s} {'predicted':14s} p")
    for r, x in items:
        mp = clf.predict_proba(x).mean(0)
        k = int(mp.argmax())
        good = CLASSES[k] == r["label"]
        ok += good
        print(f"  {r['operator'] + '/' + os.path.basename(r['path']):42s} {r['label'][:14]:14s} "
              f"{CLASSES[k][:14]:14s} {mp[k]:.2f} {'✓' if good else '✗'}")
    print(f"  clips correct: {ok}/{len(items)}")

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
joblib.dump({"type": "person_multi", "classes": CLASSES, "clf": clf, "backbone": enc.model_id,
             "expand": PL.EXPAND, "operators": a.operators}, a.out)
print(f"\nSaved {a.out}  (classes: {', '.join(CLASSES)})")