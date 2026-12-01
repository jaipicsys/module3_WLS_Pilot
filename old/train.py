"""Train ONE action class vs background for ONE operator (ROI), using frozen
VideoMAE features + logistic regression (right for a handful of clips:
full fine-tuning would just memorise them).

Folder layout per class (full-frame clips; the ROI crop is done here):
  pack_towels (original):          other classes, e.g. stack_towels:
  data/train/pack_towels/          data_stack_towels/train/stack_towels/
  data/train/background/           data_stack_towels/train/background/
  data/test/pack_towels/           data_stack_towels/test/stack_towels/
  data/test/background/            data_stack_towels/test/background/

Run:
  python train.py                                  # pack_towels -> pack_model.joblib
  python train.py --cls stack_towels --roi '[[..]]'  # -> stack_towels_model.joblib
"""
import argparse
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (NEG, ROI, Encoder, cached_features, data_dir_for, list_videos,
                    make_crop, model_path_for, parse_roi)

ap = argparse.ArgumentParser()
ap.add_argument("--cls", default="pack_towels", help="action class name (= folder name)")
ap.add_argument("--data", help="data folder (default: data for pack_towels, data_<cls> otherwise)")
ap.add_argument("--out", help="model file (default: pack_model.joblib / <cls>_model.joblib)")
ap.add_argument("--no-mask", action="store_true")
ap.add_argument("--C", type=float, default=0.1, help="smaller = stronger regularisation")
ap.add_argument("--roi", help="ROI as JSON (default: ROI in common.py)")
a = ap.parse_args()
if a.roi:
    ROI = parse_roi(a.roi)
POS = a.cls
a.data = a.data or data_dir_for(POS)
a.out = a.out or model_path_for(POS)
print(f"class: {POS}   data: {a.data}   ROI: {ROI.tolist()}")
from common import MODEL_ID
print(f"backbone: {MODEL_ID}")

pos, neg = list_videos(f"{a.data}/train/{POS}"), list_videos(f"{a.data}/train/{NEG}")
print(f"train clips: {len(pos)} {POS}, {len(neg)} {NEG}")
if not pos or not neg:
    raise SystemExit(f"Need clips in BOTH {a.data}/train/{POS} and {a.data}/train/{NEG}. "
                     "With only positives the model has nothing to compare against.")

mask = not a.no_mask
tag = ("mask" if mask else "nomask") + "_" + "_".join(map(str, ROI.flatten()))
crop, enc = make_crop(ROI, mask), Encoder()

X, y, groups = [], [], []
for label, files in ((1, pos), (0, neg)):
    for p in files:
        _, x = cached_features(p, enc, crop, "cache", tag)
        X.append(x)
        y += [label] * len(x)
        groups += [os.path.basename(p)] * len(x)
        print(f"  {os.path.basename(p):40s} {len(x):4d} windows  ({'pos' if label else 'neg'})")
X, y, groups = np.concatenate(X), np.array(y), np.array(groups)
print(f"windows: {y.sum()} pos / {(1 - y).sum()} neg")


def new_model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=a.C, class_weight="balanced", max_iter=5000))


# Leave-one-clip-out check: each clip is predicted by a model that never saw it.
oof = np.zeros(len(y))
for tr, te in LeaveOneGroupOut().split(X, y, groups):
    if len(set(y[tr])) < 2:
        continue
    oof[te] = new_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
print("\nLeave-one-clip-out (window level, thr 0.5):")
print(classification_report(y, (oof >= 0.5).astype(int), target_names=[NEG, POS], digits=3))
print(f"Per clip (mean probability of {POS}):")
for g in dict.fromkeys(groups):
    m = groups == g
    print(f"  {g:40s} true={'pos' if y[m][0] else 'neg'}  mean_p={oof[m].mean():.2f}")

clf = new_model().fit(X, y)
joblib.dump({"clf": clf, "mask": mask, "roi": ROI.tolist(), "cls": POS,
             "backbone": enc.model_id}, a.out)
print(f"\nSaved {a.out}")