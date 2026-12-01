"""Continuous-timeline metrics: run_all.py output vs hand-labelled ground truth.

ground_truth.csv (seconds in the long video). Label EVERY activity of each listed
operator inside --range; any time not covered counts as "none" (inactive/background):
  operator,action,start_s,end_s
  OP1,pick_place,61.0,63.5
  OP6,make_carton,12.0,36.0

  python eval_timeline.py --gt ground_truth.csv --range 0 300 \
      --timelines output/v4_kinetics_timeline.csv output/v4_ssv2_timeline.csv --json output/timeline_metrics.json

Reports per model and operator:
  frame accuracy                 share of 0.5-s windows with the right label
  segmental F1@10/25/50          action segments matched at IoU >= 0.10 / 0.25 / 0.50
  boundary MAE (s)               start/end error of matched segments (IoU >= 0.10)
  time distribution              minutes per activity: true vs predicted, error in min and in
                                 percentage points of the labelled time; active-time share
"""
import argparse
import csv
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True)
ap.add_argument("--range", nargs=2, type=float, required=True)
ap.add_argument("--timelines", nargs="+", required=True)
ap.add_argument("--json", help="also save all numbers here")
a = ap.parse_args()
T0, T1 = a.range
NONE = "none"

gt = {}
with open(a.gt, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        gt.setdefault(r["operator"].strip(), []).append(
            (r["action"].strip(), float(r["start_s"]), float(r["end_s"])))
OPS = sorted(gt)


def gt_label(op, t):
    for act, s, e in gt[op]:
        if s <= t <= e:
            return act
    return NONE


def segments(times, labels, hop):
    """Consecutive equal labels -> [(label, start, end)], 'none' dropped."""
    out, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        if labels[i] != NONE:
            out.append((labels[i], times[i] - hop / 2, times[j] + hop / 2))
        i = j + 1
    return out


def iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[1], b[1]))
    union = max(a[2], b[2]) - min(a[1], b[1])
    return inter / union if union > 0 else 0.0


def seg_f1(pred, true, k):
    used, tp = set(), 0
    for p in pred:
        best, bi = 0.0, None
        for i, g in enumerate(true):
            if g[0] == p[0] and i not in used:
                v = iou(p, g)
                if v > best:
                    best, bi = v, i
        if bi is not None and best >= k:
            tp += 1
            used.add(bi)
    fp, fn = len(pred) - tp, len(true) - tp
    return 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0


def boundary_mae(pred, true):
    errs = []
    for g in true:
        cands = [p for p in pred if p[0] == g[0] and iou(p, g) >= 0.10]
        if cands:
            p = max(cands, key=lambda p: iou(p, g))
            errs += [abs(p[1] - g[1]), abs(p[2] - g[2])]
    return (float(np.mean(errs)) if errs else None), len(errs) // 2


report = {}
for tl in a.timelines:
    name = os.path.splitext(os.path.basename(tl))[0].replace("_timeline", "")
    with open(tl, newline="") as f:
        rows = [r for r in csv.DictReader(f) if T0 <= float(r["time_s"]) <= T1]
    times = np.array([float(r["time_s"]) for r in rows])
    hop = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    print(f"\n=== {name}  ({len(rows)} windows of {hop:g} s in {T0:g}-{T1:g} s) ===")
    report[name] = {}
    for op in OPS:
        col = f"{op}_label"
        if not rows or col not in rows[0]:
            print(f"  {op}: not in this timeline")
            continue
        yt = [gt_label(op, t) for t in times]
        yp = [r[col] for r in rows]
        acc = float(np.mean([x == y for x, y in zip(yt, yp)]))
        st, sp = segments(times, yt, hop), segments(times, yp, hop)
        f1 = {k: seg_f1(sp, st, k / 100) for k in (10, 25, 50)}
        mae, nmatch = boundary_mae(sp, st)
        total_min = len(times) * hop / 60
        classes = sorted((set(yt) | set(yp)) - {NONE}) + [NONE]
        dist = {}
        for c in classes:
            tm = yt.count(c) * hop / 60
            pm = yp.count(c) * hop / 60
            dist[c] = {"true_min": round(tm, 2), "pred_min": round(pm, 2), "err_min": round(pm - tm, 2),
                       "err_pp": round(100 * (pm - tm) / total_min, 1)}
        act_t = 100 * (1 - yt.count(NONE) / len(yt))
        act_p = 100 * (1 - yp.count(NONE) / len(yp))
        report[name][op] = {"frame_acc": round(acc, 4), "segF1@10": round(f1[10], 3), "segF1@25": round(f1[25], 3),
                            "segF1@50": round(f1[50], 3), "boundary_mae_s": None if mae is None else round(mae, 2),
                            "matched_segments": nmatch, "true_segments": len(st), "pred_segments": len(sp),
                            "active_share_true_pct": round(act_t, 1), "active_share_pred_pct": round(act_p, 1),
                            "time_distribution": dist}
        print(f"  {op}: frame acc {acc:.1%} | segF1@10/25/50 {f1[10]:.2f}/{f1[25]:.2f}/{f1[50]:.2f} | "
              f"boundary MAE {'-' if mae is None else f'{mae:.2f} s'} ({nmatch}/{len(st)} true segments matched, "
              f"{len(sp)} predicted) | active share true {act_t:.0f}% vs pred {act_p:.0f}%")
        print(f"    {'activity':15s} {'true min':>9s} {'pred min':>9s} {'err min':>8s} {'err pp':>7s}")
        for c, d in dist.items():
            print(f"    {c:15s} {d['true_min']:9.2f} {d['pred_min']:9.2f} {d['err_min']:8.2f} {d['err_pp']:7.1f}")

if a.json:
    json.dump(report, open(a.json, "w"), indent=2)
    print("\nSaved", a.json)