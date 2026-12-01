"""Build the 5-class dataset (pick_place, make_carton, tape_carton, inspect_count,
pass_carton + background): remove duplicates, assign every clip to its operator
ROI, split train/val/test, and write manifest.csv + operators.json.

  python build_dataset.py                 # dry run: shows the plan, changes nothing
  python build_dataset.py --apply         # copy/move files, write manifest.csv + operators.json
  python build_dataset.py --apply --delete-old   # ...and then delete data/ and data_stack_towels/

Rules (from Yas):
  pick_place   : numbered clips (1, 2, 3, ...) -> OP3; op1_* -> OP1; op4_*/op4pack_* -> OP4
                 + old stack_towels clips (OP1) + OP4 stacking clips op1_4, op1_18
  pass_carton  : OP3          make_carton : OP6        tape_carton : OP7
  inspect_count: OP5
  background   : data/*/background -> OP4, data_stack_towels/*/background -> OP1,
                 make_carton/background -> OP6
Split per operator+class by clip number (later clips -> val/test). A file used by
several operators always gets ONE split, so test moments never appear in training.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--delete-old", action="store_true")
ap.add_argument("--val", type=float, default=0.15)
ap.add_argument("--test", type=float, default=0.20)
a = ap.parse_args()

EXT = (".mkv", ".mp4", ".avi", ".mov")
CLASS_DIRS = ["pick_place", "pass_carton", "make_carton", "tape_carton", "inspect_count"]
BG_DIR = "background"
OLD_DIRS = ["data", "data_stack_towels"]
OPERATORS = {
    "OP1": {"enabled": True, "logic": "wrist_on_towel", "roi": [[444, 484], [470, 746], [664, 682], [586, 453]]},
    "OP2": {"enabled": True, "logic": "wrist_on_towel", "roi": [[476, 716], [540, 1059], [775, 1004], [661, 623]]},
    "OP3": {"enabled": True, "logic": "wrist_on_towel_or_box", "roi": [[745, 645], [819, 979], [1168, 885], [1041, 557]]},
    "OP4": {"enabled": True, "logic": "wrist_on_towel_or_box", "roi": [[608, 429], [687, 664], [917, 576], [753, 354]]},
    "OP5": {"enabled": True, "logic": "box_with_towel_overlap", "roi": [[861, 428], [1167, 354], [1166, 562], [904, 620]]},
    "OP6": {"enabled": True, "logic": "always_active", "roi": [[1504, 623], [1576, 896], [1860, 800], [1705, 535]]},
    "OP7": {"enabled": True, "logic": "always_active", "roi": [[1033, 379], [1297, 306], [1493, 656], [1134, 779]]},
}
OP1_STACK_NAMES = {"op1_10", "op1_11", "op1_13", "op1_6", "op1_3"}   # OP1 stacking clips kept in data/ after dedupe
OP4_STACK_NAMES = {"op1_4", "op1_18"}                                 # OP4 stacking (removed from OP4 background earlier)


def files(d):
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d)
                  if f.lower().endswith(EXT) and os.path.isfile(os.path.join(d, f)))


def walk(d):
    out = []
    for root, _, fs in os.walk(d):
        out += [os.path.join(root, f) for f in fs if f.lower().endswith(EXT)]
    return sorted(out)


def md5(p, cache={}):
    if p not in cache:
        h = hashlib.md5()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        cache[p] = h.hexdigest()
    return cache[p]


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def num(p):
    n = re.findall(r"\d+", stem(p))
    return int(n[-1]) if n else 0


# ---- 1. canonical location of every unique file -----------------------------
canon, actions = {}, []          # md5 -> path ; (kind, src, dst)
for d in CLASS_DIRS:
    for p in files(d):
        canon.setdefault(md5(p), p)
# old action clips (stack/pack + stacking moments kept in data/*/background) -> pick_place/
old_actions = [p for d in OLD_DIRS for p in walk(d)
               if "/stack_towels/" in p or "/pack_towels/" in p
               or (p.startswith("data/") and "/background/" in p and stem(p) in OP1_STACK_NAMES | OP4_STACK_NAMES)]
for p in old_actions:
    h = md5(p)
    if h not in canon:
        dst = os.path.join("pick_place", os.path.basename(p))
        actions.append(("copy", p, dst))
        canon[h] = dst
bg_sources = files("make_carton/background") + [p for d in OLD_DIRS for p in walk(d) if "/background/" in p]
for p in bg_sources:
    h = md5(p)
    if h in canon:
        continue
    dst = os.path.join(BG_DIR, os.path.basename(p))
    while dst in canon.values() or (os.path.exists(dst) and md5(dst) != h):
        dst = os.path.join(BG_DIR, stem(dst) + "_b" + os.path.splitext(dst)[1])
    kind = "move" if p.startswith("make_carton/") else "copy"
    actions.append((kind, p, dst))
    canon[h] = dst

# ---- 2. rows: (md5, operator, label, note) -----------------------------------
rows = {}


def add(p, op, label, note=""):
    h = md5(p)
    key = (h, op)
    if key in rows and rows[key][1] != label:
        old = rows[key]
        # an action label wins over background for the same clip+operator
        if old[1] == "background":
            print(f"  relabel {canon[h]} for {op}: background -> {label}")
        elif label == "background":
            return
        else:
            print(f"  CONFLICT {canon[h]} for {op}: {old[1]} vs {label} (keeping {old[1]})")
            return
    rows[key] = (op, label, note)


for p in files("pick_place"):
    s = stem(p)
    if re.fullmatch(r"\d+", s):
        add(p, "OP3", "pick_place", "numbered clip -> OP3")
    elif s.startswith("op1_"):
        add(p, "OP1", "pick_place", "op1_* -> OP1")
    elif s.startswith("op4"):
        add(p, "OP4", "pick_place", "op4* -> OP4")
    else:
        print(f"  ?? no operator rule for {p} (skipped)")
for p in [p for d in OLD_DIRS for p in walk(d)]:
    s = stem(p)
    if "/stack_towels/" in p or ("/background/" in p and p.startswith("data/") and s in OP1_STACK_NAMES):
        add(p, "OP1", "pick_place", "old stack_towels (OP1)")
    if p.startswith("data/") and "/background/" in p and s in OP4_STACK_NAMES:
        add(p, "OP4", "pick_place", "OP4 stacking (earlier review)")
for p in files("pass_carton"):
    add(p, "OP3", "pass_carton")
for p in files("make_carton"):
    add(p, "OP6", "make_carton")
for p in files("tape_carton"):
    add(p, "OP7", "tape_carton")
for p in files("inspect_count"):
    add(p, "OP5", "inspect_count")
for p in bg_sources:
    s = stem(p)
    if p.startswith("data/") and s not in OP4_STACK_NAMES:
        add(p, "OP4", "background", "from data/*/background")
    elif p.startswith("data_stack_towels/"):
        add(p, "OP1", "background", "from data_stack_towels/*/background")
    elif p.startswith("make_carton/"):
        add(p, "OP6", "background", "from make_carton/background")

# ---- 3. split: one split per FILE, quotas per operator+class -----------------
groups = {}
for (h, op), (_, label, _) in rows.items():
    groups.setdefault((op, label), []).append(h)
split_of = {}
for (op, label), hs in sorted(groups.items(), key=lambda kv: len(kv[1])):
    hs = sorted(set(hs), key=lambda h: num(canon[h]))
    n = len(hs)
    q = {"test": max(1, round(n * a.test)) if n >= 3 else 0,
         "val": max(1, round(n * a.val)) if n >= 5 else 0}
    for h in reversed(hs):                       # latest clips first
        if h in split_of:
            s = split_of[h]
            if s in q and q[s] > 0:
                q[s] -= 1
            continue
        if q["test"] > 0:
            split_of[h], q["test"] = "test", q["test"] - 1
        elif q["val"] > 0:
            split_of[h], q["val"] = "val", q["val"] - 1
        else:
            split_of[h] = "train"

# ---- 4. report ----------------------------------------------------------------
print(f"\nFile actions ({len(actions)}):")
for k, s, d in actions:
    print(f"  {k:4s} {s}  ->  {d}")
labels = ["pick_place", "pass_carton", "make_carton", "tape_carton", "inspect_count", "background"]
print("\nClips per operator / class  (train/val/test):")
print(f"  {'':5s}" + "".join(f"{l:>16s}" for l in labels))
for op in OPERATORS:
    cells = []
    for l in labels:
        c = {"train": 0, "val": 0, "test": 0}
        for (h, o), (_, lab, _) in rows.items():
            if o == op and lab == l:
                c[split_of[h]] += 1
        cells.append(f"{c['train']}/{c['val']}/{c['test']}" if sum(c.values()) else "-")
    print(f"  {op:5s}" + "".join(f"{x:>16s}" for x in cells))

short = []
for h in {h for h, _ in rows}:
    p = next((s for k, s, d in actions if d == canon[h]), canon[h])
    cap = cv2.VideoCapture(p)
    d = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25)
    if d < 2.0:
        short.append((canon[h], d))
if short:
    print("\nClips shorter than 2 s (stretched to one window; consider re-cutting):")
    for p, d in sorted(short):
        print(f"  {p}  {d:.1f}s")

if not a.apply:
    raise SystemExit("\nDry run. Re-run with --apply to copy/move files and write manifest.csv + operators.json.")

# ---- 5. apply -------------------------------------------------------------------
for k, s, d in actions:
    os.makedirs(os.path.dirname(d), exist_ok=True)
    (shutil.move if k == "move" else shutil.copy2)(s, d)
for f in ("manifest.csv", "operators.json"):
    if os.path.exists(f):
        shutil.copy2(f, f + ".before_rebuild")
with open("manifest.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["split", "label", "operator", "path", "notes"])
    for (h, op), (_, label, note) in sorted(rows.items(), key=lambda kv: (kv[1][0], kv[1][1], num(canon[kv[0][0]]))):
        w.writerow([split_of[h], label, op, canon[h], note])
json.dump({"operators": OPERATORS}, open("operators.json", "w"), indent=2)
print(f"\nWrote manifest.csv ({len(rows)} rows) and operators.json (backups: *.before_rebuild)")

missing = [canon[h] for h, _ in rows if not os.path.isfile(canon[h])]
if missing:
    raise SystemExit(f"ERROR: {len(missing)} manifest paths missing, nothing deleted: {missing[:5]}")
if os.path.isdir("make_carton/background"):
    for p in files("make_carton/background"):          # leftovers are duplicates of clips kept elsewhere
        if canon.get(md5(p)) != p and os.path.isfile(canon.get(md5(p), "")):
            os.remove(p)
    if not os.listdir("make_carton/background"):
        os.rmdir("make_carton/background")
if a.delete_old:
    used_old = [canon[h] for h, _ in rows if canon[h].split(os.sep)[0] in OLD_DIRS]
    if used_old:
        raise SystemExit(f"Not deleting: manifest still uses old folders: {used_old[:5]}")
    for d in OLD_DIRS:
        if os.path.isdir(d):
            shutil.rmtree(d)
            print("deleted", d + "/")