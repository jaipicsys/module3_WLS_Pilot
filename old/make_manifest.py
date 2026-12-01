"""Create manifest.csv from your existing folders (you can edit it afterwards in
Excel or any text editor; keep it saved as CSV).

Each folder is mapped to the operator whose ROI applies to its clips:
  python make_manifest.py --map data=OP4 data_stack_towels=OP1 --out manifest.csv

Reads <folder>/<train|test>/<label>/*.mkv|mp4|avi|mov and writes one row per clip:
  split,label,operator,path,notes
Paths are written relative to the manifest's folder.
"""
import argparse
import csv
import os

from common import list_videos

ap = argparse.ArgumentParser()
ap.add_argument("--map", nargs="+", required=True, help="folder=OPERATOR pairs")
ap.add_argument("--out", default="manifest.csv")
a = ap.parse_args()

base = os.path.dirname(os.path.abspath(a.out))
rows = []
for m in a.map:
    folder, op = m.split("=")
    for split in ("train", "test"):
        d = os.path.join(folder, split)
        if not os.path.isdir(d):
            continue
        for label in sorted(os.listdir(d)):
            for p in list_videos(os.path.join(d, label)):
                rows.append([split, label, op, os.path.relpath(os.path.abspath(p), base), ""])

if os.path.exists(a.out):
    os.replace(a.out, a.out + ".bak")
    print(f"Existing {a.out} kept as {a.out}.bak")
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["split", "label", "operator", "path", "notes"])
    w.writerows(rows)

print(f"Wrote {len(rows)} rows to {a.out}")
counts = {}
for s, l, o, _, _ in rows:
    counts[(o, s, l)] = counts.get((o, s, l), 0) + 1
for (o, s, l), n in sorted(counts.items()):
    print(f"  {o:6s} {s:5s} {l:15s} {n:3d}")