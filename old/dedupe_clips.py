"""Remove duplicate videos safely.

Finds files in --dup-dir that are byte-identical to a file in --keep-dir,
points the manifest rows at the kept copy, then deletes the duplicates.

  python dedupe_clips.py --dup-dir data_stack_towels --keep-dir data              # dry run: only lists
  python dedupe_clips.py --dup-dir data_stack_towels --keep-dir data --apply      # do it

manifest.csv is backed up to manifest.csv.bak before it is changed.
"""
import argparse
import csv
import hashlib
import os
import shutil

from common import VIDEO_EXT

ap = argparse.ArgumentParser()
ap.add_argument("--dup-dir", required=True, help="folder to remove duplicates from")
ap.add_argument("--keep-dir", required=True, help="folder whose copies are kept")
ap.add_argument("--manifest", default="manifest.csv")
ap.add_argument("--apply", action="store_true")
a = ap.parse_args()


def videos(root):
    for d, _, files in os.walk(root):
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXT):
                yield os.path.abspath(os.path.join(d, f))


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


keep = {}
for p in videos(a.keep_dir):
    keep.setdefault(md5(p), p)
pairs = {}
for p in videos(a.dup_dir):
    h = md5(p)
    if h in keep:
        pairs[p] = keep[h]

base = os.path.dirname(os.path.abspath(a.manifest))
print(f"{len(pairs)} duplicate(s) found in {a.dup_dir}:")
for d, k in pairs.items():
    print(f"  {os.path.relpath(d, base)}  ==  {os.path.relpath(k, base)}")
if not pairs:
    raise SystemExit
if not a.apply:
    raise SystemExit("\nDry run. Re-run with --apply to update the manifest and delete these files.")

# 1) re-point manifest rows
with open(a.manifest, newline="", encoding="utf-8-sig") as f:
    rows = list(csv.reader(f))
head = [h.strip().lower() for h in rows[0]]
pi = head.index("path")
changed = 0
for r in rows[1:]:
    if len(r) <= pi or not r[pi].strip():
        continue
    p = r[pi].strip()
    ap_ = os.path.normpath(p if os.path.isabs(p) else os.path.join(base, p))
    if ap_ in pairs:
        r[pi] = os.path.relpath(pairs[ap_], base)
        changed += 1
shutil.copy2(a.manifest, a.manifest + ".bak")
with open(a.manifest, "w", newline="") as f:
    csv.writer(f).writerows(rows)
print(f"\nmanifest: {changed} row(s) now point to the kept copy (backup: {a.manifest}.bak)")

# 2) delete duplicates
for d in pairs:
    os.remove(d)
print(f"deleted {len(pairs)} duplicate file(s)")

# 3) sanity check
missing = []
for r in rows[1:]:
    if len(r) > pi and r[pi].strip() and not r[0].strip().startswith("#"):
        p = r[pi].strip()
        if not os.path.isfile(p if os.path.isabs(p) else os.path.join(base, p)):
            missing.append(p)
print("all manifest paths exist ✓" if not missing else f"WARNING missing: {missing}")