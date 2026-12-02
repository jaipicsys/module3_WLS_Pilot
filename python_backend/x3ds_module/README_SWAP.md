# Action-model swap: VideoMAE -> X3D-S

This backend's "is the operator working?" decision is helped by a second-opinion
action model on top of the hand-written logic in `logics.py`. There used to be
only one choice (VideoMAE). There are now two, and a selector that runs **exactly
one of them at a time**:

- `videomae_service.py` — TorchScript VideoMAE (the original model)
- `x3ds_module/` — frozen X3D-S backbone + LogisticRegression classifier (new)

Nothing else changed: tracking, Re-ID, box/unit counting, overview/operator
services, DB writes, video recording — all untouched.

## What changed

| File | Change |
|---|---|
| `action_model.py` (new, copied from `x3ds_module/action_model.py`) | Reads `config.json -> "action_model"` and returns the handle of whichever model is selected (`videomae_service.attach(...)` or `x3ds_module.attach(...)`), or `None` for `"none"`. |
| `logics.py` | 2 lines: `import videomae_service` -> `import action_model`, and `self.vm = videomae_service.attach(...)` -> `self.vm = action_model.attach(...)`. Everything that uses `self.vm` (`observe`, `fuse`, `combine`, `decides`) is unchanged — both models expose the same handle shape. |
| `config.json` | Added top-level `"action_model": "x3ds"` and a new `"x3ds"` block. The existing `"videomae"` block is untouched and simply not read while `action_model` is `"x3ds"`. |
| `x3ds_module/service.py` | Added `combine()` and `decides()` to `X3DSHandle`, mirroring `videomae_service.VMHandle`. The module as originally dropped in only had `observe()`/`fuse()`, which would have crashed (`AttributeError`) the moment `logics.py` called `self.vm.combine(...)` — see "Why service.py needed a fix" below. |
| `videomae_service.py` | Not touched at all. |

Backups of every file that existed before this change (pre-edit) are in
[`backup_pre_x3ds/`](backup_pre_x3ds/):
- `logics.py.orig`
- `config.json.orig`
- `x3ds_module_service.py.orig` (the version with only `observe()`/`fuse()`)

## Why `service.py` needed a fix

`logics.py`'s `_update_operators()` expects the action-model handle to provide
four things:

- `observe(frame, persons, now)` — feed clean crops in, before drawing
- `fuse(persons, now)` — record each person's latest vote into `p["vm"]`
  (just the vote — must not touch status)
- `combine(p, logic_active, now)` — called **after** the logic's own hold-time
  smoothing; returns the final ACTIVE/IDLE decision (OR-fusion with the logic,
  always-active operators follow the model)
- `decides(p)` — tells the caller whether a fresh vote should skip the
  "just appeared, wait for hold time" grace period

`videomae_service.VMHandle` implements all four. The `x3ds_module` as supplied
only implemented `observe()`/`fuse()`, and `fuse()` tried to apply the fusion
rule itself by writing straight into `p["working"]` — a different, incompatible
shape. `combine()`/`decides()` were added to `X3DSHandle` to match
`VMHandle` exactly, so the two are truly interchangeable from `logics.py`'s
point of view.

## How to switch

Only `config.json -> "action_model"` and a restart — no code change:

| `"action_model"` | What runs |
|---|---|
| `"videomae"` | VideoMAE (original) |
| `"x3ds"` | X3D-S (current setting) |
| `"none"` | neither — statuses come from your logic alone |

Only one model runs at a time; the other's config block is kept but ignored.

## Current state

`"x3ds"` block is `"mode": "shadow"` — it runs and logs to
`logs/x3ds_timeline_*.csv`, but does **not** change any operator status yet.
Switch to `"mode": "fuse"` once its votes look right against ground truth.

## Rolling back to VideoMAE

Set `"action_model": "videomae"` in `config.json` and restart. Nothing else
needs to change — `videomae_service.py` was never touched.
