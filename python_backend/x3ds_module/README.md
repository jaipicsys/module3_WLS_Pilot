# x3ds_module — X3D-S action model for the WLS backend

A drop-in alternative to `videomae_service.py`. Same contract, same fusion rule,
same config switches. Either VideoMAE **or** X3D-S runs — never both.

Self-contained: nothing here imports the `Activity_Identification_x3ds` project.
The model weights live in `models/`.

---

## What is inside

| File | Purpose |
|---|---|
| `__init__.py` | `attach()` — same signature as `videomae_service.attach()` |
| `config.py` | reads `config.json` → `"x3ds"` block |
| `crop.py` | person-box crop, identical to how the model was trained |
| `encoder.py` | frozen X3D-S backbone + the `.joblib` classifier |
| `service.py` | background thread + the handle (`observe` / `fuse`) |
| `action_model.py` | the selector — **copy this to the backend root** |
| `models/X3D_S.pyth` | X3D-S backbone, Kinetics-400, frozen (29 MB) |
| `models/person_multi.joblib` | the trained classifier, 6 classes (146 KB) |

The model is two stages: frozen X3D-S turns a 13-frame clip into 2048 numbers,
then a LogisticRegression picks one of 6 classes
(`background, inspect_count, make_carton, pass_carton, pick_place, tape_carton`).
`p_active = 1 - P(background)`, exactly like VideoMAE's rule.

---

## How to merge — 3 steps, nothing else is edited

### 1. Move the selector to the backend root

    cd python_backend
    cp x3ds_module/action_model.py .

It must sit next to `logics.py`, because it imports `videomae_service`.

### 2. Change two lines in `logics.py`

```diff
-import videomae_service
+import action_model
```

```diff
-        self.vm = videomae_service.attach(
+        self.vm = action_model.attach(
             camera_id,
             always_active_ops=[oid for oid, o in self.ops.items() if o["logic_name"] == "always_active"],
             fps_source=lambda: (self.tracker.frame_idx, self.tracker.fps),
         )
```

That is the whole code change. `self.vm.observe(...)` and `self.vm.fuse(...)`
stay as they are — both models expose the same handle, and both write the same
`p["vm"]` / `p["vm_text"]` keys, so the drawing code needs nothing.

`videomae_service.py` is never edited.

### 3. Add two things to `config.json`

Add the selector at the top level (next to `"videomae"`):

```json
"action_model": "x3ds",
```

and the settings block:

```json
"x3ds": {
  "_note": "X3D-S action model. Alternative to videomae - only the one named by action_model runs. Use mode 'shadow' first (logs only), then 'fuse'.",
  "enabled": true,
  "mode": "shadow",
  "model": "x3ds_module/models/person_multi.joblib",
  "backbone_weights": "x3ds_module/models/X3D_S.pyth",
  "device": "auto",
  "idle_classes": ["background"],
  "active_threshold": 0.5,
  "expand": 1.5,
  "smooth": 0.6,
  "window_seconds": 2.6,
  "hop_seconds": 0.5,
  "max_age_seconds": 3.0,
  "time_source": "frames",
  "max_batch": 8,
  "always_active_uses_x3ds": true,
  "log_timeline": true
}
```

Leave the existing `"videomae"` block exactly as it is. It is simply not read
while `action_model` is `"x3ds"`.

---

## Switching between the two

| `"action_model"` | What runs |
|---|---|
| `"videomae"` | VideoMAE, as today (this is the default if the key is missing) |
| `"x3ds"` | X3D-S from this module |
| `"none"` | no action model; statuses come from your logic alone |

Only a restart is needed — no code change.

---

## Settings you should not change without retraining

`expand: 1.5`, `smooth: 0.6`, `window_seconds: 2.6`, and the 182x182 / 13-frame
geometry are **fixed by how `person_multi.joblib` was trained**
(`person_lib.py`: `EXPAND`, `SMOOTH`; `common.py`: `T`, `SIZE`, `WIN_SEC`).
Changing them silently degrades accuracy — the model only works on crops that
look like its training data.

Note `expand` is 1.5 here but 1.2 for VideoMAE. That is correct: the two models
were trained with different crops. Do not copy values between the blocks.

---

## Rollout

1. `"mode": "shadow"` first. The model runs and writes `logs/x3ds_timeline_*.csv`
   but changes no status. Compare its votes against ground truth.
2. Switch to `"mode": "fuse"` once you trust it.

In `fuse` mode the rule is the same as VideoMAE's: ACTIVE if your logic **or**
the model says active; for `always_active` operators (where the logic cannot see
idle) the model decides. AWAY is never touched.

If the model fails to load, or errors 3 times in a row, `attach()` returns None /
the service switches itself off and the app carries on with your logic alone.

---

## Cost

Measured on an RTX 3050 (ROI variant of the same backbone, 7 crops per decision):
~573 MB GPU memory, 39 % average GPU utilisation, ~1.2 CPU cores, 1.6 GB RAM,
faster than real time at 25 fps. Inference runs on its own thread, so the camera
loop is never blocked.

---

## Check it works before wiring it in

    cd python_backend
    python -c "
    import x3ds_module
    vm = x3ds_module.attach('cam1', config={'enabled': True, 'mode': 'shadow',
                                            'model': 'x3ds_module/models/person_multi.joblib',
                                            'backbone_weights': 'x3ds_module/models/X3D_S.pyth'})
    print('OK' if vm else 'FAILED')
    "

It should print the model description and `OK`.

## Requirements

`torch`, `numpy`, `opencv-python`, `scikit-learn`, `joblib`, `pytorchvideo`
(all already present in the venv used by this backend). `transformers` is **not**
needed — unlike the VideoMAE path, nothing is downloaded at runtime.
