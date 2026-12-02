"""Picks ONE action model: VideoMAE or X3D-S. Never both.

>>> COPY THIS FILE TO THE BACKEND ROOT (next to logics.py) WHEN YOU MERGE. <<<
It does not work from inside x3ds_module/ because it imports videomae_service,
which lives in the backend root.

config.json:
    "action_model": "x3ds"        # "videomae" | "x3ds" | "none"

Whichever is chosen must also have "enabled": true in its own block. The other
block is never read, so the two can keep their own settings side by side.

logics.py then changes by two lines:
    import action_model                                   # was: import videomae_service
    self.vm = action_model.attach(...)                    # was: videomae_service.attach(...)
observe() and fuse() stay exactly as they are: both models expose the same handle.
"""
try:
    from config_utils import CONFIG
except Exception:  # noqa: BLE001
    CONFIG = {}

TAG = "[ACTION-MODEL]"
VALID = ("videomae", "x3ds", "none")


def which():
    """Name of the selected model, validated."""
    name = str(CONFIG.get("action_model", "videomae")).strip().lower()
    if name not in VALID:
        print(f"{TAG} WARNING: action_model '{name}' is not one of {VALID}; using 'none'")
        return "none"
    return name


def attach(camera_id, always_active_ops=(), fps_source=None, config=None, backend=None):
    """Return the handle of the selected model, or None when it is off or failed.

    The returned object is either a videomae_service.VMHandle or an
    x3ds_module.X3DSHandle. Both have observe(frame, persons, now) and
    fuse(persons, now), so the caller does not care which.
    """
    name = which()
    if name == "none":
        print(f"{TAG} no action model (action_model = 'none')")
        return None
    if name == "videomae":
        import videomae_service
        handle = videomae_service.attach(camera_id, always_active_ops, fps_source, config, backend)
    else:
        import x3ds_module
        handle = x3ds_module.attach(camera_id, always_active_ops, fps_source, config, backend)
    print(f"{TAG} cam={camera_id} using '{name}'" + ("" if handle is not None else " -> NOT active"))
    return handle
