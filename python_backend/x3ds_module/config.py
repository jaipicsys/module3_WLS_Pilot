"""Settings for the X3D-S action model, read from config.json -> "x3ds".

Mirrors videomae_service.VMConfig so the two are interchangeable. The
preprocessing defaults below are NOT free parameters: they are what
person_multi.joblib was trained with (person_lib.py / common.py). Change them
only if you retrain.
"""
import os
from dataclasses import dataclass, field, fields

try:
    from config_utils import BASE_DIR, CONFIG
except Exception:  # noqa: BLE001  (when used outside the app, e.g. in tests)
    BASE_DIR, CONFIG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), {}

TAG = "[X3DS]"


@dataclass
class X3DSConfig:
    enabled: bool = False
    mode: str = "fuse"                      # "shadow" (log only) | "fuse" (change statuses)
    model: str = "x3ds_module/models/person_multi.joblib"
    backbone_weights: str = "x3ds_module/models/X3D_S.pyth"
    device: str = "auto"                    # auto = cuda if there is a GPU
    # ---- what the model's outputs mean ----
    classes: list = None                    # None = read them from the .joblib (it carries them)
    idle_classes: list = field(default_factory=lambda: ["background"])
    idle_indices: list = None
    active_threshold: float = 0.5           # P(active) = 1 - P(idle); active when at least this
    vote: str = "threshold"                 # "threshold": active when P(active) >= active_threshold | "argmax": top class decides (as videomae_service)
    # ---- what the model is fed (fixed by training - see crop.py / encoder.py) ----
    expand: float = 1.5                     # person box enlarged 1.5x, as in person_lib.EXPAND
    smooth: float = 0.6                     # box smoothing between frames, as in person_lib.SMOOTH
    # ---- timing ----
    window_seconds: float = 2.6             # X3D-S native clip length (13 frames @ 6/30)
    hop_seconds: float = 0.5                # one answer per person about this often
    max_age_seconds: float = 3.0            # an answer older than this is ignored
    time_source: str = "frames"             # "wall" = live camera; "frames" = frame number / fps (file replay)
    max_batch: int = 8
    min_cover: float = 0.6                  # a clip needs to span at least this much of window_seconds
    min_frames: int = 4
    # ---- fusion ----
    fusion: str = "or"                      # "or": logic OR model (default, unchanged) | "and": logic AND model (as videomae_service default)
    always_active_uses_x3ds: bool = True
    log_timeline: bool = True
    log_dir: str = "logs"

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        for k in list(d):
            if k.startswith("_"):
                d.pop(k)
            elif k not in known:
                print(f"{TAG} WARNING: unknown setting '{k}' in config x3ds (ignored)")
                d.pop(k)
        c = cls(**d)
        if c.mode not in ("shadow", "fuse"):
            raise ValueError(f"x3ds.mode must be 'shadow' or 'fuse', not '{c.mode}'")
        if c.fusion not in ("or", "and"):
            raise ValueError(f"x3ds.fusion must be 'or' or 'and', not '{c.fusion}'")
        if c.vote not in ("threshold", "argmax"):
            raise ValueError(f"x3ds.vote must be 'threshold' or 'argmax', not '{c.vote}'")
        if c.time_source not in ("wall", "frames"):
            raise ValueError("x3ds.time_source must be 'wall' or 'frames'")
        if not 0.0 <= c.smooth < 1.0:
            raise ValueError("x3ds.smooth must be in [0, 1)")
        return c

    def resolve(self, path):
        """Make a config path absolute against the backend folder."""
        return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)
