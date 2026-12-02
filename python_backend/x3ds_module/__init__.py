"""X3D-S action model for the WLS backend.

Drop-in alternative to videomae_service: same attach() signature, same handle
with observe()/fuse(), same config switches. See README.md for how to wire it in.

    import x3ds_module
    vm = x3ds_module.attach(camera_id, always_active_ops=[...], fps_source=...)
    if vm is not None:
        vm.observe(frame, persons, now)
        vm.fuse(persons, now)

Switched on in config.json -> "x3ds" ("enabled": false by default).
"""
import os
import threading
import time

from .config import TAG, X3DSConfig
from .service import X3DSHandle, X3DSService

__all__ = ["attach", "X3DSConfig", "X3DSService", "X3DSHandle", "TAG"]

_SERVICE = None
_LOCK = threading.Lock()


def attach(camera_id, always_active_ops=(), fps_source=None, config=None, backend=None):
    """Return an X3DSHandle for this camera, or None (switched off, or the model
    could not be loaded). The model is loaded once, by the first camera; every
    later camera shares it.

    Never raises: if anything goes wrong it prints why and returns None, so the
    app carries on with the existing logic alone.
    """
    global _SERVICE
    try:
        from config_utils import BASE_DIR, CONFIG
    except Exception:  # noqa: BLE001
        BASE_DIR, CONFIG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), {}

    cfg = X3DSConfig.from_dict(config if config is not None else CONFIG.get("x3ds"))
    if not cfg.enabled:
        return None
    with _LOCK:
        if _SERVICE is None:
            try:
                device = cfg.device
                if device == "auto":
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                if backend is None:
                    from .encoder import X3DSBackend
                    path = cfg.resolve(cfg.model)
                    if not os.path.exists(path):
                        raise FileNotFoundError(f"model not found: {path}")
                    weights = cfg.resolve(cfg.backbone_weights)
                    if not os.path.exists(weights):
                        raise FileNotFoundError(f"backbone weights not found: {weights}")
                    backend = X3DSBackend(path, device, weights=weights)
                log_path = os.path.join(BASE_DIR, cfg.log_dir,
                                        time.strftime("x3ds_timeline_%Y%m%d_%H%M%S.csv"))
                _SERVICE = X3DSService(cfg, backend, log_path)
                _SERVICE.start()
            except Exception as exc:  # noqa: BLE001
                print(f"{TAG} NOT started ({type(exc).__name__}: {exc}). "
                      f"The app continues with your logic alone.")
                return None
        svc = _SERVICE
    return X3DSHandle(svc, camera_id, always_active_ops, fps_source)


def _reset_for_tests():
    global _SERVICE
    if _SERVICE is not None:
        _SERVICE.stop()
    _SERVICE = None
