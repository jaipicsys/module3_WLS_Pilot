"""Frozen X3D-S feature extractor + the small classifier trained on top of it.

Copied (trimmed) from Activity_Identification_x3ds/src/common.py so this module
is self-contained: nothing here imports that project.

Two stages, exactly as the model was trained:
    13 frames of 182x182  ->  X3D-S (frozen, Kinetics-400)  ->  2048 numbers
    2048 numbers          ->  StandardScaler + LogisticRegression  ->  class probs

The Kinetics head is replaced by Identity, so the backbone returns the pooled
features that sat just before the 400-way classifier.
"""
import os

import numpy as np
import torch

T = 13                      # frames per window (what X3D-S expects)
SIZE = 182                  # X3D-S input size
SAMPLING_RATE = 6
MODEL_FPS = 30
WIN_SEC = T * SAMPLING_RATE / MODEL_FPS      # 2.6 s of video per window
MEAN = np.array([0.45, 0.45, 0.45], np.float32)
STD = np.array([0.225, 0.225, 0.225], np.float32)

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(_HERE, "models", "X3D_S.pyth")


class Encoder:
    """Frozen X3D-S trunk: a window of T frames -> one 2048-d feature vector."""

    def __init__(self, model_id="x3d_s", device=None, weights=None):
        import torch.nn as nn
        self.model_id = model_id
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        w = weights or DEFAULT_WEIGHTS
        local = os.path.isfile(w)
        try:                                    # installed package: no GitHub needed
            from pytorchvideo.models import hub as pv_hub
            m = getattr(pv_hub, model_id)(pretrained=not local)
        except (ImportError, AttributeError):   # fallback: fetch architecture from GitHub
            m = torch.hub.load("facebookresearch/pytorchvideo", model_id,
                               pretrained=not local, verbose=False)
        if local:
            ck = torch.load(w, map_location="cpu", weights_only=False)
            m.load_state_dict(ck.get("model_state", ck))
            self.weights = w
        else:
            self.weights = "torch.hub (downloaded)"
        head = m.blocks[-1]
        head.proj = nn.Identity()               # drop the Kinetics classifier
        if hasattr(head, "activation") and head.activation is not None:
            head.activation = nn.Identity()     # no softmax on features
        self.model = m.to(self.dev).eval()

    @torch.no_grad()
    def __call__(self, windows):
        """windows: list/array of [T, H, W, 3] BGR uint8 -> [B, 2048] float32."""
        x = np.stack(windows)[..., ::-1].astype(np.float32) / 255.0      # BGR->RGB
        x = (x - MEAN) / STD
        # B,T,H,W,C -> B,C,T,H,W  (X3D wants channels before time)
        x = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 4, 1, 2, 3).to(self.dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.dev.startswith("cuda")):
            h = self.model(x)
        return h.float().cpu().numpy()


class X3DSBackend:
    """Encoder + the .joblib classifier. predict(clips) -> probabilities [B, n_classes]."""

    def __init__(self, model_path, device, model_id=None, weights=None):
        import joblib
        M = joblib.load(model_path)
        self.classes = list(M["classes"])
        self.clf = M["clf"]
        self.kind = M.get("type", "?")
        backbone = model_id or M.get("backbone", "x3d_s")
        self.enc = Encoder(backbone, device=device, weights=weights)
        self.frames, self.size = T, SIZE
        self.model_path = model_path
        # clf.classes_ holds indices into M["classes"] (same convention as run_all.py)
        self._cols = np.asarray(self.clf.classes_, int)

    def predict(self, clips):
        """clips: [B, T, H, W, 3] BGR uint8 -> [B, len(self.classes)] probabilities."""
        X = self.enc(list(clips))
        P = self.clf.predict_proba(X)
        out = np.zeros((len(X), len(self.classes)), np.float64)
        out[:, self._cols] = P                  # map back to the full class list
        return out

    def describe(self):
        return (f"X3D-S ({self.enc.model_id}, frozen) + {type(self.clf).__name__} "
                f"[{self.kind}] {len(self.classes)} classes: {', '.join(self.classes)} "
                f"| weights {os.path.basename(self.enc.weights)} | device {self.enc.dev}")
