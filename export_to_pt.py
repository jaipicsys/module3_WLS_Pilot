"""Convert a person model (.joblib: StandardScaler + LogisticRegression on VideoMAE features)
into PyTorch .pt files. No arguments: edit the constants, then
  cd ~/EigenState/Activity_Identification && python export_to_pt.py

What gets saved
  <name>_head.pt      the classifier as a torch nn.Linear (scaler folded in) + class names.
                      Input: VideoMAE features [B, 768]  ->  output: probabilities [B, n_classes]
  <name>_head_ts.pt   the same head as TorchScript (load without this file's code)
  <name>_full_ts_cuda.pt / _full_ts_cpu.pt   (FULL = True) VideoMAE + head in ONE TorchScript
                      file per device (a traced VideoMAE is tied to the device it was traced on).
                      Input: clips [B, 16, 3, 224, 224], RGB, ImageNet-normalised
                      ->  output: probabilities [B, n_classes]

The script checks that the .pt gives the same probabilities as the .joblib before saving.
YOLO + BoT-SORT are not part of this: they stay as they are (welspun_v1.pt).
"""
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

# ----------------------------------------------------------------- settings --
MODEL = "models/person_multi.joblib"
FULL = True            # also export VideoMAE + head as one TorchScript file (~350 MB)
DEVICE = "cuda"        # "cuda": export GPU + CPU versions; "cpu": CPU version only
# ------------------------------------------------------------------------------

import joblib
import numpy as np
import torch
import torch.nn as nn


class ActionHead(nn.Module):
    """StandardScaler + LogisticRegression as one linear layer."""

    def __init__(self, W, b, mode):
        super().__init__()
        self.fc = nn.Linear(W.shape[1], W.shape[0])
        self.fc.weight.data = torch.tensor(W, dtype=torch.float32)
        self.fc.bias.data = torch.tensor(b, dtype=torch.float32)
        self.mode = mode                         # "binary" | "multinomial" | "ovr"

    def forward(self, x):
        z = self.fc(x)
        if self.mode == "binary":
            p = torch.sigmoid(z)
            return torch.cat([1 - p, p], dim=1)
        if self.mode == "ovr":
            p = torch.sigmoid(z)
            return p / p.sum(dim=1, keepdim=True)
        return torch.softmax(z, dim=1)


class FullModel(nn.Module):
    """VideoMAE (frozen) + head: clips [B,16,3,224,224] -> probabilities."""

    def __init__(self, videomae, head):
        super().__init__()
        self.videomae, self.head = videomae, head

    def forward(self, pixel_values):
        h = self.videomae(pixel_values=pixel_values)[0].mean(1)
        return self.head(h)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    M = joblib.load(MODEL)
    pipe = M["clf"]
    scaler, lr = pipe[0], pipe[-1]
    classes = list(M.get("classes") or ["other", M.get("cls", "positive")])

    # fold the scaler into the linear layer:  (x - mean) / scale @ W.T + b
    W = lr.coef_ / scaler.scale_
    b = lr.intercept_ - W @ scaler.mean_
    if W.shape[0] == 1:
        mode = "binary"
    else:
        mc = getattr(lr, "multi_class", "auto")
        mode = "ovr" if mc == "ovr" else "multinomial"
    head = ActionHead(W, b, mode).eval()

    # check: same probabilities as the .joblib
    rng = np.random.default_rng(0)
    X = (scaler.mean_ + rng.normal(size=(256, W.shape[1])) * scaler.scale_).astype(np.float32)
    ref = pipe.predict_proba(X)
    with torch.no_grad():
        out = head(torch.from_numpy(X)).numpy()
    diff = np.abs(ref - out).max()
    print(f"classes: {classes} | mode: {mode} | max difference vs .joblib: {diff:.2e}")
    if diff > 1e-4:
        raise SystemExit("Mismatch - not saved. Paste this output.")

    base = os.path.splitext(MODEL)[0]
    meta = {"classes": classes, "backbone": M["backbone"], "expand": M.get("expand", 1.5),
            "frames": 16, "size": 224, "win_sec": 2.0,
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    torch.save({"state_dict": head.state_dict(), "mode": mode, **meta}, base + "_head.pt")
    ts = torch.jit.script(head)
    ts.save(base + "_head_ts.pt")
    print(f"Saved {base}_head.pt and {base}_head_ts.pt")

    if FULL:
        # VideoMAE's position table is a plain tensor, so a trace bakes in the device it was traced on:
        # trace once per device (GPU file for the server, CPU file for CPU-only machines).
        from transformers import VideoMAEModel
        devs = (["cuda"] if torch.cuda.is_available() and DEVICE == "cuda" else []) + ["cpu"]
        for dev in devs:
            vm = VideoMAEModel.from_pretrained(M["backbone"], torchscript=True).eval()
            full = FullModel(vm, ActionHead(W, b, mode)).to(dev).eval()
            with torch.no_grad():
                traced = torch.jit.trace(full, torch.randn(2, 16, 3, 224, 224, device=dev), check_trace=False)
                x = torch.randn(5, 16, 3, 224, 224, device=dev)          # other batch size on purpose
                d = (full(x) - traced(x)).abs().max().item()
            print(f"full model ({dev}): traced vs original max difference {d:.2e} (batch 5)")
            if d > 1e-3:
                raise SystemExit(f"Mismatch on {dev} - not saved. Paste this output.")
            out = f"{base}_full_ts_{dev}.pt"
            traced.save(out, _extra_files={"meta.txt": repr(meta)})
            print(f"Saved {out}  (runs on {dev}; input [B,16,3,224,224] RGB normalised -> probabilities)")
            del traced, full, vm
            if dev == "cuda":
                torch.cuda.empty_cache()

    print("\nLoad later, without sklearn or this script:\n"
          f"  head = torch.jit.load('{base}_head_ts.pt')          # features [B,768] -> probs\n"
          + (f"  full = torch.jit.load('{base}_full_ts_cuda.pt')     # clips -> probs (GPU; _cpu.pt for CPU)\n" if FULL else "")
          + f"  classes = {classes}")


if __name__ == "__main__":
    main()