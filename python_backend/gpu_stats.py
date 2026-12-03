"""Live GPU utilisation / VRAM, sampled on a background thread so drawing it on
every frame costs nothing more than reading a few cached numbers.

Two views, burned onto the annotated video:
  THIS APP : SM % and VRAM of this process only (same source as `nvidia-smi pmon`),
             so another user's job on the same GPU is not counted.
  card     : whole-device SM % and VRAM, everyone included.
All the models (detector, Re-ID, pose, action model) run as threads of this one
process, so "this app" covers all of them.

Never raises: if there is no GPU, or pynvml is not installed, the text is
"GPU: n/a" and the app runs exactly as before.
"""
import os
import threading
import time

TAG = "[GPU]"

_lock = threading.Lock()
_state = {"ok": False}
_started = False


def _process_util(pynvml, handle, pid):
    """Mean SM % of `pid` over NVML's samples from the last second (0 if it ran no GPU work)."""
    since = int((time.time() - 1.0) * 1e6)
    try:
        samples = pynvml.nvmlDeviceGetProcessUtilization(handle, since)
    except pynvml.NVMLError:
        return 0.0
    mine = [s.smUtil for s in samples if s.pid == pid]
    return sum(mine) / len(mine) if mine else 0.0


def _sample_loop(handle, interval):
    import pynvml
    pid = os.getpid()
    n = 0
    sum_app = sum_card = 0.0
    peak_app = peak_card = 0.0
    while True:
        try:
            card = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            app = _process_util(pynvml, handle, pid)
            m = pynvml.nvmlDeviceGetMemoryInfo(handle)
            vram_app, others = 0.0, 0
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if p.pid == pid:
                    vram_app = (p.usedGpuMemory or 0) / (1024 * 1024)
                else:
                    others += 1
            n += 1
            sum_app += app
            sum_card += card
            peak_app = max(peak_app, app)
            peak_card = max(peak_card, card)
            with _lock:
                _state.update(ok=True, app=app, app_avg=sum_app / n, app_peak=peak_app,
                              card=card, card_avg=sum_card / n, card_peak=peak_card,
                              vram_app=vram_app, vram_used=m.used / (1024 * 1024),
                              vram_total=m.total / (1024 * 1024), others=others)
        except Exception as exc:  # noqa: BLE001
            print(f"{TAG} sampling stopped ({type(exc).__name__}: {exc})")
            return
        time.sleep(interval)


def start(index=0, interval=0.5):
    """Start the background sampler once. Safe to call from every camera; only
    the first call does anything. Never raises."""
    global _started
    if _started:
        return
    _started = True
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
    except Exception as exc:  # noqa: BLE001
        print(f"{TAG} not available ({type(exc).__name__}: {exc}); overlay will show 'n/a'")
        return
    threading.Thread(target=_sample_loop, args=(handle, interval),
                     daemon=True, name="gpu-stats").start()
    print(f"{TAG} sampling GPU {index} every {interval}s (this app + whole card)")


def get():
    """Copy of the latest numbers, or {} when not available."""
    with _lock:
        return dict(_state) if _state.get("ok") else {}


def lines():
    """Lines ready to draw on a frame (first = this app, then card, then a warning)."""
    s = get()
    if not s:
        return ["GPU: n/a"]
    out = [
        f"THIS APP GPU {s['app']:.0f}% (avg {s['app_avg']:.0f}% peak {s['app_peak']:.0f}%)"
        f" | VRAM {s['vram_app']:.0f} MB",
        f"card total: GPU {s['card']:.0f}% (avg {s['card_avg']:.0f}%)"
        f" | VRAM {s['vram_used']:.0f}/{s['vram_total']:.0f} MB",
    ]
    if s["others"]:
        out.append(f"WARNING: {s['others']} other GPU job(s) sharing the GPU")
    return out


def text():
    """Single-line form (this app only)."""
    return lines()[0]
