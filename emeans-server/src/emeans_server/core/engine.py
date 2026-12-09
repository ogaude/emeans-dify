import importlib.metadata
import platform
import threading
import time

from emeans_server.settings import Settings


def probe_gpu_detail() -> tuple[str | None, str]:
    """Return (backend or None, reason). Never raises: any GPU stack failure means CPU."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None, "no GPU available"
        import emeans_rocm  # noqa: F401

        return ("rocm" if getattr(torch.version, "hip", None) else "cuda"), "GPU available"
    except Exception as exc:  # noqa: BLE001  any GPU/CUDA/ROCm failure falls back to CPU
        return None, f"probe failed: {type(exc).__name__}"


def probe_gpu() -> str | None:
    """Return a GPU backend name, or None when no usable GPU is present. Never raises."""
    return probe_gpu_detail()[0]


_probe_lock = threading.Lock()
_probe_cache: tuple[str | None, str] | None = None
_cooldown_until = 0.0


def cached_probe() -> tuple[str | None, str]:
    """Run the GPU probe once per process (it imports torch) and reuse the answer."""
    global _probe_cache
    with _probe_lock:
        if _probe_cache is None:
            _probe_cache = probe_gpu_detail()
        return _probe_cache


def reset_probe_cache() -> None:
    """Forget the cached probe and any cooldown (tests)."""
    global _probe_cache, _cooldown_until
    with _probe_lock:
        _probe_cache = None
        _cooldown_until = 0.0


def mark_gpu_failed(settings: Settings) -> None:
    """Keep the GPU out of use for EMEANS_GPU_COOLDOWN_S after a GPU error."""
    global _cooldown_until
    with _probe_lock:
        _cooldown_until = time.monotonic() + settings.gpu_cooldown_s


def gpu_cooling_down() -> bool:
    return time.monotonic() < _cooldown_until


def gpu_status(settings: Settings) -> tuple[bool, str]:
    """Return (usable, reason): may this sidecar use a GPU at all? Never raises.

    Independent of n, unlike select_backend's EMEANS_GPU_MIN_N gate. Feeds the /health
    `gpu` block; dedup `auto` does not depend on it.
    """
    if settings.device == "cpu":
        return False, "EMEANS_DEVICE=cpu"
    if gpu_cooling_down():
        return False, "cooldown after GPU error"
    found, reason = cached_probe()
    return found is not None, reason


def select_backend(n: int, settings: Settings) -> str:
    if settings.device == "cpu" or n < settings.gpu_min_n or gpu_cooling_down():
        return "cpu"
    return cached_probe()[0] or "cpu"


def health_backend(settings: Settings) -> str:
    """Backend a large request would use right now, independent of n."""
    if settings.device == "cpu" or gpu_cooling_down():
        return "cpu"
    return cached_probe()[0] or "cpu"


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def engine_versions(settings: Settings) -> dict:
    gpu_mode = settings.device != "cpu"
    return {
        "emeans_core": _version("emeans-core"),
        "faiss": _version("faiss-cpu"),
        "numpy": _version("numpy"),
        "python": platform.python_version(),
        "emeans_rocm": _version("emeans-rocm") if gpu_mode else None,
        "torch": _version("torch") if gpu_mode else None,
    }
