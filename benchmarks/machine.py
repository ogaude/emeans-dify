"""Machine and library version records attached to every benchmark cell."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = ("faiss-cpu", "numpy", "scikit-learn", "emeans-core", "emeans-rocm", "torch")
# Always recorded (None when not installed): every record names the engine and its AMD backend.
ALWAYS = ("emeans-core", "emeans-rocm")


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            cwd=Path(__file__).parent,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _threadpools() -> list[dict]:
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return []
    return [
        {
            "api": p.get("user_api"),
            "lib": p.get("internal_api"),
            "threads": p.get("num_threads"),
        }
        for p in threadpool_info()
    ]


def machine_info() -> dict:
    return {
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "threadpools": _threadpools(),
        "python": sys.version.split()[0],
        "git_sha": _git_sha(),
    }


def versions() -> dict:
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            if pkg in ALWAYS:
                out[pkg] = None
    if "torch" in sys.modules:
        out["torch_hip"] = getattr(sys.modules["torch"].version, "hip", None)
    return out
