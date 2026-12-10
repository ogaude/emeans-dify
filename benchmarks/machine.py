"""Machine and library version records attached to every benchmark cell."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = ("faiss-cpu", "numpy", "scikit-learn", "emeans-core", "emeans-rocm", "torch", "triton")
# Always recorded (None when not installed): every record names the engine and its AMD backend.
ALWAYS = ("emeans-core", "emeans-rocm")
# What must agree for GPU rows to share one table: the fit's code path (emeans-core dispatch,
# emeans-rocm kernels, the torch build with its HIP runtime, the Triton compiler, faiss-cpu used by
# emeans-core) and the device (the tuned tables are per GPU). numpy and scikit-learn are left out:
# the fit does not depend on them (numpy only moves arrays; the versions used to score are
# recorded apart, as score_versions).
STACK_KEYS = (
    "emeans-core",
    "emeans-rocm",
    "torch",
    "torch_hip",
    "triton",
    "hip",
    "faiss-cpu",
    "gpu",
)
# Fields of a block or score record, outside its versions, that also identify the stack.
RECORD_KEYS = ("engine", "backend_detail", "emeans_rocm_version")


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


def stack_of(rec: dict) -> tuple:
    """The values of STACK_KEYS in the record's versions (None when absent), then the record's
    engine, backend_detail and emeans_rocm_version."""
    vers = rec.get("versions") or {}
    return (*(vers.get(key) for key in STACK_KEYS), *(rec.get(key) for key in RECORD_KEYS))


def describe_stacks(groups: dict[tuple, list[str]]) -> str:
    """One entry per stack, "<keys whose values differ between stacks> (<its rows>)", joined by
    "; ". `groups` maps a stack_of value to the labels of the rows that have it."""
    names = (*STACK_KEYS, *RECORD_KEYS)
    differing = [i for i in range(len(names)) if len({stack[i] for stack in groups}) > 1]
    return "; ".join(
        f"{' '.join(f'{names[i]}={stack[i]}' for i in differing)} ({', '.join(rows)})"
        for stack, rows in groups.items()
    )
