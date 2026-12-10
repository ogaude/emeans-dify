"""Run one benchmark repeat in its own process: warm-up, timed train, save centroids.

Usage: python cell.py '<spec json>'. Prints one JSON line on stdout.
Spec keys: dataset, engine, n, k, d, seed, rep, key, params.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import engines
import gen
import machine

CENTROID_DIR = Path(__file__).parent / ".cache" / "centroids"


def centroid_path(key: str, rep: int) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", key)
    return CENTROID_DIR / f"{safe}-r{rep}.npy"


def _warmup(spec: dict, x: np.ndarray) -> None:
    name = spec["engine"]
    if name.startswith("_"):
        return
    n, k = len(x), spec["k"]
    if name.startswith("emeans_core_gpu"):
        rows = min(n, max(4096, 2 * k))
        wk = k
    else:
        rows = min(n, 4096)
        wk = min(k, 64)
    wk = max(1, min(wk, rows - 1)) if rows > 1 else 1
    engines.run_engine(
        name, np.ascontiguousarray(x[:rows]), wk, seed=spec["seed"], params=spec["params"]
    )


def main(argv: list[str]) -> int:
    spec = json.loads(argv[1])
    try:
        x = np.ascontiguousarray(
            gen.load_dataset(spec["dataset"], spec["n"], spec["d"], spec["seed"])
        )
        _warmup(spec, x)
        res = engines.run_engine(
            spec["engine"], x, spec["k"], seed=spec["seed"], params=spec["params"]
        )
        CENTROID_DIR.mkdir(parents=True, exist_ok=True)
        path = centroid_path(spec["key"], spec["rep"])
        np.save(path, res["centroids"])
        out = {
            "status": "ok",
            "train_s": res["train_s"],
            "iterations": res["iterations"],
            "extras": res["extras"],
            "versions": machine.versions(),
            "centroids_path": str(path),
        }
    except Exception as exc:  # noqa: BLE001 - class name only, no message or paths
        out = {"status": "error", "error": type(exc).__name__}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
