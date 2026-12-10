"""Live GPU parity of cluster_gpu with the v1.0 GPU path (tests/reference_v10.py).

Local only, on a real GPU. Run with:
    python -m pytest -o addopts="" -m gpu tests/test_gpu_parity_live.py -s
Check `scripts/gpu_idle_check.sh` first.

Both paths train emeans_rocm.QuantizedEmeans with the centered BF16 cast, the same seeding and
the same assignment backend, so centroids must be equal. Labels and similarities come from
different FP32 assignments (a torch matmul in v1.0, the engine's assign through emeans-core), so
they may differ only where FP32 rounding can decide: a row may change label only at a near-tie,
and similarities may differ by the FP32 product error of each side.
"""

import base64
import importlib.metadata
import math
from functools import cache

import emeans_core
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import reference_v10
from conftest import b64
from fastapi.testclient import TestClient
from test_dedup_recall import make_low_contrast

from emeans_server.app import create_app
from emeans_server.core import engine
from emeans_server.core.dedup import dedup_exact, dedup_hybrid
from emeans_server.core.gpu import cluster_gpu
from emeans_server.settings import Settings

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"),
]

AUTH = {"Authorization": "Bearer k"}

THRESHOLD = 0.95
NEIGHBOURS = 16
CLUSTER_SIZE = 50
# v1.0 hybrid recall with GPU blocking (variant gpu_bf16_centered, emeans-rocm 0.2.11), from
# benchmarks/results/gpu_recall.jsonl. That run took labels from the engine's assign, whose
# agreement with an FP32 argmax was 1.0 at 21,500 rows and 0.999907 at 53,750 rows.
RECORDED_V10_RECALL = {21_500: 0.93, 53_750: 0.8824}


def product_error(d: int) -> float:
    """Bound on the error of one FP32 dot product of two unit rows of dimension d.

    emeans-core's documented FP32 product bound (phase 5 decision D-10): d * 2**-24 with a 1 %
    margin, plus 2e-6 for the rounding of the inputs and the result.
    """
    return 1.01 * d * 2**-24 + 2e-6


@pytest.fixture(autouse=True)
def _fresh_caches():
    engine.reset_probe_cache()
    emeans_core.reset_backend_cache()
    yield
    engine.reset_probe_cache()
    emeans_core.reset_backend_cache()


@cache
def clustered_data(n: int, d: int, k: int, seed: int = 0, noise: float = 0.3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, d))
    x = centers[rng.integers(0, k, size=n)] + noise * rng.normal(size=(n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    x = x.astype(np.float32)
    return x


@cache
def low_contrast(base: int, n_pairs: int) -> np.ndarray:
    x, _ = make_low_contrast(0, n=base, n_pairs=n_pairs)
    x = np.ascontiguousarray(x, dtype=np.float32)
    return x


def test_reference_gpu_path_is_deterministic():
    """Two v1.0 runs on the same input are bit-identical; without this, parity is not testable."""
    x = clustered_data(20_000, 384, 400)
    a = reference_v10.cluster_gpu(x, 400, seed=1, nepochs=5, unused_threshold=0.1)
    b = reference_v10.cluster_gpu(x, 400, seed=1, nepochs=5, unused_threshold=0.1)
    assert np.array_equal(a.centroids, b.centroids)
    assert np.array_equal(a.labels, b.labels)
    assert np.array_equal(a.similarities, b.similarities)


@pytest.mark.parametrize("unused_threshold", [0.1, 0.0])
@pytest.mark.parametrize("seed", [1, 7])
@pytest.mark.parametrize(("n", "d", "k"), [(20_000, 384, 400), (50_000, 768, 1_000)])
def test_cluster_gpu_parity(n, d, k, seed, unused_threshold):
    x = clustered_data(n, d, k)
    kw = {"seed": seed, "nepochs": 5, "unused_threshold": unused_threshold}
    got = cluster_gpu(x, k, **kw)
    want = reference_v10.cluster_gpu(x, k, **kw)
    tol = 2 * product_error(d)

    assert np.array_equal(got.centroids, want.centroids)

    x64 = x.astype(np.float64)
    c64 = got.centroids.astype(np.float64)
    diff = np.flatnonzero(got.labels != want.labels)
    if len(diff):
        s_got = np.einsum("ij,ij->i", x64[diff], c64[got.labels[diff]])
        s_want = np.einsum("ij,ij->i", x64[diff], c64[want.labels[diff]])
        gap = np.abs(s_got - s_want)
        worst = int(gap.argmax())
        row = int(diff[worst])
        assert gap[worst] <= tol, (
            f"row {row} changed label {int(want.labels[row])} -> {int(got.labels[row])} "
            f"with a score gap {gap[worst]:.3e} > {tol:.3e}"
        )

    same = got.labels == want.labels
    sim_diff = np.abs(
        got.similarities[same].astype(np.float64) - want.similarities[same].astype(np.float64)
    )
    largest = float(sim_diff.max()) if sim_diff.size else 0.0
    assert largest <= tol

    assert np.array_equal(got.sizes, np.bincount(got.labels, minlength=k))
    assert np.array_equal(want.sizes, np.bincount(want.labels, minlength=k))
    print(
        f"parity n={n} d={d} k={k} seed={seed} unused={unused_threshold}: "
        f"differing labels {len(diff)}, largest similarity difference {largest:.3e}"
    )


def _false_drops(x: np.ndarray, dropped: dict) -> int:
    return sum(1 for j, (r, _s) in dropped.items() if float(x[j] @ x[r]) < THRESHOLD - 1e-6)


def _recall(dropped: dict, exact_dropped: dict) -> float:
    return len(set(dropped) & set(exact_dropped)) / max(1, len(exact_dropped))


def _status(kept_dropped: tuple, j: int):
    """("kept", None) or ("dropped", representative) for row j."""
    rep = kept_dropped[1].get(j)
    return ("kept", None) if rep is None else ("dropped", rep[0])


@pytest.mark.parametrize(("base", "n_pairs"), [(20_000, 1_500), (50_000, 3_750)])
def test_hybrid_recall_with_gpu_blocking(base, n_pairs):
    x = low_contrast(base, n_pairs)
    n = len(x)
    k = math.ceil(n / CLUSTER_SIZE)
    kw = {"seed": 1234, "nepochs": 5, "unused_threshold": 0.1}
    got = cluster_gpu(x, k, **kw)
    want = reference_v10.cluster_gpu(x, k, **kw)

    _ek, ed = dedup_exact(x, THRESHOLD)
    path_got = dedup_hybrid(x, THRESHOLD, got.labels, got.centroids, NEIGHBOURS)
    path_want = dedup_hybrid(x, THRESHOLD, want.labels, want.centroids, NEIGHBOURS)
    assert _false_drops(x, path_got[1]) == 0
    assert _false_drops(x, path_want[1]) == 0
    recall_got, recall_want = _recall(path_got[1], ed), _recall(path_want[1], ed)

    v10 = reference_v10.dedup_hybrid(x, THRESHOLD, want.labels, want.centroids, NEIGHBOURS)
    print(
        f"recall n={n} k={k}: core path {recall_got:.4f}, v1.0 GPU path {recall_want:.4f}, "
        f"v1.0 GPU path with v1.0 hybrid {_recall(v10[1], ed):.4f}, "
        f"recorded v1.0 {RECORDED_V10_RECALL.get(n)}"
    )

    label_diff = np.flatnonzero(got.labels != want.labels)
    if len(label_diff) == 0:
        assert path_got[0] == path_want[0]
        assert path_got[1] == path_want[1]
        return

    # Differences may cascade: the leader rule is sequential, so a row whose status changes can
    # change later rows' decisions. Every differing row must be reachable from a label change.
    differing = [j for j in range(n) if _status(path_got, j) != _status(path_want, j)]
    x64 = x.astype(np.float64)
    near = THRESHOLD - 1e-6 - 1e-4
    closure = {int(j) for j in label_diff}
    added = True
    while added:
        added = False
        for j in differing:
            if j in closure:
                continue
            reps = {_status(path_got, j)[1], _status(path_want, j)[1]} - {None}
            members = np.fromiter(sorted(closure), np.int64)
            if reps & closure or float((x64[members] @ x64[j]).max()) >= near:
                closure.add(j)
                added = True
    outside = [j for j in differing if j not in closure]
    print(
        f"recall n={n}: differing labels {len(label_diff)}, differing rows {len(differing)}, "
        f"closure {len(closure)}, recall difference {recall_got - recall_want:+.4f}"
    )
    if outside:
        j = outside[0]
        pytest.fail(
            f"row {j} differs outside the label-change closure: representative core path "
            f"{_status(path_got, j)}, v1.0 path {_status(path_want, j)}, labels "
            f"{int(got.labels[j])} and {int(want.labels[j])}"
        )


def test_api_cluster_gpu_matches_function():
    n, d, k = 20_000, 384, 400
    x = clustered_data(n, d, k)
    s = Settings(api_key="k", device="auto", gpu_min_n=1000)
    c = TestClient(create_app(s))
    r = c.post("/cluster", json={"vectors": b64(x), "k": k}, headers=AUTH)
    assert r.status_code == 200, r.text
    b = r.json()
    res = cluster_gpu(
        x, k, seed=1234, nepochs=5, unused_threshold=0.1, vram_fraction=s.gpu_vram_fraction
    )
    m = b["meta"]
    try:
        rocm_version = importlib.metadata.version("emeans-rocm")
    except importlib.metadata.PackageNotFoundError:
        rocm_version = None  # a source checkout of emeans-rocm has no dist metadata
    assert m["backend"] == "rocm"
    assert m["engine"] == f"emeans-rocm {rocm_version or '(source checkout)'}"
    assert m["quantizer"] == "bf16_centered"
    if rocm_version is not None:
        assert m["versions"]["emeans_rocm"] == rocm_version
    else:
        assert m["versions"]["emeans_rocm"] is None
    assert np.array_equal(np.asarray(b["labels"], dtype=np.int64), res.labels)
    cent = np.frombuffer(base64.b64decode(b["centroids"]["data"]), dtype="<f4").reshape(k, d)
    assert np.array_equal(cent, res.centroids)
