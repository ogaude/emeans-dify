import numpy as np
import pytest

from emeans_server.core.cluster import cluster, resolve_k

# faiss e_means can emit a harmless overflow RuntimeWarning on degenerate (duplicate) inputs.
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")


@pytest.mark.parametrize(
    "n,k,t,want",
    [(10, 3, None, 3), (10, None, 4, 3), (10, 50, None, 10), (10, 0, None, 1)],
)
def test_resolve_k(n, k, t, want):
    assert resolve_k(n, k, t) == want


def test_resolve_k_needs_exactly_one():
    with pytest.raises(ValueError):
        resolve_k(10, 2, 3)
    with pytest.raises(ValueError):
        resolve_k(10, None, None)


def test_single_row():
    x = np.ones((1, 4), np.float32) / 2
    r = cluster(x, 1)
    assert r.k == 1 and list(r.labels) == [0]


@pytest.mark.parametrize("n", [2, 6, 9, 12])
@pytest.mark.parametrize("seed", range(10))
def test_n_equals_k_is_a_permutation(clustered, n, seed):
    # Upstream e-means revival breaks this in about half the runs; the sidecar skips training.
    x = clustered(n, 8, n, seed=seed, noise=1.0)
    r = cluster(x, n, seed=seed)
    assert r.labels.tolist() == list(range(n))
    assert r.sizes.tolist() == [1] * n and r.k == n
    np.testing.assert_allclose(r.centroids, x)
    np.testing.assert_allclose(r.similarities, 1.0, atol=1e-5)


def test_k_above_n_clamps_to_one_row_per_cluster(clustered):
    x = clustered(5, 8, 5, seed=3, noise=1.0)
    r = cluster(x, 50)
    assert r.k == 5 and r.labels.tolist() == list(range(5))


def test_identical_vectors_finite():
    x = np.tile(np.array([[1.0, 0, 0, 0]], np.float32), (50, 1))
    r = cluster(x, 4)
    assert np.isfinite(r.centroids).all()
    assert int(r.sizes.sum()) == 50


def test_deterministic_and_matches_argmax(clustered):
    x = clustered(200, 12, 5, seed=2)
    a = cluster(x, 5, seed=7)
    b = cluster(x, 5, seed=7)
    assert (a.labels == b.labels).all()
    assert (a.labels == (x @ a.centroids.T).argmax(1)).all()
    assert a.labels.dtype == np.int64 and a.centroids.dtype == np.float32
    assert a.centroids.shape == (5, 12) and a.similarities.shape == (200,)
    assert int(a.sizes.sum()) == 200
