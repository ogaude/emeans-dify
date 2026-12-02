import numpy as np

from emeans_server.core.diversify import diversify, select_all, select_cluster, select_mmr


def test_select_all_sorted_ties_lowest_index():
    rel = np.array([0.5, 0.9, 0.5, 0.1])
    assert select_all(rel) == [1, 0, 2, 3]
    assert select_all(np.array([])) == []


def test_select_cluster_leaders_then_fill():
    rel = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert select_cluster(rel, labels, 4) == [0, 3, 1, 2]


def test_select_cluster_ties_and_empty_labels():
    rel = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([0, 0, 2, 2])  # label 1 is empty
    assert select_cluster(rel, labels, 2) == [0, 2]
    # fewer clusters than top_n: one per cluster then fill
    assert select_cluster(rel, labels, 3) == [0, 2, 1]


def test_diversify_empty_and_single():
    x = np.zeros((0, 4), dtype=np.float32)
    q = np.ones(4, dtype=np.float32) / 2
    r = diversify(x, q, None, 3, "cluster", None, 0.5)
    assert r.selected == [] and r.method_used == "none"
    one = np.array([[1, 0, 0, 0]], dtype=np.float32)
    for method in ("cluster", "mmr"):
        r = diversify(one, q, None, 1, method, None, 0.5)
        assert r.selected == [0] and r.method_used == "all"


def test_diversify_top_n_none_zero_and_large():
    x = np.eye(4, dtype=np.float32)
    q = x[2]
    for top_n in (None, 0, 4, 9):
        r = diversify(x, q, None, top_n, "cluster", None, 0.5)
        assert r.selected[0] == 2 and len(r.selected) == 4 and r.method_used == "all"


def test_mmr_lambda_one_is_pure_relevance():
    x = np.eye(5, dtype=np.float32)
    rel = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    assert select_mmr(x, rel, 3, 1.0) == [1, 3, 2]


def test_mmr_lambda_zero_prefers_dissimilar():
    a = np.array([1, 0, 0], dtype=np.float32)
    near = np.array([0.99, 0.14, 0], dtype=np.float32)
    near /= np.linalg.norm(near)
    far = np.array([0, 0, 1], dtype=np.float32)
    x = np.stack([a, near, far])
    assert select_mmr(x, np.array([1.0, 0.9, 0.1]), 2, 0.0) == [0, 2]


def test_mmr_drops_duplicate():
    dup = np.array([1, 0, 0], dtype=np.float32)
    x = np.stack(
        [dup, dup, np.array([0, 1, 0], dtype=np.float32), np.array([0, 0, 1], dtype=np.float32)]
    )
    sel = select_mmr(x, np.array([1.0, 1.0, 0.8, 0.0]), 2, 0.5)
    assert sorted(sel) in ([0, 2], [1, 2])


def test_mmr_constant_relevance_no_divide_by_zero():
    x = np.eye(4, dtype=np.float32)
    sel = select_mmr(x, np.ones(4), 3, 0.5)
    assert sel == [0, 1, 2]


def test_diversify_mmr_reports_raw_relevance():
    x = np.eye(4, dtype=np.float32)
    r = diversify(x, x[0], np.array([4.0, 3.0, 2.0, 1.0]), 2, "mmr", None, 1.0)
    assert r.method_used == "mmr" and r.k_used is None
    assert r.selected == [0, 1] and r.relevance == [4.0, 3.0]


def _tight_cone_with_paraphrase():
    # Gram matrix like bge-style embeddings of one document: background cosine ~0.6 and one
    # paraphrase pair (docs 0 and 1) at 0.94.
    gram = np.full((5, 5), 0.6)
    np.fill_diagonal(gram, 1.0)
    gram[0, 1] = gram[1, 0] = 0.94
    x = np.linalg.cholesky(gram).astype(np.float32)
    rel = np.array([0.719, 0.70, 0.68, 0.665, 0.648])
    return x, rel


def test_mmr_redundancy_is_on_the_relevance_scale():
    x, rel = _tight_cone_with_paraphrase()
    assert select_mmr(x, rel, 2, 0.5) == [0, 2]
    assert select_mmr(x, rel, 2, 0.7) == [0, 2]
    assert select_mmr(x, rel, 2, 0.9) == [0, 1]
    assert select_mmr(x, rel, 2, 1.0) == [0, 1]


def test_mmr_constant_similarity_no_divide_by_zero():
    x = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (4, 1))
    assert select_mmr(x, np.array([4.0, 3.0, 2.0, 1.0]), 3, 0.5) == [0, 1, 2]


def test_select_cluster_round_robin_fill():
    rel = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert select_cluster(rel, labels, 4, fill="round_robin") == [0, 3, 1, 4]
    assert select_cluster(rel, labels, 5, fill="round_robin") == [0, 3, 1, 4, 2]
    assert select_cluster(rel, labels, 4, fill="relevance") == [0, 3, 1, 2]


def test_select_cluster_round_robin_unequal_and_ties():
    rel = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    labels = np.array([0, 0, 0, 0, 1])
    assert select_cluster(rel, labels, 4, fill="round_robin") == [0, 4, 1, 2]
    rel = np.array([0.5, 0.5, 0.5, 0.5])
    labels = np.array([0, 0, 1, 1])
    assert select_cluster(rel, labels, 4, fill="round_robin") == [0, 2, 1, 3]


def test_diversify_mmr_ignores_fill():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(12, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = x[0]
    a = diversify(x, q, None, 4, "mmr", None, 0.5)
    b = diversify(x, q, None, 4, "mmr", None, 0.5, fill="round_robin")
    assert a.selected == b.selected


def _blobs(seed: int, n: int = 12, d: int = 8) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, d))
    x = np.vstack([centers[i % 4] + 0.6 * rng.normal(size=d) for i in range(n)]).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = x.mean(axis=0)
    return x, (q / np.linalg.norm(q)).astype(np.float32)


def test_cluster_selection_does_not_depend_on_input_order():
    changed = 0
    for seed in range(6):
        x, q = _blobs(seed)
        base = diversify(x, q, None, 3, "cluster", None, 0.5)
        base_set = {tuple(np.round(x[i], 6)) for i in base.selected}
        rng = np.random.default_rng(100 + seed)
        for _ in range(8):
            perm = rng.permutation(len(x))
            res = diversify(x[perm], q, None, 3, "cluster", None, 0.5)
            got = {tuple(np.round(x[perm][i], 6)) for i in res.selected}
            changed += got != base_set
    assert changed == 0


def test_cluster_labels_follow_the_input_rows():
    x, q = _blobs(1)
    res = diversify(x, q, None, 3, "cluster", None, 0.5)
    assert len(res.labels) == len(x)
    assert sorted(set(res.labels)) == list(range(res.k_used))


def _selected_rows(x, q, perm, scores, method, top_n, fill="relevance"):
    res = diversify(
        x[perm], q, None if scores is None else scores[perm], top_n, method, None, 0.5, 1234, fill
    )
    return sorted(tuple(np.round(x[perm][i], 6)) for i in res.selected)


def _assert_order_free(x, q, scores, method, top_n, fill="relevance", trials=40):
    rng = np.random.default_rng(5)
    base = _selected_rows(x, q, np.arange(len(x)), scores, method, top_n, fill)
    for _ in range(trials):
        perm = rng.permutation(len(x))
        assert _selected_rows(x, q, perm, scores, method, top_n, fill) == base


def test_mmr_selection_does_not_depend_on_input_order():
    for seed in range(4):
        x, q = _blobs(seed, n=14)
        _assert_order_free(x, q, None, "mmr", 4)


def test_tied_scores_do_not_make_the_selection_depend_on_input_order():
    x, q = _blobs(3, n=14)
    tied = np.round(x @ q, 1).astype(np.float64)
    equal = np.ones(len(x))
    for scores in (tied, equal):
        _assert_order_free(x, q, scores, "cluster", 3)
        _assert_order_free(x, q, scores, "cluster", 5, fill="round_robin")
        _assert_order_free(x, q, scores, "mmr", 3)


def test_exact_duplicate_rows_select_the_same_content_in_any_order():
    x, q = _blobs(2, n=10)
    x = np.vstack([x, x[:3]])
    _assert_order_free(x, q, None, "cluster", 4)
    _assert_order_free(x, q, None, "mmr", 4)


def test_labels_and_selection_map_back_to_input_rows():
    x, q = _blobs(4, n=12)
    perm = np.random.default_rng(1).permutation(len(x))
    a = diversify(x, q, None, 4, "cluster", None, 0.5)
    b = diversify(x[perm], q, None, 4, "cluster", None, 0.5)
    inv = np.argsort(perm)
    # rows in the same cluster stay together whatever the order
    la, lb = np.asarray(a.labels), np.asarray(b.labels)[inv]
    pairs_a = la[:, None] == la[None, :]
    pairs_b = lb[:, None] == lb[None, :]
    assert (pairs_a == pairs_b).all()
    assert [round(r, 9) for r in a.relevance] == [round(r, 9) for r in b.relevance]


def test_cluster_passes_unused_threshold_explicitly(monkeypatch):
    import emeans_server.core.diversify as mod
    from emeans_server.core.cluster import DEFAULT_UNUSED_THRESHOLD

    seen = {}
    real = mod.cluster

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "cluster", spy)
    x, q = _blobs(0)
    diversify(x, q, None, 3, "cluster", None, 0.5)
    assert seen["unused_threshold"] == DEFAULT_UNUSED_THRESHOLD == 0.1


def test_cluster_selection_on_fixed_input_is_pinned():
    # Pinned before unused_threshold was passed explicitly: the selection must not change. The
    # n=40 case is sensitive to the threshold (0.0, 0.5 and 0.9 each pick a different set).
    cases = {
        (0, 12, 3): [5, 6, 0],
        (1, 20, 4): [10, 8, 19, 13],
        (7, 40, 5): [6, 8, 23, 17, 1],
    }
    for (seed, n, top_n), want in cases.items():
        x, q = _blobs(seed, n=n)
        res = diversify(x, q, None, top_n, "cluster", None, 0.5)
        assert res.selected == want
