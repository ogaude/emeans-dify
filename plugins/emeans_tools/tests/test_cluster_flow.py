import json

import pytest

from emeans_tools_lib.cluster_flow import run_cluster
from emeans_tools_lib.dedup_flow import ChunkInput, DedupInputError


class StubClient:
    """Stands in for EmeansClient: labels and similarities come from the test."""

    def __init__(self, labels, sims=None, meta=None):
        self.labels = labels
        self.sims = sims
        self.meta = meta
        self.calls = []

    def cluster(self, vectors, *, k=None, target_cluster_size=None, unused_threshold=None):
        n = vectors.to_wire()["shape"][0]
        self.calls.append(
            {"n": n, "k": k, "target": target_cluster_size, "threshold": unused_threshold}
        )
        labels = self.labels(n) if callable(self.labels) else list(self.labels)
        assert len(labels) == n
        sims = list(self.sims) if self.sims is not None else [1.0] * n
        resp = {
            "labels": labels,
            "similarities": sims,
            "k_requested": k,
            "target_cluster_size": target_cluster_size,
        }
        if self.meta is not None:
            resp["meta"] = self.meta
        return resp


def embed(texts):
    return [[1.0, 0.0] for _ in texts]


def general(chunks):
    return ChunkInput(kind="general", general=list(chunks))


def run(chunks, client, **kw):
    return run_cluster(general(chunks), embed_fn=embed, client=client, **kw)


CHUNKS = ["a0", "b0", "a1", "b1", "a2", "b2"]
LABELS = [7, 3, 7, 3, 7, 3]
SIMS = [0.5, 0.9, 0.8, 0.7, 0.6, 0.9]


def test_renumbered_by_first_appearance():
    out = run(CHUNKS, StubClient(LABELS, SIMS), k=2)
    assert out.result == ["a0", "a1", "a2", "b0", "b1", "b2"]
    assert out.labels == [0, 0, 0, 1, 1, 1]
    assert out.cluster_sizes == [3, 3]


def test_representatives_closest_keeps_document_order():
    out = run(CHUNKS, StubClient(LABELS, SIMS), k=2, mode="representatives")
    # a1 (0.8) closest of cluster 0; b1 index 1 wins the 0.9 tie with b2 (lowest index)
    assert out.result == ["b0", "a1"]
    assert out.labels == [1, 0]
    assert out.clusters["order"] == "document"
    dropped = {d["index"]: d for d in out.clusters["dropped"]}
    assert set(dropped) == {0, 3, 4, 5}
    assert dropped[0]["cluster"] == 0 and dropped[0]["representative_index"] == 2
    assert dropped[5]["cluster"] == 1 and dropped[5]["representative_index"] == 1
    assert out.summary == "6 chunks -> 2 clusters, kept 2 representatives (closest)"


def test_representatives_top_r_keeps_r_and_small_clusters_whole():
    chunks = ["a0", "b0", "a1", "a2", "a3"]
    labels = [0, 1, 0, 0, 0]
    sims = [0.1, 0.9, 0.8, 0.7, 0.2]
    out = run(
        chunks, StubClient(labels, sims), k=2, mode="representatives", representative="top_r", r=2
    )
    assert out.result == ["b0", "a1", "a2"]
    cluster0 = out.clusters["clusters"][0]
    assert cluster0["representative_indices"] == [2, 3]


def test_blank_chunks_reorder_goes_last_with_minus_one():
    chunks = ["a0", "   ", "b0", "a1", ""]
    client = StubClient([0, 1, 0], [1.0, 1.0, 1.0])
    out = run(chunks, client, k=2)
    assert client.calls[0]["n"] == 3  # blanks never reach the sidecar
    assert out.result == ["a0", "a1", "b0", "   ", ""]
    assert out.labels == [0, 0, 1, -1, -1]
    assert out.clusters["n_blank"] == 2
    assert out.cluster_sizes == [2, 1]
    assert "2 blank chunks kept untouched" in out.summary


def test_blank_chunks_kept_in_representatives_mode():
    chunks = ["a0", " ", "a1", "b0"]
    out = run(chunks, StubClient([0, 0, 1], [0.9, 0.5, 0.9]), k=2, mode="representatives")
    assert out.result == ["a0", " ", "b0"]
    assert out.labels == [0, -1, 1]


def test_single_non_blank_chunk_skips_sidecar():
    client = StubClient([])
    out = run(["only", " ", "  "], client)
    assert client.calls == []
    assert out.result == ["only", " ", "  "]
    assert out.labels == [0, -1, -1]
    assert out.cluster_sizes == [1]


def test_all_blank_chunks_skip_sidecar():
    client = StubClient([])
    out = run([" ", "\n"], client)
    assert client.calls == []
    assert out.labels == [-1, -1] and out.cluster_sizes == []
    assert out.result == [" ", "\n"]


def test_sends_exactly_one_of_k_or_target():
    client = StubClient([0, 0])
    run(["a", "b"], client, cluster_size=7)
    run(["a", "b"], client, k=1)
    assert client.calls[0] == {"n": 2, "k": None, "target": 7, "threshold": 0.1}
    assert client.calls[1] == {"n": 2, "k": 1, "target": None, "threshold": 0.1}


def test_dropped_entries_capped():
    n = 400
    chunks = [f"chunk {i}" for i in range(n)]
    labels = [0] * n
    sims = [1.0 - i / 1000 for i in range(n)]
    out = run(
        chunks,
        StubClient(labels, sims),
        k=1,
        mode="representatives",
        max_chunks=1000,
        report_cap_entries=200,
    )
    assert len(out.clusters["dropped"]) == 200
    assert out.clusters["truncated"] == 199  # 399 dropped, 200 listed


def test_members_capped():
    n = 120
    chunks = [f"chunk {i}" for i in range(n)]
    out = run(chunks, StubClient([0] * n), k=1)
    entry = out.clusters["clusters"][0]
    assert len(entry["members"]) == 50 and entry["members_truncated"] == 70
    assert out.cluster_sizes == [120]


def test_cluster_entries_capped():
    n = 300
    chunks = [f"chunk {i}" for i in range(n)]
    out = run(chunks, StubClient(list(range(n))), cluster_size=2, clusters_cap=200)
    assert len(out.clusters["clusters"]) == 200
    assert out.clusters["clusters_truncated"] == 100
    assert len(out.cluster_sizes) == 300 and len(out.labels) == 300


@pytest.mark.parametrize("mode", ["reorder", "representatives"])
def test_report_stays_small_at_2000_chunks(mode):
    n = 2000
    chunks = [f"{i:04d} " + "x" * 395 for i in range(n)]
    client = StubClient(lambda m: [i // 2 for i in range(m)])
    out = run(chunks, client, cluster_size=2, mode=mode, max_chunks=2000)
    assert out.clusters["k_used"] == 1000
    assert len(json.dumps(out.clusters).encode()) < 200_000


def test_output_size_limit():
    with pytest.raises(DedupInputError, match="Estimated output size"):
        run(["a" * 100, "b" * 100], StubClient([0, 1]), k=2, max_output_bytes=100)


def test_max_chunks_enforced():
    with pytest.raises(DedupInputError, match="max_chunks=3"):
        run(["a", "b", "c", "d"], StubClient([]), max_chunks=3)


def test_empty_sidecar_cluster_is_ignored():
    # label 1 is never used (an empty cluster on the sidecar side)
    out = run(["a", "b", "c"], StubClient([0, 2, 2]), k=3)
    assert out.cluster_sizes == [1, 2]
    assert out.clusters["k_used"] == 2 and out.clusters["k_requested"] == 3


PAIRS = [
    {"parent_content": "p0", "child_contents": ["c00"]},
    {"parent_content": "p1", "child_contents": ["c10", "c11"]},
    {"parent_content": "p2", "child_contents": ["c20"]},
    {"parent_content": "p3", "child_contents": ["c30"]},
]


def pc(mode="paragraph"):
    return ChunkInput(kind="parent_child", parent_mode=mode, pairs=list(PAIRS))


def test_parent_child_reorder_keeps_children_with_parents():
    client = StubClient([0, 1, 0, 1])
    out = run_cluster(pc(), embed_fn=embed, client=client, k=2)
    assert out.result["parent_mode"] == "paragraph"
    assert [p["parent_content"] for p in out.result["parent_child_chunks"]] == [
        "p0",
        "p2",
        "p1",
        "p3",
    ]
    assert out.result["parent_child_chunks"][2] == PAIRS[1]
    assert out.labels == [0, 0, 1, 1]
    assert out.summary == "4 parents -> 2 clusters (reorder)"


def test_parent_child_representatives_drops_whole_pairs():
    client = StubClient([0, 1, 0, 1], [0.9, 0.5, 0.1, 0.8])
    out = run_cluster(pc(), embed_fn=embed, client=client, k=2, mode="representatives")
    assert [p["parent_content"] for p in out.result["parent_child_chunks"]] == ["p0", "p3"]


def test_parent_child_full_doc_short_circuits():
    client = StubClient([])
    out = run_cluster(pc("full_doc"), embed_fn=embed, client=client)
    assert client.calls == []
    assert out.result == {"parent_mode": "full_doc", "parent_child_chunks": PAIRS}
    assert out.labels == [0] and out.cluster_sizes == [1]
    assert "full_doc" in out.summary


def test_unused_threshold_forwarded_and_reported():
    client = StubClient(LABELS, SIMS)
    out = run(CHUNKS, client, k=2, unused_threshold=0.0)
    assert client.calls[0]["threshold"] == 0.0
    assert out.clusters["unused_threshold"] == 0.0


def test_unused_threshold_reported_from_sidecar_echo():
    class Echo(StubClient):
        def cluster(self, vectors, **kw):
            resp = super().cluster(vectors, **kw)
            resp["unused_threshold"] = 0.5  # top level is not the echo; meta is
            resp["meta"] = {**(resp.get("meta") or {}), "unused_threshold": 0.25}
            return resp

    out = run(CHUNKS, Echo(LABELS, SIMS), k=2, unused_threshold=0.1)
    assert out.clusters["unused_threshold"] == 0.25


def test_unused_threshold_default_forwarded_with_target():
    client = StubClient(LABELS, SIMS)
    out = run(CHUNKS, client)
    assert client.calls[0]["threshold"] == 0.1
    assert out.clusters["unused_threshold"] == 0.1


NOTE_CHUNK = "; k >= distinct chunk count (6): one per cluster, no clustering"
NOTE_PARENT = "; k >= distinct parent count (4): one per cluster, no clustering"


def test_trained_true_when_sidecar_omits_meta():
    out = run(CHUNKS, StubClient(LABELS, SIMS), k=2)
    assert out.clusters["trained"] is True
    assert "no clustering" not in out.summary


def test_trained_true_when_meta_says_trained():
    out = run(CHUNKS, StubClient(LABELS, SIMS, meta={"trained": True}), k=2)
    assert out.clusters["trained"] is True
    assert "no clustering" not in out.summary


def test_trained_false_adds_chunk_note():
    meta = {"trained": False, "engine": "none"}
    out = run(CHUNKS, StubClient(list(range(6)), SIMS, meta=meta), k=6)
    assert out.clusters["trained"] is False
    assert out.summary.endswith(NOTE_CHUNK)


def test_trained_false_adds_parent_note():
    inp = ChunkInput(kind="parent_child", parent_mode="paragraph", pairs=list(PAIRS))
    client = StubClient(list(range(len(PAIRS))), meta={"trained": False})
    out = run_cluster(
        inp,
        embed_fn=lambda t: [[float(i), 1.0] for i, _ in enumerate(t)],
        client=client,
        k=len(PAIRS),
    )
    assert out.clusters["trained"] is False
    assert out.summary.endswith(NOTE_PARENT)


def test_trained_false_on_full_doc_without_note():
    inp = ChunkInput(kind="parent_child", parent_mode="full_doc", pairs=list(PAIRS))
    out = run_cluster(inp, embed_fn=embed, client=StubClient([0]))
    assert out.clusters["trained"] is False
    assert out.summary == "full_doc: only one parent; nothing to cluster"


def test_trained_false_note_counts_distinct_chunks():
    # 5 chunks, 3 distinct: k = 3 is below the chunk count but covers every distinct chunk.
    chunks = ["a0", "b0", "a0", "c0", "b0"]
    client = StubClient([0, 1, 2], meta={"trained": False, "engine": "none"})
    out = run(chunks, client, k=3)
    assert out.clusters["trained"] is False
    assert out.summary.startswith("5 chunks -> 3 clusters")
    assert out.summary.endswith("; k >= distinct chunk count (3): one per cluster, no clustering")
    assert out.labels == [0, 0, 1, 1, 2]


@pytest.mark.parametrize("chunks", [["a"], ["a", "a"]])
def test_trained_false_when_fewer_than_two_unique(chunks):
    client = StubClient([0])
    out = run(chunks, client)
    assert client.calls == []
    assert out.clusters["trained"] is False
    assert "no clustering" not in out.summary
