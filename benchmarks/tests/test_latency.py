import json
import time

import httpx
from emeans_diversity_lib.client import EmeansClient
from emeans_diversity_lib.endpoints import EmbeddingClient

import latency

KEY = "sekrit-sidecar-key-123"
TEXTS = [f"paragraph number {i} about topic {i % 7} with some words" for i in range(200)]
SIDE_URL = "http://sidecar:8000"
TEI_URL = "http://tei:80"


def _tei(request: httpx.Request) -> httpx.Response:
    time.sleep(0.01)
    inputs = json.loads(request.content)["inputs"]
    return httpx.Response(200, json=[[1.0, float(i % 5), 0.5, 0.25] for i, _ in enumerate(inputs)])


def _sidecar(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/health":
        return httpx.Response(
            200, json={"status": "ok", "service": "emeans-server", "backend": "cpu"}
        )
    time.sleep(0.02)
    body = json.loads(request.content)
    return httpx.Response(200, json={"selected": list(range(body["top_n"]))})


def _clients():
    emb = EmbeddingClient(
        "tei", TEI_URL, None, None, timeout=5, transport=httpx.MockTransport(_tei)
    )
    side = EmeansClient(SIDE_URL, KEY, transport=httpx.MockTransport(_sidecar))
    return emb, side


def _bench(spec, runs, warmup):
    emb, side = _clients()
    return side, latency.bench_config(spec, TEXTS, emb, side, SIDE_URL, TEI_URL, runs, warmup, 1)


def test_percentile_nearest_rank():
    vals = [float(i) for i in range(1, 21)]
    assert latency.percentile(vals, 50) == 10.0
    assert latency.percentile(vals, 95) == 19.0
    assert latency.percentile(vals, 100) == 20.0


def test_grid_is_16_configs_plus_4_baselines():
    grid = latency.build_grid([10, 25, 50, 100], [3, 5], ["cluster", "mmr"])
    assert len(grid) == 20
    assert sum(g["kind"] == "rerank" for g in grid) == 16
    assert [g["candidates"] for g in grid if g["kind"] == "embed_only"] == [10, 25, 50, 100]


def test_breakdown_and_warmup_excluded():
    spec = {"kind": "rerank", "candidates": 10, "top_n": 3, "method": "cluster"}
    _, rec = _bench(spec, 5, 2)
    assert rec["runs"] == 5 and rec["warmup"] == 2
    assert rec["embed_ms"]["p50"] >= 10
    assert rec["diversify_ms"]["p50"] >= 20
    assert rec["total_ms"]["p50"] >= rec["embed_ms"]["p50"] + rec["diversify_ms"]["p50"] - 0.01
    assert rec["total_ms"]["p95"] >= rec["total_ms"]["p50"]


def test_warmup_runs_not_counted():
    calls = []

    class Counting:
        def embed(self, texts):
            calls.append(len(texts))
            return [[1.0, 0.0]] * len(texts)

    spec = {"kind": "embed_only", "candidates": 10, "top_n": None, "method": None}
    latency.bench_config(spec, TEXTS, Counting(), None, SIDE_URL, TEI_URL, 4, 3, 1)
    assert len(calls) == 7  # 3 warm-up + 4 timed; only the 4 timed ones are summarised


def test_embed_only_baseline_has_no_diversify():
    spec = {"kind": "embed_only", "candidates": 10, "top_n": None, "method": None}
    _, rec = _bench(spec, 3, 1)
    assert rec["diversify_ms"]["p50"] == 0.0
    assert rec["embed_ms"]["p50"] > 0


def test_context_has_model_cpu_threads_and_no_key():
    spec = {"kind": "rerank", "candidates": 10, "top_n": 3, "method": "mmr"}
    side, rec = _bench(spec, 2, 1)
    rec.update(latency.run_context(side, 20, 3))
    blob = json.dumps(rec)
    assert KEY not in blob
    assert rec["model"] == "BAAI/bge-small-en-v1.5"
    assert rec["machine"]["cpu_model"] and rec["machine"]["cpu_count"]
    assert "threadpools" in rec["machine"]


def test_too_few_texts_is_a_clear_error():
    import pytest

    spec = {"kind": "embed_only", "candidates": 10, "top_n": None, "method": None}
    emb, side = _clients()
    with pytest.raises(ValueError, match="candidates plus at least one query"):
        latency.bench_config(spec, TEXTS[:10], emb, side, SIDE_URL, TEI_URL, 2, 1, 1)


def test_rerank_command_refuses_too_few_texts(tmp_path, monkeypatch, capsys):
    texts = tmp_path / "t.jsonl"
    texts.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS[:5]))
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("EMEANS_API_KEY", KEY)
    code = latency.main(["--texts", str(texts), "--out", str(out), "--candidates", "10"])
    assert code == 1
    assert "candidates plus a query" in capsys.readouterr().err
    assert not out.exists()


def test_pipeline_cache_is_keyed_on_model_and_texts(tmp_path, monkeypatch):
    import numpy as np

    texts = tmp_path / "t.jsonl"
    texts.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS[:20]))
    cache = tmp_path / "c.npy"
    served = {"model": "model-a"}
    calls: list[int] = []

    def fake_embed(url, batch):
        calls.append(len(batch))
        return np.ones((len(batch), 3 if served["model"] == "model-a" else 5), dtype=np.float32)

    monkeypatch.setattr(latency, "tei_model_id", lambda url: served["model"])
    monkeypatch.setattr(latency, "embed_texts", fake_embed)
    emb, model = latency.pipeline_embeddings(texts, TEI_URL, 10, cache)
    assert (emb.shape, model, len(calls)) == ((10, 3), "model-a", 1)
    # Same model and texts: reused.
    latency.pipeline_embeddings(texts, TEI_URL, 10, cache)
    assert len(calls) == 1
    # Another served model: re-embedded with its own dimension.
    served["model"] = "model-b"
    emb, model = latency.pipeline_embeddings(texts, TEI_URL, 10, cache)
    assert (emb.shape, model, len(calls)) == ((10, 5), "model-b", 2)
    # Changed texts file: re-embedded.
    texts.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS[20:40]))
    latency.pipeline_embeddings(texts, TEI_URL, 10, cache)
    assert len(calls) == 3
    # Unknown served model: never reused.
    served["model"] = None
    latency.pipeline_embeddings(texts, TEI_URL, 10, cache)
    latency.pipeline_embeddings(texts, TEI_URL, 10, cache)
    assert len(calls) == 5


def test_pipeline_command_refuses_too_few_texts(tmp_path, monkeypatch, capsys):
    texts = tmp_path / "t.jsonl"
    texts.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS[:5]))
    out = tmp_path / "out.jsonl"
    monkeypatch.setenv("EMEANS_API_KEY", KEY)

    def no_tei(*a, **k):
        raise AssertionError("TEI must not be called")

    monkeypatch.setattr(latency, "tei_model_id", no_tei)
    monkeypatch.setattr(latency, "embed_texts", no_tei)
    code = latency.main(["pipeline", "--texts", str(texts), "--out", str(out), "--sizes", "3,10"])
    assert code == 1
    assert "cannot give n=10" in capsys.readouterr().err
    assert not out.exists()


def test_pipeline_embeddings_refuses_short_texts_and_short_tei_output(tmp_path, monkeypatch):
    import numpy as np
    import pytest

    texts = tmp_path / "t.jsonl"
    texts.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS[:5]))
    monkeypatch.setattr(latency, "tei_model_id", lambda url: "m")
    monkeypatch.setattr(latency, "embed_texts", lambda url, b: np.ones((len(b) - 1, 3), np.float32))
    with pytest.raises(ValueError, match="cannot give n=10"):
        latency.pipeline_embeddings(texts, TEI_URL, 10, tmp_path / "c.npy")
    with pytest.raises(ValueError, match="returned 3 embeddings for 4"):
        latency.pipeline_embeddings(texts, TEI_URL, 4, tmp_path / "c.npy")


def test_rerank_records_the_model_tei_serves(monkeypatch, capsys):
    monkeypatch.setattr(latency, "tei_model_id", lambda url: "intfloat/e5-small-v2")
    assert latency.record_model(TEI_URL) == "intfloat/e5-small-v2"
    monkeypatch.setattr(latency, "tei_model_id", lambda url: None)
    assert latency.record_model(TEI_URL) == latency.MODEL_ID
    assert "cannot read" in capsys.readouterr().err
