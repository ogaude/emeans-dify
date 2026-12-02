"""Test doubles: deterministic embedder, leader-rule mock sidecar, stub Dify session."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from array import array
from types import SimpleNamespace

import httpx

BUCKETS = 64


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Hash character trigrams of the normalised text into 64 buckets, L2-normalised."""
    out = []
    for text in texts:
        norm = re.sub(r"[^a-z0-9 ]", "", text.lower())
        padded = f"  {norm}  "
        vec = [0.0] * BUCKETS
        for i in range(len(padded) - 2):
            h = hashlib.blake2b(padded[i : i + 3].encode(), digest_size=4).digest()
            vec[int.from_bytes(h, "little") % BUCKETS] += 1.0
        n = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / n for v in vec])
    return out


def decode_wire(vectors: dict) -> list[list[float]]:
    n, d = vectors["shape"]
    buf = array("f")
    buf.frombytes(base64.b64decode(vectors["data"]))
    assert len(buf) == n * d
    return [list(buf[i * d : (i + 1) * d]) for i in range(n)]


def leader_dedup(rows: list[list[float]], threshold: float, method: str = "auto") -> dict:
    """Naive leader rule over unit rows (pure Python)."""
    kept: list[int] = []
    dropped = []
    for j, row in enumerate(rows):
        n = math.sqrt(sum(v * v for v in row)) or 1.0
        best, best_sim = -1, -2.0
        for k in kept:
            kr = rows[k]
            kn = math.sqrt(sum(v * v for v in kr)) or 1.0
            sim = sum(a * b for a, b in zip(row, kr)) / (n * kn)
            if sim > best_sim:
                best, best_sim = k, sim
        if best >= 0 and best_sim >= threshold - 1e-6:
            dropped.append({"index": j, "kept_index": best, "similarity": best_sim})
        else:
            kept.append(j)
    meta = {
        "backend": "cpu",
        "method": "hybrid" if method == "hybrid" else "exact",
        "method_requested": method,
    }
    if method == "auto":
        meta["auto_reason"] = "cpu_backend"
    return {
        "kept": kept,
        "dropped": dropped,
        "groups": [],
        "stats": {"n": len(rows), "n_kept": len(kept), "threshold": threshold},
        "meta": meta,
    }


def fake_cluster(rows: list[list[float]], k: int | None, target: int | None) -> dict:
    """Naive spherical grouping: farthest-first seeds, nearest seed by dot product."""
    n = len(rows)
    assert (k is None) != (target is None), "exactly one of k / target_cluster_size"
    k_eff = k if k is not None else math.ceil(n / target)
    k_eff = max(1, min(n, k_eff))

    def unit(row):
        norm = math.sqrt(sum(v * v for v in row)) or 1.0
        return [v / norm for v in row]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    u = [unit(r) for r in rows]
    seeds = [0]
    while len(seeds) < k_eff:
        far = min(
            (i for i in range(n) if i not in seeds),
            key=lambda i: (max(dot(u[i], u[s]) for s in seeds), i),
        )
        seeds.append(far)
    labels, sims = [], []
    for row in u:
        best = max(range(len(seeds)), key=lambda c: (dot(row, u[seeds[c]]), -c))
        labels.append(best)
        sims.append(dot(row, u[seeds[best]]))
    sizes = [labels.count(c) for c in range(k_eff)]
    trained = k_eff < n
    return {
        "k": k_eff,
        "k_requested": k,
        "target_cluster_size": target,
        "labels": labels,
        "similarities": sims,
        "sizes": sizes,
        "centroids": {},
        "meta": {
            "backend": "cpu",
            "engine": "faiss.contrib.e_means.NumpyEmeans" if trained else "none",
            "trained": trained,
        },
    }


def fake_diversify(body: dict) -> dict:
    """Naive /diversify: relevance = scores or cosine; cluster mode takes one leader per group."""
    q = decode_wire(body["query"])[0]
    rows = decode_wire(body["vectors"])
    n = len(rows)

    def unit(row):
        norm = math.sqrt(sum(v * v for v in row)) or 1.0
        return [v / norm for v in row]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    qu = unit(q)
    us = [unit(r) for r in rows]
    if body.get("scores") is not None:
        relevance = list(body["scores"])
        source = "provided"
    else:
        relevance = [dot(u, qu) for u in us]
        source = "cosine"
    top_n = body.get("top_n")
    order = sorted(range(n), key=lambda i: (-relevance[i], i))
    method_used = "all" if (not top_n or top_n >= n) else body["method"]
    k_used = None
    if method_used == "all":
        chosen = order
    elif method_used == "mmr":
        lam = body["lambda"]
        chosen = [order[0]]
        while len(chosen) < top_n:
            rest = [i for i in order if i not in chosen]
            chosen.append(
                max(
                    rest,
                    key=lambda i: (
                        lam * relevance[i] - (1 - lam) * max(dot(us[i], us[c]) for c in chosen),
                        -i,
                    ),
                )
            )
    else:
        k_used = body.get("k") or top_n
        labels = fake_cluster(rows, k_used, None)["labels"]
        leaders = []
        for c in range(max(labels) + 1):
            members = [i for i in order if labels[i] == c]
            if members:
                leaders.append(members[0])
        leaders.sort(key=lambda i: (-relevance[i], i))
        chosen = leaders[:top_n]
        chosen += [i for i in order if i not in chosen][: top_n - len(chosen)]
    return {
        "selected": chosen,
        "relevance": [relevance[i] for i in chosen],
        "meta": {"method_used": method_used, "relevance_source": source, "k_used": k_used},
    }


def make_sidecar_handler(api_key: str = "k", requests: list | None = None):
    """httpx handler emulating the sidecar /health and /dedup with the leader rule."""

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        if request.headers.get("authorization") != f"Bearer {api_key}":
            return httpx.Response(
                401, json={"error": {"code": "unauthorized", "message": "bad key"}}
            )
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"status": "ok", "service": "emeans-server", "backend": "cpu"}
            )
        if request.url.path == "/dedup":
            body = json.loads(request.content)
            assert "texts" not in body, "chunk text must never reach the sidecar"
            rows = decode_wire(body["vectors"])
            return httpx.Response(
                200, json=leader_dedup(rows, body["threshold"], body.get("method", "auto"))
            )
        if request.url.path == "/cluster":
            body = json.loads(request.content)
            assert "texts" not in body, "chunk text must never reach the sidecar"
            rows = decode_wire(body["vectors"])
            out = fake_cluster(rows, body.get("k"), body.get("target_cluster_size"))
            out["meta"]["unused_threshold"] = body.get("unused_threshold", 0.1)
            return httpx.Response(200, json=out)
        if request.url.path == "/diversify":
            body = json.loads(request.content)
            assert "texts" not in body and "query_text" not in body, "text must stay in Dify"
            return httpx.Response(200, json=fake_diversify(body))
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "no"}})

    return handler


def make_mock_transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


class StubSession:
    """Records reverse-invocation calls; returns embeddings from `embed`."""

    def __init__(self, embed=fake_embed):
        self.calls: list[dict] = []
        self._embed = embed
        self.rerank_calls: list[dict] = []
        self.rerank_scorer = lambda i: 1.0 / (1 + i)
        self.rerank_keep = None  # optional set of indices to return (simulates dropped docs)
        self.rerank_error: Exception | None = None
        self.model = SimpleNamespace(
            text_embedding=SimpleNamespace(invoke=self._invoke),
            rerank=SimpleNamespace(invoke=self._rerank),
        )

    def _rerank(self, model_config, docs, query, **kwargs):
        self.rerank_calls.append({"model_config": model_config, "docs": list(docs), "query": query})
        if self.rerank_error:
            raise self.rerank_error
        keep = range(len(docs)) if self.rerank_keep is None else sorted(self.rerank_keep)
        return SimpleNamespace(
            model="r",
            docs=[
                SimpleNamespace(index=i, text=docs[i], score=self.rerank_scorer(i)) for i in keep
            ],
        )

    def _invoke(self, model_config, texts, input_type=None, **kwargs):
        self.calls.append(
            {"model_config": model_config, "texts": list(texts), "input_type": input_type}
        )
        return SimpleNamespace(embeddings=self._embed(list(texts)))


def make_stub_session(embed=fake_embed) -> StubSession:
    return StubSession(embed)
