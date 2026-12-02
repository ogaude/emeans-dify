"""Test doubles: deterministic embedder and in-process sidecar / TEI / OpenAI-compatible servers."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from array import array

import httpx

BUCKETS = 64


def fake_embed(text: str) -> list[float]:
    """Hash character trigrams of the normalised text into 64 buckets, L2-normalised."""
    norm = re.sub(r"[^a-z0-9 ]", "", text.lower())
    padded = f"  {norm}  "
    vec = [0.0] * BUCKETS
    for i in range(len(padded) - 2):
        h = hashlib.blake2b(padded[i : i + 3].encode(), digest_size=4).digest()
        vec[int.from_bytes(h, "little") % BUCKETS] += 1.0
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


def decode_wire(vectors: dict) -> list[list[float]]:
    n, d = vectors["shape"]
    buf = array("f")
    buf.frombytes(base64.b64decode(vectors["data"]))
    assert len(buf) == n * d
    return [list(buf[i * d : (i + 1) * d]) for i in range(n)]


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
    fill_used = None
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
        fill = body.get("fill", "relevance")
        if fill == "round_robin":
            queues = [
                [i for i in order if labels[i] == c and i not in leaders] for c in range(k_used)
            ]
            queues = [q for q in queues if q]
            while len(chosen) < top_n and any(queues):
                for q in queues:
                    if q and len(chosen) < top_n:
                        chosen.append(q.pop(0))
        chosen += [i for i in order if i not in chosen][: top_n - len(chosen)]
        fill_used = fill
    return {
        "selected": chosen,
        "relevance": [relevance[i] for i in chosen],
        "meta": {
            "method_used": method_used,
            "relevance_source": source,
            "k_used": k_used,
            "fill_used": fill_used,
        },
    }


def _fail_response(fail) -> httpx.Response | None:
    """`fail` is an HTTP status (int) or an exception class to raise."""
    if fail is None:
        return None
    if isinstance(fail, int):
        return httpx.Response(fail, json={"error": "fail"})
    raise fail("simulated failure")


def make_sidecar_handler(api_key: str = "k", requests: list | None = None):
    """Sidecar emulation: /health and /diversify, bearer enforced, requests recorded."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        if requests is not None:
            requests.append((request.url.path, body, dict(request.headers)))
        if request.headers.get("authorization") != f"Bearer {api_key}":
            return httpx.Response(
                401, json={"error": {"code": "unauthorized", "message": "bad key"}}
            )
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"status": "ok", "service": "emeans-server", "backend": "cpu"}
            )
        if request.url.path == "/diversify":
            assert "texts" not in body and "query_text" not in body, "text must stay in Dify"
            return httpx.Response(200, json=fake_diversify(body))
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "no"}})

    return handler


def make_tei_embed_handler(requests: list | None = None, fail=None):
    """TEI emulation: POST /embed {"inputs": [...]} -> list of vectors."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        if requests is not None:
            requests.append((request.url.path, body, dict(request.headers)))
        if request.method != "POST" or request.url.path != "/embed":
            return httpx.Response(404, json={"error": "not found"})
        failed = _fail_response(fail)
        if failed is not None:
            return failed
        inputs = body["inputs"]
        inputs = [inputs] if isinstance(inputs, str) else inputs
        return httpx.Response(200, json=[fake_embed(t) for t in inputs])

    return handler


def make_openai_embed_handler(
    requests: list | None = None, api_key: str | None = None, shuffle: bool = False, fail=None
):
    """OpenAI-compatible emulation: POST <base>/embeddings -> data[].index (maybe shuffled)."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        if requests is not None:
            requests.append((request.url.path, body, dict(request.headers)))
        if request.method != "POST" or not request.url.path.endswith("/embeddings"):
            return httpx.Response(404, json={"error": "not found"})
        if api_key is not None and request.headers.get("authorization") != f"Bearer {api_key}":
            return httpx.Response(401, json={"error": {"message": "bad key"}})
        failed = _fail_response(fail)
        if failed is not None:
            return failed
        inputs = body["input"]
        inputs = [inputs] if isinstance(inputs, str) else inputs
        data = [
            {"object": "embedding", "index": i, "embedding": fake_embed(t)}
            for i, t in enumerate(inputs)
        ]
        if shuffle:
            data.reverse()
        return httpx.Response(
            200, json={"object": "list", "data": data, "model": body.get("model", "m")}
        )

    return handler


def make_dispatch_transport(handlers: dict) -> httpx.MockTransport:
    """Route each request to the handler registered for its host; unknown host -> 404."""

    def route(request: httpx.Request) -> httpx.Response:
        handler = handlers.get(request.url.host)
        if handler is None:
            return httpx.Response(404, json={"error": "unknown host"})
        return handler(request)

    return httpx.MockTransport(route)


def _rerank_scores(query: str, texts: list[str], scores: list[float] | None) -> list[float]:
    if scores is not None:
        return list(scores)
    q = fake_embed(query)
    return [sum(x * y for x, y in zip(q, fake_embed(t))) for t in texts]


def make_cohere_rerank_handler(
    requests: list | None = None, scores: list[float] | None = None, fail=None, api_key=None
):
    """Cohere/Jina-style emulation: POST <base>/rerank -> results[] in score order."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        if requests is not None:
            requests.append((request.url.path, body, dict(request.headers)))
        if request.method != "POST" or not request.url.path.endswith("/rerank"):
            return httpx.Response(404, json={"error": "not found"})
        if api_key is not None and request.headers.get("authorization") != f"Bearer {api_key}":
            return httpx.Response(401, json={"error": "bad key"})
        failed = _fail_response(fail)
        if failed is not None:
            return failed
        sc = _rerank_scores(body["query"], body["documents"], scores)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
        return httpx.Response(
            200,
            json={"results": [{"index": i, "relevance_score": sc[i]} for i in order]},
        )

    return handler


def make_tei_rerank_handler(
    requests: list | None = None, scores: list[float] | None = None, fail=None, api_key=None
):
    """TEI emulation: POST /rerank -> [{index, score}] in score order."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        if requests is not None:
            requests.append((request.url.path, body, dict(request.headers)))
        if request.method != "POST" or request.url.path != "/rerank":
            return httpx.Response(404, json={"error": "not found"})
        if api_key is not None and request.headers.get("authorization") != f"Bearer {api_key}":
            return httpx.Response(401, json={"error": "bad key"})
        failed = _fail_response(fail)
        if failed is not None:
            return failed
        sc = _rerank_scores(body["query"], body["texts"], scores)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
        return httpx.Response(200, json=[{"index": i, "score": sc[i]} for i in order])

    return handler
