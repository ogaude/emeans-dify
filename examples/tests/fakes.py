"""Mock Dify Dataset API, embedding endpoints and sidecar behind one httpx.MockTransport."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

DATASET_KEY = "dataset-key-SECRET-111"
EMBED_KEY = "embed-key-SECRET-222"
SIDECAR_KEY = "sidecar-key-SECRET-333"
ALL_KEYS = (DATASET_KEY, EMBED_KEY, SIDECAR_KEY)

DIFY_URL = "http://dify.test/v1"
EMBED_URL = "http://embed.test:8080"
SIDECAR_URL = "http://sidecar.test:8000"

DATASET_ID = str(uuid.UUID(int=999))


def uid(n: int) -> str:
    return str(uuid.UUID(int=n))


def fake_embed(text: str) -> list[float]:
    """Deterministic vector; text sharing the part before `~` gets the identical vector."""
    key = text.split("~")[0].strip()
    digest = hashlib.sha256(key.encode()).digest()
    return [b - 127.5 for b in digest[:8]]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb)


@dataclass
class World:
    """docs: list of dicts (id, name, created_at, position, indexing_status, enabled, ...)."""

    docs: list[dict] = field(default_factory=list)
    segments: dict[str, list[dict]] = field(default_factory=dict)
    page_cap: int = 100
    protocol: str = "openai"
    max_vectors: int = 50_000
    max_body_bytes: int = 256 * 1024 * 1024
    segment_status: Callable[[str], int] | None = None
    embed_status: int = 200
    log: list[tuple[str, str, str]] = field(default_factory=list)
    bodies: list[tuple[str, dict]] = field(default_factory=list)
    embedded: list[str] = field(default_factory=list)
    sidecar_calls: int = 0
    repeat_rows: bool = False
    dedup_fallback: str | None = None

    def add_doc(self, n: int, name: str, created_at: int, texts: list, **over: object) -> str:
        doc_id = uid(n)
        doc = {
            "id": doc_id,
            "name": name,
            "created_at": created_at,
            "position": n,
            "indexing_status": "completed",
            "enabled": True,
            "archived": False,
            "doc_form": "text_model",
        }
        doc.update(over)
        self.docs.append(doc)
        segs = []
        for i, t in enumerate(texts):
            text, extra = (t, {}) if isinstance(t, str) else t
            seg = {
                "id": uid(n * 1000 + i + 1),
                "position": i + 1,
                "content": text,
                "answer": None,
                "enabled": True,
                "status": "completed",
            }
            seg.update(extra)
            segs.append(seg)
        self.segments[doc_id] = segs
        return doc_id

    # --- handlers -------------------------------------------------------------------------

    def _page(self, items: list[dict], request: httpx.Request) -> httpx.Response:
        q = request.url.params
        page = int(q.get("page", "1"))
        limit = min(int(q.get("limit", "20")), 100, self.page_cap)
        start = (page - 1) * limit
        if self.repeat_rows and page > 1:
            start -= 1  # the list shifted by one row between pages
        chunk = items[start : page * limit]
        return httpx.Response(
            200,
            json={
                "data": chunk,
                "has_more": page * limit < len(items),
                "limit": limit,
                "page": page,
                "total": len(items),
            },
        )

    def _dify(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != f"Bearer {DATASET_KEY}":
            return httpx.Response(401, json={"message": "bad key"})
        path = request.url.path
        m = re.fullmatch(r"/v1/datasets/([^/]+)/documents", path)
        if m and request.method == "GET":
            newest_first = sorted(self.docs, key=lambda d: (d["created_at"], d["position"]))
            return self._page(newest_first[::-1], request)
        m = re.fullmatch(r"/v1/datasets/([^/]+)/documents/([^/]+)/segments", path)
        if m and request.method == "GET":
            return self._page(self.segments[m.group(2)], request)
        m = re.fullmatch(r"/v1/datasets/([^/]+)/documents/([^/]+)/segments/([^/]+)", path)
        if m and request.method == "POST":
            if self.segment_status is not None:
                status = self.segment_status(m.group(3))
                if status != 200:
                    return httpx.Response(status, json={"message": "nope"})
            return httpx.Response(200, json={"data": {"id": m.group(3), "enabled": False}})
        return httpx.Response(404, json={})

    def _embed(self, request: httpx.Request) -> httpx.Response:
        if self.embed_status != 200:
            return httpx.Response(self.embed_status, json={"error": "x"})
        body = json.loads(request.content)
        if request.url.path == "/embed":
            texts = body["inputs"]
            self.embedded.extend(texts)
            return httpx.Response(200, json=[fake_embed(t) for t in texts])
        if request.url.path == "/embeddings":
            texts = body["input"]
            self.embedded.extend(texts)
            data = [{"index": i, "embedding": fake_embed(t)} for i, t in enumerate(texts)]
            return httpx.Response(200, json={"data": data[::-1]})
        return httpx.Response(404, json={})

    def _sidecar(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != f"Bearer {SIDECAR_KEY}":
            return httpx.Response(401, json={})
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "backend": "cpu",
                    "engines": {"faiss": "1.16.0"},
                    "limits": {
                        "max_vectors": self.max_vectors,
                        "max_dim": 8192,
                        "max_body_bytes": self.max_body_bytes,
                    },
                },
            )
        if request.url.path == "/dedup":
            self.sidecar_calls += 1
            body = json.loads(request.content)
            n, d = body["vectors"]["shape"]
            raw = base64.b64decode(body["vectors"]["data"])
            flat = struct.unpack(f"<{n * d}f", raw)
            rows = [list(flat[i * d : (i + 1) * d]) for i in range(n)]
            kept: list[int] = []
            dropped = []
            for i, row in enumerate(rows):
                hit = next(
                    (
                        (k, _cosine(row, rows[k]))
                        for k in kept
                        if _cosine(row, rows[k]) >= body["threshold"]
                    ),
                    None,
                )
                if hit is None:
                    kept.append(i)
                else:
                    dropped.append({"index": i, "kept_index": hit[0], "similarity": hit[1]})
            self.bodies.append(("dedup", body))
            return httpx.Response(
                200,
                json={
                    "kept": kept,
                    "dropped": dropped,
                    "stats": {"n": n},
                    "meta": {
                        "backend": "cpu",
                        "method": "exact" if self.dedup_fallback else body["method"],
                        "fallback_reason": self.dedup_fallback,
                        "versions": {"faiss": "1.16.0"},
                    },
                },
            )
        return httpx.Response(404, json={})

    def handler(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        self.log.append((request.method, host, request.url.path))
        if host == "dify.test":
            return self._dify(request)
        if host == "embed.test":
            return self._embed(request)
        if host == "sidecar.test":
            return self._sidecar(request)
        return httpx.Response(404)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def posts_to_segments(self) -> list[tuple[str, str, str]]:
        return [e for e in self.log if e[0] == "POST" and "/segments/" in e[2]]
