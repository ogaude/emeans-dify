"""Embedding endpoint clients (OpenAI-compatible /embeddings and TEI /embed).

Error messages are fixed templates with the origin only: never bodies, keys or credentials.
"""

from __future__ import annotations

import math
from typing import Any, Self

import httpx

from .client import parse_base_url

EMBED_BATCH = 32
_PREFIX = "embedding endpoint:"
# Largest finite float32. The sidecar wire is float32, so a larger finite double would pack as inf.
_F32_MAX = 3.4028234663852886e38


class EndpointError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class EndpointTimeoutError(EndpointError):
    pass


class EndpointConnectionError(EndpointError):
    pass


class EndpointHTTPError(EndpointError):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


class EndpointResponseError(EndpointError):
    pass


_STATUS_HINTS = {
    401: "key rejected",
    403: "forbidden",
    404: "not found, check the URL and protocol",
    413: "batch too large",
    422: "request rejected",
    429: "rate limited",
}


def _timeout(seconds: float) -> httpx.Timeout:
    return httpx.Timeout(seconds, connect=min(5.0, seconds))


def http_json(
    client: httpx.Client,
    origin: str,
    method: str,
    path: str,
    payload: Any,
    *,
    label: str = _PREFIX,
    timeout: float | None = None,
) -> Any:
    """Send one JSON request and map every failure to a sanitised Endpoint* error.

    `timeout` overrides the client's default for this call only (deadline-capped callers).
    """
    kw: dict[str, Any] = {} if timeout is None else {"timeout": _timeout(timeout)}
    try:
        resp = client.request(method, path, json=payload, **kw)
    except httpx.TimeoutException:
        raise EndpointTimeoutError(f"{label} timed out contacting {origin}") from None
    except httpx.HTTPError:
        raise EndpointConnectionError(f"{label} cannot connect to {origin}") from None
    status = resp.status_code
    if 300 <= status < 400:
        raise EndpointError(f"{label} redirect refused (HTTP {status}); enter the final URL")
    if status == 403 and (
        "squid" in resp.headers.get("server", "").lower() or "x-squid-error" in resp.headers
    ):
        raise EndpointHTTPError(
            f"{label} blocked by a proxy; add the host to NO_PROXY", status=status
        )
    if status >= 400:
        hint = _STATUS_HINTS.get(status, "error")
        raise EndpointHTTPError(f"{label} HTTP {status} ({hint})", status=status)
    try:
        return resp.json()
    except ValueError:
        raise EndpointResponseError(f"{label} unexpected response shape") from None


def make_http_client(
    base: str, timeout: float, api_key: str | None, transport: httpx.BaseTransport | None
) -> httpx.Client:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return httpx.Client(
        base_url=base,
        headers=headers,
        timeout=_timeout(timeout),
        follow_redirects=False,
        trust_env=True,
        transport=transport,
    )


def _validate_vectors(raw: Any, expected: int) -> list[list[float]]:
    bad = EndpointResponseError(f"{_PREFIX} unexpected response shape")
    if not isinstance(raw, list) or len(raw) != expected:
        raise bad
    out: list[list[float]] = []
    for row in raw:
        if not isinstance(row, list) or not row:
            raise bad
        vec: list[float] = []
        for v in row:
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or abs(v) > _F32_MAX
            ):
                raise bad
            vec.append(float(v))
        if out and len(vec) != len(out[0]):
            raise bad
        out.append(vec)
    return out


class _Closable:
    _client: httpx.Client

    def close(self) -> None:
        """Release the connection pool; safe to call more than once."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class EmbeddingClient(_Closable):
    def __init__(
        self,
        protocol: str,
        base_url: str,
        model: str | None,
        api_key: str | None,
        *,
        timeout: float,
        transport: httpx.BaseTransport | None = None,
    ):
        base, self._origin, _ = parse_base_url(
            base_url, what="embedding URL", example="http://tei:80", error_cls=EndpointError
        )
        self._protocol = protocol
        self._model = model
        self._client = make_http_client(base, timeout, api_key, transport)

    def _embed_batch(self, batch: list[str], timeout: float | None = None) -> list[list[float]]:
        if self._protocol == "tei":
            data = http_json(
                self._client,
                self._origin,
                "POST",
                "/embed",
                {"inputs": batch, "normalize": True, "truncate": True},
                timeout=timeout,
            )
            return _validate_vectors(data, len(batch))
        data = http_json(
            self._client,
            self._origin,
            "POST",
            "/embeddings",
            {"model": self._model, "input": batch, "encoding_format": "float"},
            timeout=timeout,
        )
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise EndpointResponseError(f"{_PREFIX} unexpected response shape")
        idx = [i.get("index") for i in items]
        # Every input must come back exactly once: indices are a permutation of range(batch).
        # Anything else (duplicates, gaps, out of range, bools) would mis-assign vectors to chunks.
        if any(isinstance(v, bool) or not isinstance(v, int) for v in idx) or sorted(idx) != list(
            range(len(batch))
        ):
            raise EndpointResponseError(f"{_PREFIX} unexpected response shape")
        items = sorted(items, key=lambda i: i["index"])
        return _validate_vectors([i.get("embedding") for i in items], len(batch))

    def embed(self, texts: list[str], *, timeout: float | None = None) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            vectors = self._embed_batch(texts[start : start + EMBED_BATCH], timeout)
            if out and len(vectors[0]) != len(out[0]):
                raise EndpointResponseError(f"{_PREFIX} unexpected response shape")
            out.extend(vectors)
        return out


_UPSTREAM_PREFIX = "upstream rerank endpoint:"


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


class UpstreamReranker(_Closable):
    """Optional upstream reranker: Cohere/Jina-style `/rerank` or TEI `/rerank`."""

    def __init__(
        self,
        protocol: str,
        base_url: str,
        model: str | None,
        api_key: str | None,
        *,
        timeout: float,
        transport: httpx.BaseTransport | None = None,
    ):
        base, self._origin, _ = parse_base_url(
            base_url,
            what="upstream rerank URL",
            example="http://tei-rerank:80",
            error_cls=EndpointError,
        )
        self._protocol = protocol
        self._model = model
        self._client = make_http_client(base, timeout, api_key, transport)

    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        """Return (index, score) for every text, sorted by score descending."""
        bad = EndpointResponseError(f"{_UPSTREAM_PREFIX} unexpected response shape")
        if self._protocol == "tei":
            payload = {
                "query": query,
                "texts": texts,
                "return_text": False,
                "raw_scores": False,
                "truncate": True,
            }
            data = http_json(
                self._client, self._origin, "POST", "/rerank", payload, label=_UPSTREAM_PREFIX
            )
            rows, idx_key, score_key = data, "index", "score"
        else:
            payload = {
                "model": self._model,
                "query": query,
                "documents": texts,
                "top_n": len(texts),
                "return_documents": False,
            }
            data = http_json(
                self._client, self._origin, "POST", "/rerank", payload, label=_UPSTREAM_PREFIX
            )
            rows = data.get("results") if isinstance(data, dict) else None
            idx_key, score_key = "index", "relevance_score"
        if not isinstance(rows, list):
            raise bad
        out: list[tuple[int, float]] = []
        seen: set[int] = set()
        for row in rows:
            if not isinstance(row, dict):
                raise bad
            idx, score = row.get(idx_key), row.get(score_key)
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < len(texts):
                raise bad
            if idx in seen or not _finite_number(score):
                raise bad
            seen.add(idx)
            out.append((idx, float(score)))
        out.sort(key=lambda p: (-p[1], p[0]))
        return out
