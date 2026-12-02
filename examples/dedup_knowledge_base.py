# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28.1"]
# ///
"""Find duplicate chunks across a whole Dify knowledge base with the emeans-dify sidecar.

The pipeline tools only see one document at a time. This script walks every document of a
knowledge base through the Dify Dataset API (service API, bearer dataset key), re-embeds the
chunk text with the knowledge base's own embedding model (OpenAI-compatible `/embeddings` or
TEI `/embed`), asks the sidecar's `/dedup` which chunks are near duplicates, and writes a JSON
report. The default run is a dry run: nothing in Dify changes.

The oldest copy is kept. The Dataset API lists documents newest first, so documents are re-sorted
by `created_at` ascending and segments by `position`; later uploads are the ones reported.

Applying is a separate, explicit step driven only by a reviewed report. It disables the listed
segments by posting `{"segment": {"enabled": false}}` to
`POST /datasets/{dataset}/documents/{document}/segments/{segment}`. That body is the
`SegmentUpdatePayload` envelope (`segment.py` in `api/controllers/service_api/dataset`, class
`SegmentUpdatePayload`, `segment: SegmentUpdateArgs`) and `enabled: bool | None` comes from
`SegmentUpdateArgs` (`api/services/knowledge/entities/segments.py`). Segments are only ever
disabled, never deleted, so a mistake is undone by posting `enabled: true` to the same URL.

Before the first disable, apply re-reads the knowledge base and refuses (exit 4) when a kept copy
named by the report is gone, disabled or no longer indexed, so the duplicates are never disabled
after their only enabled copy.

Exit codes: 0 ok, 2 usage/config/HTTP error, 3 above the sidecar limits, 4 report refused.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import sys
import time
from array import array
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

EMBED_BATCH = 32
PAGE_LIMIT = 100
PAGE_CAP = 10_000
RETRIES = 3
PREVIEW_CHARS = 80
# Largest finite float32; the sidecar wire is float32.
_F32_MAX = 3.4028234663852886e38
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_STATUS_HINTS = {
    401: "key rejected",
    403: "forbidden",
    404: "not found, check the URL and ids",
    413: "request too large",
    422: "request rejected",
    429: "rate limited",
}

EXIT_OK = 0
EXIT_ERROR = 2
EXIT_LIMIT = 3
EXIT_REPORT = 4


class ScriptError(Exception):
    """A failure whose message is already safe to print (origins only, never keys)."""

    def __init__(self, message: str, *, status: int | None = None, code: int = EXIT_ERROR):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


@dataclass
class Seg:
    document_id: str
    document_name: str
    segment_id: str
    position: int
    text: str


# --- URLs and HTTP ----------------------------------------------------------------------------


def parse_url(raw: str, what: str) -> tuple[str, str]:
    """Return (base_url, origin). Only http/https, no credentials in the URL."""
    parts = urlsplit(raw.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ScriptError(f"{what} must be an http:// or https:// URL")
    if parts.username or parts.password:
        raise ScriptError(f"{what} must not contain credentials; use the key variable instead")
    try:
        port = parts.port
    except ValueError:
        raise ScriptError(f"{what} has an invalid port") from None
    host = parts.hostname if ":" not in parts.hostname else f"[{parts.hostname}]"
    origin = f"{parts.scheme}://{host}" + (f":{port}" if port else "")
    base = origin + parts.path.rstrip("/")
    return base, origin


def make_client(
    base: str, key: str | None, timeout: float, transport: httpx.BaseTransport | None
) -> httpx.Client:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return httpx.Client(
        base_url=base,
        headers=headers,
        timeout=httpx.Timeout(timeout, connect=min(5.0, timeout)),
        follow_redirects=False,
        trust_env=True,
        transport=transport,
    )


def request_json(
    client: httpx.Client,
    origin: str,
    label: str,
    method: str,
    path: str,
    *,
    payload: Any = None,
    params: dict[str, Any] | None = None,
) -> Any:
    """One JSON request; every failure becomes a ScriptError naming only the origin."""
    try:
        resp = client.request(method, path, json=payload, params=params)
    except httpx.TimeoutException:
        raise ScriptError(f"{label}: timed out contacting {origin}") from None
    except httpx.HTTPError:
        raise ScriptError(f"{label}: cannot connect to {origin}") from None
    status = resp.status_code
    if 300 <= status < 400:
        raise ScriptError(f"{label}: redirect refused (HTTP {status}); enter the final URL")
    if status >= 400:
        hint = _STATUS_HINTS.get(status, "error")
        raise ScriptError(f"{label}: HTTP {status} ({hint}) from {origin}", status=status)
    try:
        return resp.json()
    except ValueError:
        raise ScriptError(f"{label}: unexpected response shape from {origin}") from None


def request_retry(
    client: httpx.Client,
    origin: str,
    label: str,
    method: str,
    path: str,
    *,
    payload: Any = None,
    params: dict[str, Any] | None = None,
    sleep: float = 1.0,
) -> Any:
    """Like request_json but retries 429/5xx up to RETRIES times with exponential backoff."""
    for attempt in range(RETRIES + 1):
        try:
            return request_json(client, origin, label, method, path, payload=payload, params=params)
        except ScriptError as exc:
            retryable = exc.status is not None and (exc.status == 429 or exc.status >= 500)
            if not retryable or attempt == RETRIES:
                raise
            time.sleep(sleep * (2**attempt))
    raise AssertionError("unreachable")


# --- Dify Dataset API -------------------------------------------------------------------------


def _paged(
    client: httpx.Client, origin: str, path: str, label: str, sleep: float
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page in range(1, PAGE_CAP + 1):
        body = request_retry(
            client,
            origin,
            label,
            "GET",
            path,
            params={"page": page, "limit": PAGE_LIMIT},
            sleep=sleep,
        )
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list):
            raise ScriptError(f"{label}: unexpected response shape from {origin}")
        for row in data:
            if not isinstance(row, dict):
                continue
            row_id = row.get("id")
            if isinstance(row_id, str) and row_id:
                # Offset paging can repeat a row when the list shifts mid-scan; first wins.
                if row_id in seen:
                    continue
                seen.add(row_id)
            out.append(row)
        if not body.get("has_more"):
            return out
    raise ScriptError(f"{label}: more than {PAGE_CAP} pages, refusing to continue")


def list_documents(
    client: httpx.Client, dataset_id: str, *, origin: str = "dify", sleep: float = 1.0
) -> list[dict[str, Any]]:
    return _paged(client, origin, f"/datasets/{dataset_id}/documents", "dify API", sleep)


def list_segments(
    client: httpx.Client,
    dataset_id: str,
    document_id: str,
    *,
    origin: str = "dify",
    sleep: float = 1.0,
) -> list[dict[str, Any]]:
    path = f"/datasets/{dataset_id}/documents/{document_id}/segments"
    return _paged(client, origin, path, "dify API", sleep)


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def collect_segments(
    client: httpx.Client, dataset_id: str, *, origin: str = "dify", sleep: float = 1.0
) -> tuple[list[Seg], dict[str, Any]]:
    """Return comparable segments, oldest document first, plus counts and the doc forms seen."""
    docs = list_documents(client, dataset_id, origin=origin, sleep=sleep)
    docs.sort(key=lambda d: (d.get("created_at") or 0, d.get("position") or 0, str(d.get("id"))))
    info: dict[str, Any] = {
        "documents": len(docs),
        "skipped_disabled": 0,
        "skipped_not_completed": 0,
        "skipped_empty": 0,
        "doc_forms": set(),
    }
    segs: list[Seg] = []
    seen_segments: set[str] = set()
    for doc in docs:
        form = doc.get("doc_form")
        if form:
            info["doc_forms"].add(form)
        if doc.get("enabled") is False or doc.get("archived"):
            info["skipped_disabled"] += 1
            continue
        if doc.get("indexing_status") != "completed":
            info["skipped_not_completed"] += 1
            continue
        rows = list_segments(client, dataset_id, str(doc["id"]), origin=origin, sleep=sleep)
        rows.sort(key=lambda s: s.get("position") or 0)
        for row in rows:
            if str(row["id"]) in seen_segments:
                continue
            seen_segments.add(str(row["id"]))
            if row.get("enabled") is False:
                info["skipped_disabled"] += 1
                continue
            if row.get("status") != "completed":
                info["skipped_not_completed"] += 1
                continue
            text = str(row.get("content") or "")
            answer = row.get("answer")
            if answer:
                text = f"{text}\n{answer}"
            if not normalize_text(text):
                info["skipped_empty"] += 1
                continue
            segs.append(
                Seg(
                    document_id=str(doc["id"]),
                    document_name=str(doc.get("name") or ""),
                    segment_id=str(row["id"]),
                    position=int(row.get("position") or 0),
                    text=text,
                )
            )
    info["doc_forms"] = sorted(info["doc_forms"])
    return segs, info


# --- Embedding --------------------------------------------------------------------------------


def _bad_shape(origin: str) -> ScriptError:
    return ScriptError(f"embedding endpoint: unexpected response shape from {origin}")


def _validate_vectors(raw: Any, expected: int, origin: str) -> list[list[float]]:
    if not isinstance(raw, list) or len(raw) != expected:
        raise _bad_shape(origin)
    out: list[list[float]] = []
    for row in raw:
        if not isinstance(row, list) or not row:
            raise _bad_shape(origin)
        vec: list[float] = []
        for v in row:
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or abs(v) > _F32_MAX
            ):
                raise _bad_shape(origin)
            vec.append(float(v))
        if out and len(vec) != len(out[0]):
            raise _bad_shape(origin)
        out.append(vec)
    return out


def _embed_batch(
    client: httpx.Client,
    protocol: str,
    model: str | None,
    batch: list[str],
    origin: str,
    sleep: float = 1.0,
) -> list[list[float]]:
    # Embedding is idempotent, so 429 (queue full) and 5xx are retried like the Dify calls.
    label = "embedding endpoint"
    if protocol == "tei":
        data = request_retry(
            client,
            origin,
            label,
            "POST",
            "/embed",
            payload={"inputs": batch, "normalize": True, "truncate": True},
            sleep=sleep,
        )
        return _validate_vectors(data, len(batch), origin)
    data = request_retry(
        client,
        origin,
        label,
        "POST",
        "/embeddings",
        payload={"model": model, "input": batch, "encoding_format": "float"},
        sleep=sleep,
    )
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise _bad_shape(origin)
    idx = [i.get("index") for i in items]
    if any(isinstance(v, bool) or not isinstance(v, int) for v in idx) or sorted(idx) != list(
        range(len(batch))
    ):
        raise _bad_shape(origin)
    items = sorted(items, key=lambda i: i["index"])
    return _validate_vectors([i.get("embedding") for i in items], len(batch), origin)


def _unit(row: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in row))
    return row if norm == 0 else [v / norm for v in row]


def embed_texts(
    client: httpx.Client,
    protocol: str,
    model: str | None,
    texts: list[str],
    *,
    origin: str = "embedding endpoint",
    sleep: float = 1.0,
) -> list[list[float]]:
    """Embed in batches of EMBED_BATCH and L2-normalise every row (pure Python)."""
    out: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        vectors = _embed_batch(client, protocol, model, batch, origin, sleep)
        if out and len(vectors[0]) != len(out[0]):
            raise _bad_shape(origin)
        out.extend(vectors)
    return [_unit(r) for r in out]


# --- Sidecar ----------------------------------------------------------------------------------


def pack_f32(rows: list[list[float]]) -> dict[str, Any]:
    """Equal-length rows as the sidecar wire dict: base64 little-endian float32."""
    if not rows or not rows[0]:
        raise ScriptError("nothing to pack")
    dim = len(rows[0])
    buf = array("f")
    for row in rows:
        if len(row) != dim:
            raise ScriptError("embedding endpoint: rows of different length")
        buf.extend(row)
    if sys.byteorder != "little":
        buf.byteswap()
    data = base64.b64encode(buf.tobytes()).decode("ascii")
    return {"dtype": "float32", "shape": [len(rows), dim], "data": data}


# Upper bound for the /dedup JSON around the base64 data (keys, shape, threshold, method).
ENVELOPE_BYTES = 256


def dedup_body_bytes(n: int, d: int) -> int:
    """Upper bound of the /dedup request body for n float32 rows of dimension d."""
    return 4 * math.ceil(4 * n * d / 3) + ENVELOPE_BYTES


def sidecar_limits(client: httpx.Client, origin: str, sleep: float = 1.0) -> dict[str, Any]:
    body = request_retry(client, origin, "sidecar", "GET", "/health", sleep=sleep)
    if not isinstance(body, dict) or not isinstance(body.get("limits"), dict):
        raise ScriptError(f"sidecar: unexpected /health response from {origin}")
    return body


def call_dedup(
    client: httpx.Client,
    origin: str,
    wire: dict[str, Any],
    threshold: float,
    method: str,
    sleep: float = 1.0,
) -> dict[str, Any]:
    # /dedup is a pure computation, so 429/5xx are retried like the other calls.
    body = request_retry(
        client,
        origin,
        "sidecar",
        "POST",
        "/dedup",
        payload={"vectors": wire, "threshold": threshold, "method": method},
        sleep=sleep,
    )
    if not isinstance(body, dict) or not isinstance(body.get("dropped"), list):
        raise ScriptError(f"sidecar: unexpected /dedup response from {origin}")
    return body


# --- Report -----------------------------------------------------------------------------------


def _preview(text: str) -> str:
    flat = normalize_text(text)
    return flat if len(flat) <= PREVIEW_CHARS else flat[: PREVIEW_CHARS - 1] + "…"


def _entry(dup: Seg, kept: Seg, similarity: float, reason: str) -> dict[str, Any]:
    if dup.segment_id == kept.segment_id:
        raise ScriptError(
            f"internal error: segment {dup.segment_id} reported as its own duplicate; "
            "no report written"
        )
    return {
        "document_id": dup.document_id,
        "document_name": dup.document_name,
        "segment_id": dup.segment_id,
        "position": dup.position,
        "kept_document_id": kept.document_id,
        "kept_document_name": kept.document_name,
        "kept_segment_id": kept.segment_id,
        "similarity": similarity,
        "reason": reason,
        "preview": _preview(dup.text),
        "kept_preview": _preview(kept.text),
    }


def resolve_chains(dropped: list[dict[str, Any]], segs: dict[str, Seg]) -> None:
    """Re-point every entry whose kept copy is itself dropped to the final survivor, in place.

    Chains come from the two passes: `Y -> kept X` (identical text) and then `X -> kept A`
    (cosine). Apply disables X, so Y's survivor is A. The intermediate copy is recorded in
    `via_segment_ids` and the similarity is the lowest along the chain. Afterwards no kept
    segment is also dropped; a cycle or an unknown kept segment stops the run.
    """
    by_dup = {e["segment_id"]: e for e in dropped}
    resolved: list[tuple[dict[str, Any], Seg, float, list[str]]] = []
    for entry in dropped:
        kept_id = entry["kept_segment_id"]
        sim = float(entry["similarity"])
        via: list[str] = []
        while kept_id in by_dup:
            if kept_id in via or kept_id == entry["segment_id"]:
                raise ScriptError(
                    f"internal error: duplicate chain through segment {kept_id} loops; "
                    "no report written"
                )
            via.append(kept_id)
            hop = by_dup[kept_id]
            sim = min(sim, float(hop["similarity"]))
            kept_id = hop["kept_segment_id"]
        if via:
            kept = segs.get(kept_id)
            if kept is None:
                raise ScriptError(
                    f"internal error: kept segment {kept_id} unknown; no report written"
                )
            resolved.append((entry, kept, sim, via))
    for entry, kept, sim, via in resolved:
        entry.update(
            kept_document_id=kept.document_id,
            kept_document_name=kept.document_name,
            kept_segment_id=kept.segment_id,
            kept_preview=_preview(kept.text),
            similarity=sim,
            via_segment_ids=via,
        )
    if {e["kept_segment_id"] for e in dropped} & set(by_dup):
        raise ScriptError("internal error: a kept segment is also dropped; no report written")


def build_report(
    *,
    dataset_id: str,
    threshold: float,
    method: str,
    protocol: str,
    model: str | None,
    embed_origin: str,
    sidecar_origin: str,
    health: dict[str, Any] | None,
    dedup_meta: dict[str, Any] | None,
    info: dict[str, Any],
    compared: int,
    dropped: list[dict[str, Any]],
    identical: int,
) -> dict[str, Any]:
    meta = dedup_meta or {}
    versions = meta.get("versions") or (health or {}).get("engines") or {}
    return {
        "version": 1,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_id": dataset_id,
        "threshold": threshold,
        "method": method,
        "doc_forms": info["doc_forms"],
        "embedding": {"protocol": protocol, "model": model, "origin": embed_origin},
        "sidecar": {
            "origin": sidecar_origin,
            "backend": meta.get("backend") or (health or {}).get("backend"),
            # What the sidecar ran: hybrid on a small set falls back to exact.
            "method_used": meta.get("method"),
            "fallback_reason": meta.get("fallback_reason"),
            "versions": versions,
        },
        "counts": {
            "documents": info["documents"],
            "segments_compared": compared,
            "skipped_disabled": info["skipped_disabled"],
            "skipped_not_completed": info["skipped_not_completed"],
            "skipped_empty": info["skipped_empty"],
            "identical_text": identical,
            "dropped": len(dropped),
        },
        "dropped": dropped,
    }


# --- CLI --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="dedup_knowledge_base.py",
        description="Report duplicate chunks across a whole Dify knowledge base (dry run).",
    )
    env = os.environ.get
    p.add_argument("--dify-api-url", default=env("DIFY_API_URL"), help="Dify API base ending /v1")
    p.add_argument("--dataset-id", required=True)
    p.add_argument("--dataset-api-key-file", help="file with the dataset API key")
    p.add_argument("--embed-protocol", choices=["openai", "tei"], default=env("EMBED_PROTOCOL"))
    p.add_argument("--embed-url", default=env("EMBED_URL"))
    p.add_argument("--embed-model", default=env("EMBED_MODEL"))
    p.add_argument("--sidecar-url", default=env("EMEANS_URL"))
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--method", choices=["exact", "hybrid"], default="exact")
    p.add_argument("--report", help="report path (default dedup-report-<dataset_id>.json)")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing report (by default the dry run refuses, to keep review edits)",
    )
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument(
        "--apply",
        action="store_true",
        help="disable the segments listed in --from-report (never recomputes, never deletes)",
    )
    p.add_argument("--from-report", help="reviewed report to apply (required with --apply)")
    p.add_argument("--sleep", type=float, default=1.0, help="retry backoff base in seconds")
    return p


def _read_key(args: argparse.Namespace) -> str:
    if args.dataset_api_key_file:
        try:
            key = Path(args.dataset_api_key_file).read_text().strip()
        except OSError:
            raise ScriptError("cannot read --dataset-api-key-file") from None
    else:
        key = os.environ.get("DIFY_DATASET_API_KEY", "").strip()
    if not key:
        raise ScriptError("set DIFY_DATASET_API_KEY or --dataset-api-key-file")
    return key


def _require(value: str | None, flag: str) -> str:
    if not value:
        raise ScriptError(f"missing {flag}")
    return value


def run_dry(args: argparse.Namespace, transport: httpx.BaseTransport | None) -> int:
    if not _UUID_RE.fullmatch(args.dataset_id):
        raise ScriptError("--dataset-id must be a UUID")
    if not 0.0 < args.threshold <= 1.0:
        raise ScriptError("--threshold must be in (0, 1]")
    dify_base, dify_origin = parse_url(_require(args.dify_api_url, "--dify-api-url"), "Dify URL")
    protocol = _require(args.embed_protocol, "--embed-protocol")
    embed_base, embed_origin = parse_url(_require(args.embed_url, "--embed-url"), "embedding URL")
    if protocol == "openai" and not args.embed_model:
        raise ScriptError("--embed-model is required for the openai protocol")
    side_base, side_origin = parse_url(_require(args.sidecar_url, "--sidecar-url"), "sidecar URL")
    path = Path(args.report or f"dedup-report-{args.dataset_id}.json")
    if path.exists() and not args.overwrite:
        raise ScriptError(
            f"report {path} already exists and may hold review edits; pass --overwrite to "
            "replace it or choose another --report path"
        )
    dataset_key = _read_key(args)
    embed_key = os.environ.get("EMBED_API_KEY") or None
    side_key = os.environ.get("EMEANS_API_KEY") or None

    with (
        make_client(dify_base, dataset_key, args.timeout, transport) as dify,
        make_client(embed_base, embed_key, args.timeout, transport) as embed,
        make_client(side_base, side_key, args.timeout, transport) as side,
    ):
        segs, info = collect_segments(dify, args.dataset_id, origin=dify_origin, sleep=args.sleep)
        order = {s.segment_id: i for i, s in enumerate(segs)}

        # Exact-text pre-pass: the first copy in age order is kept, later ones go straight in.
        first: dict[str, Seg] = {}
        unique: list[Seg] = []
        dropped: list[dict[str, Any]] = []
        for seg in segs:
            norm = normalize_text(seg.text)
            kept = first.get(norm)
            if kept is None:
                first[norm] = seg
                unique.append(seg)
            else:
                dropped.append(_entry(seg, kept, 1.0, "identical_text"))
        identical = len(dropped)

        health: dict[str, Any] | None = None
        dedup_meta: dict[str, Any] | None = None
        if len(unique) >= 2:
            health = sidecar_limits(side, side_origin, sleep=args.sleep)
            limits = health["limits"]
            max_vectors = limits.get("max_vectors")
            if isinstance(max_vectors, int) and len(unique) > max_vectors:
                raise ScriptError(
                    f"knowledge base has {len(unique)} comparable segments, sidecar "
                    f"EMEANS_MAX_VECTORS is {max_vectors}; raise it on the sidecar or split "
                    "the job yourself",
                    code=EXIT_LIMIT,
                )
            # One batch first: it gives the dimension, so the size limits are checked before
            # the whole knowledge base is embedded.
            texts = [s.text for s in unique]

            def embed_some(part: list[str]) -> list[list[float]]:
                return embed_texts(
                    embed, protocol, args.embed_model, part, origin=embed_origin, sleep=args.sleep
                )

            vectors = embed_some(texts[:EMBED_BATCH])
            dim = len(vectors[0])
            max_dim = limits.get("max_dim")
            max_body = limits.get("max_body_bytes")
            if isinstance(max_dim, int) and dim > max_dim:
                raise ScriptError(
                    f"embedding dimension {dim} is above the sidecar limit max_dim={max_dim}",
                    code=EXIT_LIMIT,
                )
            body_bytes = dedup_body_bytes(len(unique), dim)
            if isinstance(max_body, int) and body_bytes > max_body:
                raise ScriptError(
                    f"the /dedup request needs up to {body_bytes} bytes, sidecar max_body_bytes "
                    f"is {max_body}; raise it on the sidecar or split the job yourself",
                    code=EXIT_LIMIT,
                )
            if len(texts) > EMBED_BATCH:
                rest = embed_some(texts[EMBED_BATCH:])
                if len(rest[0]) != dim:
                    raise _bad_shape(embed_origin)
                vectors += rest
            wire = pack_f32(vectors)
            result = call_dedup(
                side, side_origin, wire, args.threshold, args.method, sleep=args.sleep
            )
            dedup_meta = result.get("meta") if isinstance(result.get("meta"), dict) else None
            for d in result["dropped"]:
                bad = ScriptError(f"sidecar: unexpected /dedup response from {side_origin}")
                try:
                    i, k = d["index"], d["kept_index"]
                    sim = float(d["similarity"])
                except (KeyError, TypeError, ValueError):
                    raise bad from None
                # Leader rule: the kept row comes earlier. Negative or out-of-range indices
                # would silently map to another segment, so they are refused, not wrapped.
                if (
                    not all(isinstance(v, int) and not isinstance(v, bool) for v in (i, k))
                    or not 0 <= k < i < len(unique)
                    or not math.isfinite(sim)
                ):
                    raise bad
                dropped.append(_entry(unique[i], unique[k], sim, "cosine"))

    resolve_chains(dropped, {s.segment_id: s for s in segs})
    dropped.sort(key=lambda e: order[e["segment_id"]])
    report = build_report(
        dataset_id=args.dataset_id,
        threshold=args.threshold,
        method=args.method,
        protocol=protocol,
        model=args.embed_model,
        embed_origin=embed_origin,
        sidecar_origin=side_origin,
        health=health,
        dedup_meta=dedup_meta,
        info=info,
        compared=len(segs),
        dropped=dropped,
        identical=identical,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    try:
        # "x" refuses a file created since the check above unless --overwrite was given.
        with path.open("w" if args.overwrite else "x", encoding="utf-8") as fh:
            fh.write(text)
    except FileExistsError:
        raise ScriptError(f"report {path} already exists; pass --overwrite to replace it") from None
    except OSError:
        raise ScriptError(f"cannot write the report to {path}") from None
    c = report["counts"]
    print(
        f"documents {c['documents']}, segments compared {c['segments_compared']}, "
        f"skipped disabled {c['skipped_disabled']}, skipped not completed "
        f"{c['skipped_not_completed']}, skipped empty {c['skipped_empty']}, "
        f"duplicates found {c['dropped']} "
        f"({c['identical_text']} identical text)"
    )
    print(f"report written to {path} (dry run, nothing changed in Dify)")
    print(f"next step after review: --apply --from-report {path} --dataset-id {args.dataset_id}")
    return EXIT_OK


def load_report(path: str, dataset_id: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Validate a reviewed report. No requests.

    Returns the (document_id, segment_id) pairs to disable and the distinct
    (kept_document_id, kept_segment_id) pairs that must still be live when applying.
    """
    try:
        report = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        raise ScriptError("cannot read the report as JSON", code=EXIT_REPORT) from None
    if not isinstance(report, dict) or report.get("version") != 1:
        raise ScriptError("report version is not 1", code=EXIT_REPORT)
    if report.get("dataset_id") != dataset_id:
        raise ScriptError("report is for another dataset than --dataset-id", code=EXIT_REPORT)
    entries = report.get("dropped")
    if not isinstance(entries, list):
        raise ScriptError("report has no dropped list", code=EXIT_REPORT)
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    kept_ids: set[str] = set()
    kept_pairs: dict[str, str] = {}
    for entry in entries:
        doc = entry.get("document_id") if isinstance(entry, dict) else None
        seg = entry.get("segment_id") if isinstance(entry, dict) else None
        kept = entry.get("kept_segment_id") if isinstance(entry, dict) else None
        kept_doc = entry.get("kept_document_id") if isinstance(entry, dict) else None
        if not (
            isinstance(doc, str)
            and isinstance(seg, str)
            and _UUID_RE.fullmatch(doc)
            and _UUID_RE.fullmatch(seg)
        ):
            raise ScriptError("report entry with an id that is not a UUID", code=EXIT_REPORT)
        if not (isinstance(kept, str) and _UUID_RE.fullmatch(kept)):
            raise ScriptError("report entry without a valid kept_segment_id", code=EXIT_REPORT)
        if not (isinstance(kept_doc, str) and _UUID_RE.fullmatch(kept_doc)):
            raise ScriptError("report entry without a valid kept_document_id", code=EXIT_REPORT)
        if kept_pairs.setdefault(kept, kept_doc) != kept_doc:
            raise ScriptError(
                f"report names two documents for kept segment {kept}", code=EXIT_REPORT
            )
        if kept == seg:
            raise ScriptError(
                f"report entry {seg} is its own kept copy; refusing to disable the only copy",
                code=EXIT_REPORT,
            )
        if seg in seen:
            raise ScriptError("report lists a segment twice", code=EXIT_REPORT)
        seen.add(seg)
        kept_ids.add(kept)
        pairs.append((doc, seg))
    # A kept copy must survive the apply: if another entry disables it, the content could be
    # lost entirely (for example A -> kept B and B -> kept A disables both copies).
    disabled_kept = sorted(kept_ids & seen)
    if disabled_kept:
        raise ScriptError(
            f"report entry keeps segment {disabled_kept[0]}, which the same report disables; "
            "refusing to disable a kept copy",
            code=EXIT_REPORT,
        )
    return pairs, sorted((doc, seg) for seg, doc in kept_pairs.items())


def check_kept_copies(
    client: httpx.Client,
    dataset_id: str,
    kept: list[tuple[str, str]],
    *,
    origin: str = "dify",
    sleep: float = 1.0,
) -> None:
    """Refuse (exit 4) unless every kept copy is still live in Dify. Read-only.

    The report is reviewed between the dry run and the apply. A natural clean-up in that window
    is to delete or disable the older document, which holds the kept copies; disabling the
    duplicates afterwards would leave the content enabled nowhere. So each kept segment's
    document must still be listed, enabled, not archived and indexed, and the segment itself
    must still be listed, enabled and completed, the same tests the dry run used.
    """
    docs = {
        str(d.get("id")): d for d in list_documents(client, dataset_id, origin=origin, sleep=sleep)
    }
    by_doc: dict[str, list[str]] = {}
    for doc_id, seg_id in kept:
        by_doc.setdefault(doc_id, []).append(seg_id)
    for doc_id, seg_ids in by_doc.items():
        doc = docs.get(doc_id)
        if (
            doc is None
            or doc.get("enabled") is False
            or doc.get("archived")
            or doc.get("indexing_status") != "completed"
        ):
            raise ScriptError(
                f"kept segment {seg_ids[0]} is in document {doc_id}, which is gone, disabled, "
                "archived or not indexed; nothing disabled. Run a new dry run",
                code=EXIT_REPORT,
            )
        rows = {
            str(r.get("id")): r
            for r in list_segments(client, dataset_id, doc_id, origin=origin, sleep=sleep)
        }
        for seg_id in seg_ids:
            row = rows.get(seg_id)
            if row is None or row.get("enabled") is False or row.get("status") != "completed":
                raise ScriptError(
                    f"kept segment {seg_id} is gone, disabled or not completed; nothing "
                    "disabled. Run a new dry run",
                    code=EXIT_REPORT,
                )


def apply_report(
    client: httpx.Client,
    dataset_id: str,
    pairs: list[tuple[str, str]],
    *,
    origin: str = "dify",
    sleep: float = 1.0,
) -> dict[str, Any]:
    """Disable each listed segment; stop at the first non-retryable failure."""
    done = 0
    failures: list[str] = []
    for doc, seg in pairs:
        try:
            request_retry(
                client,
                origin,
                "dify API",
                "POST",
                f"/datasets/{dataset_id}/documents/{doc}/segments/{seg}",
                payload={"segment": {"enabled": False}},
                sleep=sleep,
            )
        except ScriptError as exc:
            failures.append(f"segment {seg}: {exc.message}")
            break
        done += 1
    return {"done": done, "total": len(pairs), "failures": failures}


def run_apply(args: argparse.Namespace, transport: httpx.BaseTransport | None) -> int:
    if not args.from_report:
        raise ScriptError(
            "--apply needs --from-report: apply never recomputes, it only disables the "
            "segments of a report you reviewed"
        )
    if not _UUID_RE.fullmatch(args.dataset_id):
        raise ScriptError("--dataset-id must be a UUID")
    dify_base, dify_origin = parse_url(_require(args.dify_api_url, "--dify-api-url"), "Dify URL")
    dataset_key = _read_key(args)
    pairs, kept = load_report(args.from_report, args.dataset_id)
    with make_client(dify_base, dataset_key, args.timeout, transport) as dify:
        check_kept_copies(dify, args.dataset_id, kept, origin=dify_origin, sleep=args.sleep)
        result = apply_report(dify, args.dataset_id, pairs, origin=dify_origin, sleep=args.sleep)
    print(f"disabled {result['done']} of {result['total']} segments")
    for failure in result["failures"]:
        print(failure, file=sys.stderr)
    return EXIT_ERROR if result["failures"] else EXIT_OK


def main(argv: list[str] | None = None, *, transport: httpx.BaseTransport | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_ERROR if exc.code else EXIT_OK
    try:
        if args.from_report and not args.apply:
            raise ScriptError("--from-report only makes sense with --apply")
        if args.apply:
            return run_apply(args, transport)
        return run_dry(args, transport)
    except ScriptError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return exc.code


if __name__ == "__main__":
    sys.exit(main())
