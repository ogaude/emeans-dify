"""Credential parsing for the diversity rerank model: defaults, clamps, URL and key checks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .client import check_header_key, parse_base_url

PROTOCOLS = ("openai", "tei")
UPSTREAM_PROTOCOLS = ("none", "cohere", "tei")
METHODS = ("cluster", "mmr")
FILLS = ("relevance", "round_robin")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DiversityConfig:
    sidecar_url: str
    api_key: str
    embedding_protocol: str
    embedding_url: str
    embedding_model: str | None
    embedding_api_key: str | None
    query_prefix: str = ""
    doc_prefix: str = ""
    method: str = "cluster"
    lambda_: float = 0.5
    cluster_count: int | None = None
    fill: str = "relevance"
    timeout: float = 10.0
    max_candidates: int = 100
    upstream_protocol: str = "none"
    upstream_url: str | None = None
    upstream_model: str | None = None
    upstream_api_key: str | None = None


def _text(credentials: Mapping[str, Any], name: str) -> str:
    value = credentials.get(name)
    return "" if value is None else str(value)


def _number(raw: Any) -> float | None:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _clamped_float(raw: Any, default: float, low: float, high: float) -> float:
    value = _number(raw)
    return default if value is None else min(high, max(low, value))


def _clamped_int(raw: Any, default: int, low: int, high: int) -> int:
    value = _number(raw)
    return default if value is None else int(min(high, max(low, value)))


def _cluster_count(raw: Any) -> int | None:
    """Whole numbers >= 1 (written as "2", "2.0" or "2e0"); anything else means "= top_n"."""
    value = _number(raw)
    if value is None or not value.is_integer() or value < 1:
        return None
    return int(value)


def _choice(raw: Any, allowed: tuple[str, ...], default: str) -> str:
    value = str(raw if raw is not None else "").strip().lower()
    return value if value in allowed else default


def parse_config(credentials: Mapping[str, Any]) -> DiversityConfig:
    sidecar_url, _, _ = parse_base_url(
        _text(credentials, "sidecar_url"),
        what="sidecar URL",
        example="http://emeans-server:8000",
        error_cls=ConfigError,
    )
    embedding_url, _, _ = parse_base_url(
        _text(credentials, "embedding_url"),
        what="embedding URL",
        example="http://tei:80",
        error_cls=ConfigError,
    )
    api_key = check_header_key(
        _text(credentials, "api_key"), what="Sidecar API key", error_cls=ConfigError
    )
    if api_key is None:
        raise ConfigError("Sidecar API key is required: use the value of EMEANS_API_KEY.")
    embedding_api_key = check_header_key(
        _text(credentials, "embedding_api_key"),
        what="Embedding API key",
        error_cls=ConfigError,
    )
    protocol = _choice(credentials.get("embedding_protocol"), PROTOCOLS, "openai")
    model = _text(credentials, "embedding_model").strip() or None
    if protocol == "openai" and model is None:
        raise ConfigError("Embedding model name is required for the OpenAI-compatible protocol.")
    upstream_protocol = _choice(credentials.get("upstream_protocol"), UPSTREAM_PROTOCOLS, "none")
    upstream_url = upstream_model = upstream_api_key = None
    if upstream_protocol != "none":
        upstream_url, _, _ = parse_base_url(
            _text(credentials, "upstream_url"),
            what="upstream rerank URL",
            example="http://tei-rerank:80",
            error_cls=ConfigError,
        )
        upstream_api_key = check_header_key(
            _text(credentials, "upstream_api_key"),
            what="Upstream rerank API key",
            error_cls=ConfigError,
        )
        upstream_model = _text(credentials, "upstream_model").strip() or None
        if upstream_protocol == "cohere" and upstream_model is None:
            raise ConfigError("Upstream rerank model name is required for the Cohere protocol.")
        if upstream_protocol == "tei":
            upstream_model = None
    return DiversityConfig(
        sidecar_url=sidecar_url,
        api_key=api_key,
        embedding_protocol=protocol,
        embedding_url=embedding_url,
        embedding_model=model,
        embedding_api_key=embedding_api_key,
        query_prefix=_text(credentials, "query_prefix"),
        doc_prefix=_text(credentials, "doc_prefix"),
        method=_choice(credentials.get("method"), METHODS, "cluster"),
        lambda_=_clamped_float(credentials.get("lambda"), 0.5, 0.0, 1.0),
        cluster_count=_cluster_count(credentials.get("cluster_count")),
        fill=_choice(credentials.get("fill"), FILLS, "relevance"),
        timeout=_clamped_float(credentials.get("timeout"), 10.0, 1.0, 60.0),
        max_candidates=_clamped_int(credentials.get("max_candidates"), 100, 1, 1000),
        upstream_protocol=upstream_protocol,
        upstream_url=upstream_url,
        upstream_model=upstream_model,
        upstream_api_key=upstream_api_key,
    )
