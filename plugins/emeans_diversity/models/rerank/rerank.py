"""Diversity rerank model: cosine relevance from the user's embedding endpoint, e-means diversify."""

from __future__ import annotations

import math

import httpx
from dify_plugin.entities.model import (
    AIModelEntity,
    FetchFrom,
    I18nObject,
    ModelPropertyKey,
    ModelType,
)
from dify_plugin.entities.model.rerank import RerankDocument, RerankResult
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeServerUnavailableError,
)
from dify_plugin.interfaces.model.rerank_model import RerankModel

from emeans_diversity_lib.client import (
    EmeansClient,
    SidecarAuthError,
    SidecarConnectionError,
    SidecarError,
    SidecarHTTPError,
    SidecarTimeoutError,
)
from emeans_diversity_lib.config import ConfigError, DiversityConfig, parse_config
from emeans_diversity_lib.endpoints import (
    EMBED_BATCH,
    EmbeddingClient,
    EndpointConnectionError,
    EndpointError,
    EndpointHTTPError,
    EndpointResponseError,
    EndpointTimeoutError,
    UpstreamReranker,
)
from emeans_diversity_lib.fallback import fallback_items
from emeans_diversity_lib.flow import (
    Deadline,
    FlowFallback,
    RerankOutcome,
    run_rerank,
)
from emeans_diversity_lib.log import get_logger

# Test hook: transport used for every HTTP client built by this module.
_transport: httpx.BaseTransport | None = None


def _embedder(cfg: DiversityConfig, timeout: float | None = None) -> EmbeddingClient:
    return EmbeddingClient(
        cfg.embedding_protocol,
        cfg.embedding_url,
        cfg.embedding_model,
        cfg.embedding_api_key,
        timeout=timeout or cfg.timeout,
        transport=_transport,
    )


def _upstream(cfg: DiversityConfig, timeout: float | None = None) -> UpstreamReranker | None:
    if cfg.upstream_protocol == "none" or cfg.upstream_url is None:
        return None
    return UpstreamReranker(
        cfg.upstream_protocol,
        cfg.upstream_url,
        cfg.upstream_model,
        cfg.upstream_api_key,
        timeout=timeout or cfg.timeout,
        transport=_transport,
    )


def _sidecar(cfg: DiversityConfig, timeout: float | None = None) -> EmeansClient:
    return EmeansClient(
        cfg.sidecar_url,
        cfg.api_key,
        timeout=httpx.Timeout(timeout or cfg.timeout, connect=min(5.0, timeout or cfg.timeout)),
        transport=_transport,
    )


class _CappedEmbedder:
    """Embeds in batches, each HTTP call capped by the time left in the overall deadline.

    One client (one connection pool) serves every batch of a rerank request; the caller closes
    it with close(). The client is built lazily so a bad URL fails inside the embedding step.
    """

    def __init__(self, cfg: DiversityConfig, deadline: Deadline):
        self._cfg, self._deadline = cfg, deadline
        self._client: EmbeddingClient | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._client is None:
            self._client = _embedder(self._cfg)
        out: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            timeout = self._deadline.call_timeout("embedding", self._cfg.timeout)
            vectors = self._client.embed(texts[start : start + EMBED_BATCH], timeout=timeout)
            if out and len(vectors[0]) != len(out[0]):
                raise EndpointResponseError("embedding endpoint: unexpected response shape")
            out.extend(vectors)
        return out

    def close(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001 - closing must not discard a finished result
                get_logger().warning("closing the embedding client failed")


class _CappedSidecar:
    def __init__(self, cfg: DiversityConfig, deadline: Deadline):
        self._cfg, self._deadline = cfg, deadline

    def diversify(self, query, vectors, **kwargs) -> dict:
        timeout = self._deadline.call_timeout("sidecar", self._cfg.timeout)
        with _sidecar(self._cfg, timeout) as client:
            return client.diversify(query, vectors, **kwargs)


class _CappedUpstream:
    def __init__(self, cfg: DiversityConfig, deadline: Deadline):
        self._cfg, self._deadline = cfg, deadline

    def rerank(self, query: str, texts: list[str]) -> list[tuple[int, float]]:
        timeout = self._deadline.call_timeout("upstream rerank", self._cfg.timeout)
        client = _upstream(self._cfg, timeout)
        assert client is not None
        with client:
            return client.rerank(query, texts)


def _log_outcome(outcome: RerankOutcome, n_docs: int, top_n: int | None) -> None:
    log = get_logger()
    log.info(
        "rerank n_docs=%d top_n=%s candidates=%d mode=%s relevance=%s returned=%d",
        n_docs,
        top_n,
        outcome.candidates,
        outcome.mode,
        outcome.relevance_source,
        len(outcome.items),
    )
    if outcome.dropped:
        shown = [(i, round(s, 4)) for i, s in outcome.dropped[:100]]
        log.info("dropped (index, score): %s", shown)


class EmeansDiversityRerankModel(RerankModel):
    def _invoke(
        self,
        model: str,
        credentials: dict,
        query: str,
        docs: list[str],
        score_threshold: float | None = None,
        top_n: int | None = None,
        user: str | None = None,
    ) -> RerankResult:
        """Rerank with diversity; never raises, so a failure here cannot fail retrieval."""
        # Dify always sends list[str]; normalise anyway so the fallback and RerankDocument below
        # cannot raise on malformed input (None, or a non-str item, which is treated as blank).
        docs = [d if isinstance(d, str) else "" for d in (docs or [])]
        try:
            outcome = self._rerank(credentials, query, docs, top_n, score_threshold)
        except Exception as exc:  # noqa: BLE001 - retrieval must survive any plugin failure
            outcome = self._fallback(exc, len(docs), top_n)
        _log_outcome(outcome, len(docs), top_n)
        return RerankResult(
            model=model,
            docs=[RerankDocument(index=i, text=docs[i], score=s) for i, s in outcome.items],
        )

    @staticmethod
    def _rerank(
        credentials: dict,
        query: str,
        docs: list[str],
        top_n: int | None,
        score_threshold: float | None,
    ) -> RerankOutcome:
        cfg = parse_config(credentials)
        deadline = Deadline.for_timeout(cfg.timeout)
        embedder = _CappedEmbedder(cfg, deadline)
        try:
            return run_rerank(
                cfg,
                query,
                docs,
                top_n,
                score_threshold,
                embedder=embedder,
                sidecar=_CappedSidecar(cfg, deadline),
                reranker=_CappedUpstream(cfg, deadline)
                if cfg.upstream_protocol != "none"
                else None,
                deadline=deadline,
            )
        finally:
            embedder.close()

    @staticmethod
    def _fallback(exc: Exception, n_docs: int, top_n: int | None) -> RerankOutcome:
        if isinstance(exc, FlowFallback):
            step, error = exc.step, exc.error
            order, scores = exc.upstream_order, exc.upstream_scores
        else:
            step, error = (
                ("config" if isinstance(exc, ConfigError) else "rerank"),
                type(exc).__name__,
            )
            order = scores = None
        if order and scores:
            items = fallback_items(order, top_n, scores)
            what, source = "upstream rerank order", "upstream"
        else:
            items = fallback_items(list(range(n_docs)), top_n)
            what, source = "input order with placeholder scores", "placeholder"
        get_logger().warning("fallback: returning %s (%s failed: %s)", what, step, error)
        return RerankOutcome(
            items, "fallback", source, note=f"{step}: {error}", candidates=len(items)
        )

    def validate_credentials(self, model: str, credentials: dict) -> None:
        try:
            cfg = parse_config(credentials)
        except ConfigError as exc:
            raise CredentialsValidateFailedError(f"configuration: {exc}") from None
        try:
            with _sidecar(cfg) as sidecar:
                sidecar.health()
        except SidecarError as exc:
            raise CredentialsValidateFailedError(f"sidecar: {exc.message}") from None
        try:
            with _embedder(cfg) as embedder:
                vectors = embedder.embed([cfg.doc_prefix + "ping"])
        except EndpointError as exc:
            raise CredentialsValidateFailedError(exc.message) from None
        if len(vectors) != 1 or not vectors[0] or not all(math.isfinite(v) for v in vectors[0]):
            raise CredentialsValidateFailedError(
                "embedding endpoint: unexpected response shape"
            ) from None
        upstream = _upstream(cfg)
        if upstream is not None:
            try:
                with upstream:
                    scored = upstream.rerank("ping", ["ping", "pong"])
            except EndpointError as exc:
                raise CredentialsValidateFailedError(exc.message) from None
            if len(scored) != 2:
                raise CredentialsValidateFailedError(
                    "upstream rerank endpoint: unexpected response shape"
                ) from None

    @property
    def _invoke_error_mapping(self) -> dict[type[InvokeError], list[type[Exception]]]:
        # Required by the RerankModel interface. Unused in practice: _invoke never raises (every
        # failure degrades to the fallback) and validate_credentials raises only
        # CredentialsValidateFailedError.
        return {
            InvokeConnectionError: [
                EndpointConnectionError,
                EndpointTimeoutError,
                SidecarConnectionError,
                SidecarTimeoutError,
            ],
            InvokeAuthorizationError: [SidecarAuthError],
            InvokeServerUnavailableError: [
                EndpointHTTPError,
                SidecarHTTPError,
                SidecarError,
                EndpointError,
            ],
            InvokeBadRequestError: [ConfigError, ValueError, KeyError],
        }

    def get_customizable_model_schema(self, model: str, credentials: dict) -> AIModelEntity | None:
        return AIModelEntity(
            model=model,
            label=I18nObject(en_us=model),
            fetch_from=FetchFrom.CUSTOMIZABLE_MODEL,
            model_type=ModelType.RERANK,
            model_properties={ModelPropertyKey.CONTEXT_SIZE: 512},
            parameter_rules=[],
        )
