import itertools

import httpx
import pytest

from emeans_diversity_lib import flow
from emeans_diversity_lib.client import SidecarAuthError, SidecarHTTPError, SidecarTimeoutError
from emeans_diversity_lib.endpoints import (
    EndpointConnectionError,
    EndpointHTTPError,
    EndpointResponseError,
    EndpointTimeoutError,
)
from emeans_diversity_lib.fallback import fallback_items, placeholder_score
from emeans_diversity_lib.log import get_logger
from tests.conftest import SIDECAR_KEY, build_model, creds
from tests.fakes import (
    make_sidecar_handler,
    make_tei_embed_handler,
    make_tei_rerank_handler,
)
from tests.test_rerank_invoke import DOCS, QUERY, cos, invoke

UP = {"upstream_protocol": "tei", "upstream_url": "http://up"}
UP_SCORES = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7]


def messages(records, level=None):
    return [r.getMessage() for r in records if level is None or r.levelname == level]


def test_placeholder_scores_strictly_decreasing():
    scores = [placeholder_score(r) for r in range(1000)]
    assert scores[0] == 1.0 and scores[1] == pytest.approx(0.9999)
    assert all(a > b for a, b in itertools.pairwise(scores))
    assert 0 < scores[-1] <= 1


def test_fallback_items_truncation_and_scores():
    assert [i for i, _ in fallback_items([3, 1, 2], 2)] == [3, 1]
    assert [i for i, _ in fallback_items([3, 1, 2], None)] == [3, 1, 2]
    assert [i for i, _ in fallback_items([3, 1, 2], 0)] == [3, 1, 2]
    assert fallback_items([2, 0], 5, {0: 0.4, 2: 0.9}) == [(2, 0.9), (0, 0.4)]
    assert len(fallback_items(list(range(6000)), None)) == 5000


def test_chained_success_uses_upstream_scores(monkeypatch, sidecar_requests):
    up_reqs = []
    m = build_model(
        monkeypatch,
        up=make_tei_rerank_handler(up_reqs, scores=UP_SCORES),
        **{"emeans-server": make_sidecar_handler(SIDECAR_KEY, sidecar_requests)},
    )
    result = invoke(m, creds(**UP), top_n=2)
    assert len(up_reqs) == 1 and len(up_reqs[0][1]["texts"]) == 6
    body = next(r for r in sidecar_requests if r[0] == "/diversify")[1]
    assert body["scores"] == [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    for d in result.docs:
        assert d.score == UP_SCORES[d.index]


def test_chained_want_all_skips_embedding_and_sidecar(
    monkeypatch, sidecar_requests, embed_requests
):
    m = build_model(
        monkeypatch,
        up=make_tei_rerank_handler(scores=UP_SCORES),
        tei=make_tei_embed_handler(embed_requests),
        **{"emeans-server": make_sidecar_handler(SIDECAR_KEY, sidecar_requests)},
    )
    result = invoke(m, creds(**UP), top_n=None)
    assert [d.index for d in result.docs] == [1, 3, 5, 4, 2, 0]
    assert [d.score for d in result.docs] == sorted(UP_SCORES, reverse=True)
    assert sidecar_requests == [] and embed_requests == []


@pytest.mark.parametrize(
    "handler",
    [
        make_tei_rerank_handler(fail=500),
        lambda r: httpx.Response(200, json=[{"index": 0, "score": 0.5}]),
    ],
    ids=["http500", "partial"],
)
def test_upstream_failure_continues_with_cosine(monkeypatch, log_records, handler):
    plain = invoke(build_model(monkeypatch), creds(), top_n=2)
    m = build_model(monkeypatch, up=handler)
    chained = invoke(m, creds(**UP), top_n=2)
    assert [(d.index, d.score) for d in chained.docs] == [(d.index, d.score) for d in plain.docs]
    warn = messages(log_records, "WARNING")
    assert any("upstream rerank failed" in w and "continuing with cosine" in w for w in warn)


def test_embedding_failure_placeholder_fallback(monkeypatch, log_records):
    m = build_model(monkeypatch, tei=make_tei_embed_handler(fail=500))
    result = invoke(m, creds(), top_n=3)
    assert [d.index for d in result.docs] == [0, 1, 2]
    assert [d.score for d in result.docs] == pytest.approx([1.0, 0.9999, 0.9998])
    assert all(d.text == DOCS[d.index] for d in result.docs)
    warn = messages(log_records, "WARNING")
    assert len(warn) == 1 and "EndpointHTTPError" in warn[0] and "placeholder scores" in warn[0]
    info = messages(log_records, "INFO")
    assert any("mode=fallback" in i and "relevance=placeholder" in i for i in info)


@pytest.mark.parametrize(
    "sidecar",
    [
        lambda r: httpx.Response(401, json={"error": {"code": "unauthorized", "message": "x"}}),
        lambda r: httpx.Response(500, json={"error": "boom"}),
        lambda r: httpx.Response(200, content=b"not json"),
        lambda r: httpx.Response(200, json={"selected": [0, 0]}),
        lambda r: httpx.Response(200, json={"selected": [99]}),
        lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("t")),
    ],
    ids=["401", "500", "nonjson", "dup", "range", "timeout"],
)
def test_sidecar_failure_returns_upstream_order(monkeypatch, log_records, sidecar):
    m = build_model(
        monkeypatch, up=make_tei_rerank_handler(scores=UP_SCORES), **{"emeans-server": sidecar}
    )
    result = invoke(m, creds(**UP), top_n=3)
    assert [d.index for d in result.docs] == [1, 3, 5]
    assert [d.score for d in result.docs] == [0.9, 0.8, 0.7]
    warn = messages(log_records, "WARNING")
    assert len(warn) == 1 and "returning upstream rerank order" in warn[0]


def test_sidecar_failure_without_upstream(monkeypatch):
    m = build_model(monkeypatch, **{"emeans-server": lambda r: httpx.Response(500, json={})})
    result = invoke(m, creds(), top_n=2)
    assert [(d.index, round(d.score, 4)) for d in result.docs] == [(0, 1.0), (1, 0.9999)]


def test_runtime_config_error_and_blank_query_make_no_requests(
    model, sidecar_requests, embed_requests, log_records
):
    bad = invoke(model, creds(embedding_url="ftp://x"), top_n=2)
    blank = invoke(model, creds(), top_n=2, query="   ")
    for result in (bad, blank):
        assert [d.index for d in result.docs] == [0, 1]
        assert result.docs[0].score == 1.0
    assert sidecar_requests == [] and embed_requests == []
    assert len(messages(log_records, "WARNING")) == 2


def test_deadline_skips_later_calls(monkeypatch, log_records):
    clock = [0.0]
    monkeypatch.setattr(flow, "_now", lambda: clock[0])
    sidecar_hits = []

    def slow_embed(request):
        clock[0] += 7.0  # budget is min(6 * 1, 90) = 6 s
        return make_tei_embed_handler()(request)

    m = build_model(
        monkeypatch,
        tei=slow_embed,
        **{"emeans-server": make_sidecar_handler(SIDECAR_KEY, sidecar_hits)},
    )
    result = invoke(m, creds(timeout="1"), top_n=2)
    assert sidecar_hits == []
    assert [d.index for d in result.docs] == [0, 1]
    assert any("DeadlineExceeded" in w for w in messages(log_records, "WARNING"))


def test_deadline_after_upstream_keeps_upstream_order(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(flow, "_now", lambda: clock[0])
    inner = make_tei_rerank_handler(scores=UP_SCORES)

    def slow_up(request):
        clock[0] += 7.0
        return inner(request)

    m = build_model(monkeypatch, up=slow_up)
    result = invoke(m, creds(timeout="1", **UP), top_n=2)
    assert [(d.index, d.score) for d in result.docs] == [(1, 0.9), (3, 0.8)]


def test_threshold_prefilters_candidates(monkeypatch, sidecar_requests):
    m = build_model(
        monkeypatch, **{"emeans-server": make_sidecar_handler(SIDECAR_KEY, sidecar_requests)}
    )
    rel = {i: cos(QUERY, d) for i, d in enumerate(DOCS)}
    cut = sorted(rel.values())[2] + 1e-9  # drops the three lowest candidates
    result = invoke(m, creds(), top_n=2, threshold=cut)
    sent = [r for r in sidecar_requests if r[0] == "/diversify"]
    assert len(sent) == 1 and len(sent[0][1]["scores"]) == 3
    assert all(rel[d.index] >= cut for d in result.docs)
    none = invoke(m, creds(), top_n=2, threshold=2.0)
    assert none.docs == []


ERRORS = [
    EndpointHTTPError("x", status=500),
    EndpointTimeoutError("x"),
    EndpointConnectionError("x"),
    EndpointResponseError("x"),
    SidecarAuthError("x"),
    SidecarHTTPError("x", status=500),
    SidecarTimeoutError("x"),
    ValueError("bad sidecar indices"),
    flow.DeadlineExceeded("sidecar"),
    RuntimeError("anything"),
]


@pytest.mark.parametrize("error", ERRORS, ids=lambda e: type(e).__name__)
@pytest.mark.parametrize("where", ["embed", "sidecar", "upstream"])
def test_invoke_never_raises(monkeypatch, where, error):
    from models.rerank import rerank as module

    m = build_model(monkeypatch)

    def boom(*a, **k):
        raise error

    class Boom:
        def embed(self, texts):
            boom()

        def diversify(self, *a, **k):
            boom()

        def rerank(self, *a, **k):
            boom()

    target = {
        "embed": "_CappedEmbedder",
        "sidecar": "_CappedSidecar",
        "upstream": "_CappedUpstream",
    }
    monkeypatch.setattr(module, target[where], lambda cfg, deadline: Boom())
    extra = UP if where == "upstream" else {}
    result = invoke(m, creds(**extra), top_n=2)
    assert len(result.docs) == 2
    assert all(d.text == DOCS[d.index] for d in result.docs)


def test_logs_have_no_text_or_keys(monkeypatch, log_records):
    secret_doc = "zzqx-confidential-chunk"
    docs = [secret_doc + " alpha", "beta other topic", "gamma yet another", "delta final words"]
    m = build_model(monkeypatch, up=make_tei_rerank_handler(scores=[0.4, 0.3, 0.2, 0.1]))
    invoke(
        m,
        creds(upstream_api_key="up-key-secret", **UP),
        docs=docs,
        top_n=2,
        query="my secret query",
    )
    m2 = build_model(monkeypatch, tei=make_tei_embed_handler(fail=500))
    invoke(
        m2,
        creds(upstream_api_key="up-key-secret", **UP),
        docs=docs,
        top_n=2,
        query="my secret query",
    )
    text = "\n".join(r.getMessage() for r in log_records)
    for forbidden in (secret_doc, "my secret query", "up-key-secret", SIDECAR_KEY, "beta other"):
        assert forbidden not in text


def test_info_summary_and_dropped(monkeypatch, log_records):
    m = build_model(monkeypatch)
    invoke(m, creds(), top_n=2)
    info = messages(log_records, "INFO")
    summary = [i for i in info if i.startswith("rerank ")]
    assert len(summary) == 1
    for field in ("n_docs=6", "top_n=2", "candidates=6", "mode=diversified", "relevance=cosine"):
        assert field in summary[0]
    dropped = [i for i in info if i.startswith("dropped")]
    assert len(dropped) == 1 and dropped[0].count("(") == 4 + 1


def test_logger_goes_to_stderr_only(capsys):
    log = get_logger()
    log.handlers.clear()  # rebind the handler to the stderr pytest is capturing now
    log = get_logger()
    log.warning("probe")
    out = capsys.readouterr()
    assert out.out == "" and "WARNING emeans_diversity: probe" in out.err
    assert log.propagate is False
    assert len([h for h in log.handlers if getattr(h, "_emeans_stderr", False)]) == 1
    get_logger()
    assert len([h for h in log.handlers if getattr(h, "_emeans_stderr", False)]) == 1
