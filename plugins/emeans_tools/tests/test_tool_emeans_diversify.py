import json

import pytest

from emeans_tools_lib.client import EmeansClient
from emeans_tools_lib.diversify_flow import DiversifyInputError
from tests.fakes import make_stub_session
from tools import emeans_diversify as tool_module
from tools.emeans_diversify import EmeansDiversify

MODEL = {
    "provider": "tei",
    "model": "bge-small",
    "model_type": "text-embedding",
    "type": "model-selector",
}

A = [f"alpha alpha alpha variant {w}" for w in ("one", "two", "three", "four")]
B = [f"zebra quux quux variant {w}" for w in ("one", "two", "three", "four")]
QUERY = "alpha alpha alpha variant"


def kr_item(text, i, score=None, **extra):
    meta = {"dataset_id": "d", "document_name": f"doc{i}", "segment_id": f"s{i}"}
    if score is not None:
        meta["score"] = score
    return {
        "metadata": meta,
        "title": f"doc{i}",
        "files": [],
        "content": text,
        "summary": None,
        **extra,
    }


ITEMS = [kr_item(t, i) for i, t in enumerate(A + B)]


def build_tool(monkeypatch, transport, session=None):
    monkeypatch.setattr(
        tool_module,
        "_client_factory",
        lambda creds: EmeansClient.from_credentials(creds, transport=transport),
    )
    tool = EmeansDiversify.from_credentials(
        {"sidecar_url": "http://emeans-server:8000", "api_key": "k"}, user_id="u"
    )
    tool.session = session or make_stub_session()
    return tool


def collect(tool, params):
    variables, texts = {}, []
    for m in tool._invoke(params):
        if m.type.value == "variable":
            variables[m.message.variable_name] = m.message.variable_value
        elif m.type.value == "text":
            texts.append(m.message.text)
    return variables, texts


def base_params(**extra):
    return {"retrieval_results": ITEMS, "query": QUERY, "embedding_model": MODEL, **extra}


def test_cosine_cluster_end_to_end(monkeypatch, mock_transport, sidecar_requests):
    session = make_stub_session()
    tool = build_tool(monkeypatch, mock_transport, session=session)
    variables, texts = collect(tool, base_params(top_n=2, method="cluster"))
    result = variables["result"]
    assert len(result) == 2
    assert {r["content"][:5] for r in result} == {"alpha", "zebra"}
    scores = [r["metadata"]["score"] for r in result]
    assert scores == sorted(scores, reverse=True)
    for r in result:
        src = next(i for i in ITEMS if i["content"] == r["content"])
        assert set(r) == set(src)
        assert set(r["metadata"]) == set(src["metadata"]) | {"score"}
    assert variables["report"]["score_source"] == "cosine"
    assert texts == ["selected 2 of 8 documents (cluster, score: cosine)"]
    types = [c["input_type"].value for c in session.calls]
    assert types[0] == "query" and set(types[1:]) == {"document"}
    assert session.calls[0]["texts"] == [QUERY]
    body = json.loads(sidecar_requests[-1].content)
    assert "texts" not in body and body["scores"] is None and body["lambda"] == 0.5


def test_empty_input_makes_no_calls(monkeypatch, mock_transport, sidecar_requests):
    session = make_stub_session()
    tool = build_tool(monkeypatch, mock_transport, session=session)
    for empty in ([], None):
        variables, _ = collect(tool, base_params(retrieval_results=empty))
        assert variables["result"] == [] and variables["report"]["n_input"] == 0
    assert session.calls == [] and sidecar_requests == []


def test_blank_query(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    with pytest.raises(DiversifyInputError, match="`query` is empty"):
        collect(tool, base_params(query="  "))


RERANK = {
    "provider": "tei",
    "model": "bge-reranker",
    "model_type": "rerank",
    "type": "model-selector",
}


def test_rerank_model_config_validates_with_real_sdk_class():
    from dify_plugin.entities.model.rerank import RerankModelConfig

    cfg = RerankModelConfig(**RERANK, top_n=8, score_threshold=tool_module.RERANK_SCORE_FLOOR)
    assert cfg.model == "bge-reranker" and cfg.score_threshold == -1e9
    assert tool_module.RERANK_SCORE_FLOOR == -1e9


def test_rerank_scores_become_relevance(monkeypatch, mock_transport, sidecar_requests):
    session = make_stub_session()
    session.rerank_scorer = lambda i: 10.0 - i
    items = [kr_item(t, i, score=0.5) for i, t in enumerate(A + B)]
    tool = build_tool(monkeypatch, mock_transport, session=session)
    variables, texts = collect(
        tool, base_params(retrieval_results=items, rerank_model=RERANK, top_n=0)
    )
    assert len(session.rerank_calls) == 1
    call = session.rerank_calls[0]
    assert call["query"] == QUERY and len(call["docs"]) == 8
    assert call["model_config"].top_n == 8
    assert call["model_config"].score_threshold == -1e9
    body = json.loads(sidecar_requests[-1].content)
    assert body["scores"] == [10.0 - i for i in range(8)]
    result = variables["result"]
    assert [r["metadata"]["score"] for r in result] == [10.0 - i for i in range(8)]
    assert all(r["metadata"]["original_score"] == 0.5 for r in result)
    assert variables["report"]["score_source"] == "rerank"
    assert "score: rerank" in texts[0]


def test_rerank_missing_docs_rank_last(monkeypatch, mock_transport):
    session = make_stub_session()
    session.rerank_keep = {0, 1, 2, 3, 4, 5}
    session.rerank_scorer = lambda i: 5.0 - i
    tool = build_tool(monkeypatch, mock_transport, session=session)
    variables, _ = collect(tool, base_params(rerank_model=RERANK, top_n=0))
    assert variables["report"]["rerank_missing"] == 2
    scores = [r["metadata"]["score"] for r in variables["result"]]
    assert scores[-2:] == [-1.0, -1.0] and scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("empty", [None, {}])
def test_no_rerank_call_when_unset(monkeypatch, mock_transport, empty):
    session = make_stub_session()
    tool = build_tool(monkeypatch, mock_transport, session=session)
    collect(tool, base_params(rerank_model=empty))
    assert session.rerank_calls == []


def test_retrieval_scores_used_when_all_present(monkeypatch, mock_transport, sidecar_requests):
    items = [kr_item(t, i, score=0.9 - i * 0.05) for i, t in enumerate(A + B)]
    tool = build_tool(monkeypatch, mock_transport)
    variables, _ = collect(tool, base_params(retrieval_results=items, top_n=0))
    body = json.loads(sidecar_requests[-1].content)
    assert body["scores"] == pytest.approx([0.9 - i * 0.05 for i in range(8)])
    assert variables["report"]["score_source"] == "retrieval"
    assert "original_score" not in variables["result"][0]["metadata"]
    assert [r["content"] for r in variables["result"]] == A + B


def test_partial_retrieval_scores_fall_back_to_cosine(
    monkeypatch, mock_transport, sidecar_requests
):
    items = [kr_item(t, i, score=0.9 if i < 3 else None) for i, t in enumerate(A + B)]
    tool = build_tool(monkeypatch, mock_transport)
    variables, _ = collect(tool, base_params(retrieval_results=items, top_n=3))
    assert json.loads(sidecar_requests[-1].content)["scores"] is None
    assert variables["report"]["score_source"] == "cosine"
    assert variables["report"]["partial_scores"] is True
    with_score = [r for r in variables["result"] if "original_score" in r["metadata"]]
    assert all(r["metadata"]["original_score"] == 0.9 for r in with_score)


def test_rerank_error_is_sanitised(monkeypatch, mock_transport):
    session = make_stub_session()
    session.rerank_error = ValueError("provider said secret-token")
    tool = build_tool(monkeypatch, mock_transport, session=session)
    with pytest.raises(RuntimeError) as ei:
        collect(tool, base_params(rerank_model=RERANK))
    assert str(ei.value) == "emeans_diversify failed: ValueError"


def test_embedding_error_passes_through(monkeypatch, mock_transport):
    from emeans_tools_lib.batching import EmbeddingError

    def boom(texts):
        raise RuntimeError("down")

    tool = build_tool(monkeypatch, mock_transport, session=make_stub_session(boom))
    with pytest.raises(EmbeddingError):
        collect(tool, base_params())


def test_top_n_zero_returns_all_sorted(monkeypatch, mock_transport, sidecar_requests):
    tool = build_tool(monkeypatch, mock_transport)
    for raw in (0, None, ""):
        variables, _ = collect(tool, base_params(top_n=raw))
        assert len(variables["result"]) == 8
        assert json.loads(sidecar_requests[-1].content)["top_n"] is None
    scores = [r["metadata"]["score"] for r in variables["result"]]
    assert scores == sorted(scores, reverse=True)


def test_top_n_default_and_larger_than_n(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    variables, _ = collect(tool, base_params())
    assert len(variables["result"]) == 5
    variables, _ = collect(tool, base_params(top_n=50))
    assert len(variables["result"]) == 8


def test_single_document(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    variables, _ = collect(tool, base_params(retrieval_results=ITEMS[:1], top_n=3))
    assert [r["content"] for r in variables["result"]] == [A[0]]


def test_mmr_lambda_forwarded(monkeypatch, mock_transport, sidecar_requests):
    tool = build_tool(monkeypatch, mock_transport)
    variables, texts = collect(tool, base_params(method="mmr", top_n=3, **{"lambda": 0.3}))
    body = json.loads(sidecar_requests[-1].content)
    assert body["method"] == "mmr" and body["lambda"] == 0.3
    assert len(variables["result"]) == 3 and "(mmr," in texts[0]


def test_invalid_method(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    with pytest.raises(DiversifyInputError, match="`method` must be one of"):
        collect(tool, base_params(method="bogus"))
