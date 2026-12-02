import json
from pathlib import Path

import pytest
from dify_plugin import Tool
from dify_plugin.core.utils.class_loader import load_single_subclass_from_source

from emeans_tools_lib.client import EmeansClient
from emeans_tools_lib.dedup_flow import DedupInputError
from tests.fakes import make_stub_session
from tools import emeans_cluster as tool_module
from tools.emeans_cluster import EmeansCluster
from tools.emeans_cluster_parent_child import EmeansClusterParentChild

MODEL = {
    "provider": "tei",
    "model": "bge-small",
    "model_type": "text-embedding",
    "type": "model-selector",
}

A = ["alpha alpha alpha one", "alpha alpha alpha two", "alpha alpha alpha six"]
B = ["zebra quux quux one", "zebra quux quux two", "zebra quux quux six"]
INTERLEAVED = [A[0], B[0], A[1], B[1], A[2], B[2]]


def build_tool(monkeypatch, transport, session=None, cls=EmeansCluster):
    monkeypatch.setattr(
        tool_module,
        "_client_factory",
        lambda creds: EmeansClient.from_credentials(creds, transport=transport),
    )
    tool = cls.from_credentials(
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


def test_reorder_end_to_end(monkeypatch, mock_transport, sidecar_requests):
    session = make_stub_session()
    tool = build_tool(monkeypatch, mock_transport, session=session)
    variables, texts = collect(tool, {"chunks": INTERLEAVED, "embedding_model": MODEL, "k": 2})
    assert variables["result"] == [A[0], A[1], A[2], B[0], B[1], B[2]]
    assert variables["labels"] == [0, 0, 0, 1, 1, 1]
    assert variables["cluster_sizes"] == [3, 3]
    assert len(variables["clusters"]["clusters"]) == 2
    assert texts == ["6 chunks -> 2 clusters (reorder)"]
    assert session.calls
    assert all(c["input_type"].value == "document" for c in session.calls)
    body = json.loads(sidecar_requests[-1].content)
    assert body["k"] == 2 and "target_cluster_size" not in body and "texts" not in body
    for text in variables["result"]:
        assert not text.startswith("[")  # labels never enter chunk text


def test_default_sends_target_cluster_size_only(monkeypatch, mock_transport, sidecar_requests):
    tool = build_tool(monkeypatch, mock_transport)
    variables, _ = collect(tool, {"chunks": INTERLEAVED, "embedding_model": MODEL})
    body = json.loads(sidecar_requests[-1].content)
    assert body["target_cluster_size"] == 10 and "k" not in body
    assert variables["cluster_sizes"] == [6]
    assert variables["result"] == INTERLEAVED


def test_exact_duplicates_embedded_once_same_label(monkeypatch, mock_transport):
    session = make_stub_session()
    tool = build_tool(monkeypatch, mock_transport, session=session)
    chunks = [A[0], B[0], A[0], B[1]]
    variables, _ = collect(tool, {"chunks": chunks, "embedding_model": MODEL, "k": 2})
    embedded = [t for c in session.calls for t in c["texts"]]
    assert embedded.count(A[0]) == 1
    assert variables["result"] == [A[0], A[0], B[0], B[1]]
    assert variables["labels"] == [0, 0, 1, 1]


def test_representatives_mode_through_tool(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    variables, texts = collect(
        tool,
        {"chunks": INTERLEAVED, "embedding_model": MODEL, "k": 2, "mode": "representatives"},
    )
    assert len(variables["result"]) == 2
    assert len(variables["clusters"]["dropped"]) == 4
    assert "kept 2 representatives (closest)" in texts[0]


@pytest.mark.parametrize(
    ("params", "name"),
    [({"mode": "bogus"}, "mode"), ({"representative": "bogus"}, "representative")],
)
def test_invalid_select_values(monkeypatch, mock_transport, params, name):
    tool = build_tool(monkeypatch, mock_transport)
    with pytest.raises(DedupInputError, match=f"`{name}` must be one of"):
        collect(tool, {"chunks": INTERLEAVED, "embedding_model": MODEL, **params})


def test_missing_input(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    with pytest.raises(DedupInputError, match="`chunks`"):
        collect(tool, {"embedding_model": MODEL})


PAIRS = [
    {"parent_content": A[0], "child_contents": ["a-child-1", "a-child-2"]},
    {"parent_content": B[0], "child_contents": ["b-child-1"]},
    {"parent_content": A[1], "child_contents": ["a-child-3"]},
    {"parent_content": B[1], "child_contents": ["b-child-2"]},
]


def build_pc(monkeypatch, transport, session=None):
    return build_tool(monkeypatch, transport, session=session, cls=EmeansClusterParentChild)


def pc_params(parent_mode="paragraph", **extra):
    return {
        "parent_child_chunks": {"parent_mode": parent_mode, "parent_child_chunks": PAIRS},
        "embedding_model": MODEL,
        **extra,
    }


def test_parent_child_reorder_keeps_children(monkeypatch, mock_transport):
    tool = build_pc(monkeypatch, mock_transport)
    variables, texts = collect(tool, pc_params(k=2))
    out = variables["result"]
    assert out["parent_mode"] == "paragraph"
    assert [p["parent_content"] for p in out["parent_child_chunks"]] == [A[0], A[1], B[0], B[1]]
    assert out["parent_child_chunks"][0]["child_contents"] == ["a-child-1", "a-child-2"]
    assert variables["labels"] == [0, 0, 1, 1]
    assert texts == ["4 parents -> 2 clusters (reorder)"]


def test_parent_child_representatives_drop_whole_pairs(monkeypatch, mock_transport):
    tool = build_pc(monkeypatch, mock_transport)
    variables, _ = collect(tool, pc_params(k=2, mode="representatives"))
    kept = variables["result"]["parent_child_chunks"]
    assert len(kept) == 2
    assert {p["parent_content"][:5] for p in kept} == {"alpha", "zebra"}


def test_parent_child_full_doc_has_no_sidecar_call(monkeypatch, mock_transport, sidecar_requests):
    session = make_stub_session()
    tool = build_pc(monkeypatch, mock_transport, session=session)
    variables, texts = collect(tool, pc_params("full_doc"))
    assert variables["result"]["parent_child_chunks"] == PAIRS
    assert sidecar_requests == [] and session.calls == []
    assert "full_doc" in texts[0]


def test_parent_child_missing_input(monkeypatch, mock_transport):
    tool = build_pc(monkeypatch, mock_transport)
    with pytest.raises(DedupInputError, match="`parent_child_chunks`"):
        collect(tool, {"embedding_model": MODEL})


def test_each_module_resolves_exactly_one_tool_subclass():
    root = Path(__file__).resolve().parent.parent
    for name, cls_name in [
        ("emeans_cluster", "EmeansCluster"),
        ("emeans_cluster_parent_child", "EmeansClusterParentChild"),
    ]:
        cls = load_single_subclass_from_source(
            module_name=f"tools.{name}",
            script_path=str(root / "tools" / f"{name}.py"),
            parent_type=Tool,
        )
        assert cls.__name__ == cls_name


def _threshold_body(monkeypatch, mock_transport, sidecar_requests, cls=EmeansCluster, **extra):
    tool = build_tool(monkeypatch, mock_transport, cls=cls)
    params = {"chunks": INTERLEAVED, "embedding_model": MODEL, **extra}
    if cls is EmeansClusterParentChild:
        params = {
            "parent_child_chunks": {
                "parent_mode": "paragraph",
                "parent_child_chunks": [
                    {"parent_content": t, "child_contents": [t]} for t in INTERLEAVED
                ],
            },
            "embedding_model": MODEL,
            **extra,
        }
    variables, _ = collect(tool, params)
    return json.loads(sidecar_requests[-1].content), variables


@pytest.mark.parametrize("value", [None, ""])
def test_unused_threshold_default(monkeypatch, mock_transport, sidecar_requests, value):
    extra = {} if value is None else {"unused_threshold": value}
    body, variables = _threshold_body(monkeypatch, mock_transport, sidecar_requests, **extra)
    assert body["unused_threshold"] == 0.1
    assert variables["clusters"]["unused_threshold"] == 0.1


@pytest.mark.parametrize("value", [0, "0", 0.0])
def test_unused_threshold_zero_is_preserved(monkeypatch, mock_transport, sidecar_requests, value):
    body, variables = _threshold_body(
        monkeypatch, mock_transport, sidecar_requests, unused_threshold=value
    )
    assert body["unused_threshold"] == 0.0
    assert variables["clusters"]["unused_threshold"] == 0.0


def test_unused_threshold_value_forwarded(monkeypatch, mock_transport, sidecar_requests):
    body, _ = _threshold_body(monkeypatch, mock_transport, sidecar_requests, unused_threshold=0.5)
    assert body["unused_threshold"] == 0.5


def test_unused_threshold_parent_child(monkeypatch, mock_transport, sidecar_requests):
    body, _ = _threshold_body(
        monkeypatch,
        mock_transport,
        sidecar_requests,
        cls=EmeansClusterParentChild,
        unused_threshold=0,
    )
    assert body["unused_threshold"] == 0.0


@pytest.mark.parametrize("value", [-0.1, 1, 1.5, "abc", "nan"])
def test_unused_threshold_invalid_rejected_before_sidecar(
    monkeypatch, mock_transport, sidecar_requests, value
):
    tool = build_tool(monkeypatch, mock_transport)
    with pytest.raises(DedupInputError, match="unused_threshold"):
        collect(tool, {"chunks": INTERLEAVED, "embedding_model": MODEL, "unused_threshold": value})
    assert not [r for r in sidecar_requests if r.url.path == "/cluster"]


def test_trained_flag_end_to_end(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    variables, texts = collect(tool, {"chunks": INTERLEAVED, "embedding_model": MODEL, "k": 2})
    assert variables["clusters"]["trained"] is True
    assert "no clustering" not in texts[0]
    for k in (6, 10):
        tool = build_tool(monkeypatch, mock_transport)
        variables, texts = collect(tool, {"chunks": INTERLEAVED, "embedding_model": MODEL, "k": k})
        assert variables["clusters"]["trained"] is False
        assert texts[0].endswith("k >= distinct chunk count (6): one per cluster, no clustering")


def test_trained_false_parent_child_end_to_end(monkeypatch, mock_transport):
    tool = build_pc(monkeypatch, mock_transport)
    variables, texts = collect(tool, pc_params(k=len(PAIRS)))
    assert variables["clusters"]["trained"] is False
    assert "; k >= distinct parent count (" in texts[0]
    assert texts[0].endswith("): one per cluster, no clustering")
