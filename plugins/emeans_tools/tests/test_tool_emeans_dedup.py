import json

import httpx
import pytest

from emeans_tools_lib.batching import EmbeddingError
from emeans_tools_lib.client import EmeansClient, SidecarAuthError
from emeans_tools_lib.dedup_flow import DedupInputError
from tests.fakes import make_mock_transport, make_sidecar_handler, make_stub_session
from tools import emeans_dedup as tool_module
from tools.emeans_dedup import EmeansDedup
from tools.emeans_dedup_parent_child import EmeansDedupParentChild

MODEL = {
    "provider": "tei",
    "model": "bge-small",
    "model_type": "text-embedding",
    "type": "model-selector",
}


def build_tool(monkeypatch, transport, key="k", session=None, cls=EmeansDedup):
    monkeypatch.setattr(
        tool_module,
        "_client_factory",
        lambda creds: EmeansClient.from_credentials(creds, transport=transport),
    )
    tool = cls.from_credentials(
        {"sidecar_url": "http://emeans-server:8000", "api_key": key}, user_id="u"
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


def test_general_dedup_end_to_end(monkeypatch, mock_transport):
    session = make_stub_session()
    tool = build_tool(monkeypatch, mock_transport, session=session)
    variables, texts = collect(
        tool,
        {
            "chunks": ["alpha text", "beta text", "alpha text!"],
            "embedding_model": MODEL,
            "threshold": 0.95,
        },
    )
    assert variables["result"] == ["alpha text", "beta text"]
    dropped = variables["report"]["dropped"]
    assert len(dropped) == 1
    assert dropped[0]["index"] == 2 and dropped[0]["kept_index"] == 0
    assert dropped[0]["reason"] == "semantic"
    assert any("dropped 1 of 3" in t for t in texts)
    assert session.calls
    for call in session.calls:
        assert call["input_type"].value == "document"
        assert len(call["texts"]) <= 32


def test_no_input_names_both_params(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    with pytest.raises(DedupInputError) as ei:
        collect(tool, {"embedding_model": MODEL})
    assert "`chunks`" in str(ei.value)


def test_auth_error_does_not_leak_key(monkeypatch):
    transport = make_mock_transport(make_sidecar_handler("right-key"))
    tool = build_tool(monkeypatch, transport, key="s3cret-key")
    with pytest.raises(SidecarAuthError) as ei:
        collect(tool, {"chunks": ["a one", "b two"], "embedding_model": MODEL})
    assert str(ei.value).startswith("API key rejected")
    assert "s3cret-key" not in str(ei.value)


def test_unexpected_error_is_sanitised(monkeypatch):
    def boom(request):
        raise ValueError("secret header Authorization: Bearer s3cret-key")

    tool = build_tool(monkeypatch, httpx.MockTransport(boom), key="s3cret-key")
    with pytest.raises(RuntimeError) as ei:
        collect(tool, {"chunks": ["a one", "b two"], "embedding_model": MODEL})
    assert "s3cret-key" not in str(ei.value)
    assert "ValueError" in str(ei.value)


def build_pc(monkeypatch, transport, session=None):
    return build_tool(monkeypatch, transport, session=session, cls=EmeansDedupParentChild)


PAIRS = [
    {"parent_content": "P0 intro", "child_contents": ["alpha text", "beta words"]},
    {"parent_content": "P1 other", "child_contents": ["Alpha Text", "gamma stuff"]},
]


def test_parent_child_tool_child_level(monkeypatch, mock_transport):
    session = make_stub_session()
    tool = build_pc(monkeypatch, mock_transport, session=session)
    variables, texts = collect(
        tool,
        {
            "parent_child_chunks": {"parent_mode": "paragraph", "parent_child_chunks": PAIRS},
            "embedding_model": MODEL,
            "dedup_level": "child",
        },
    )
    result = variables["result"]
    assert result["parent_mode"] == "paragraph"
    assert result["parent_child_chunks"][1]["child_contents"] == ["gamma stuff"]
    assert variables["report"]["level"] == "child"
    assert any("dropped 1 of 4 children" in t for t in texts)
    assert session.calls and all(c["input_type"].value == "document" for c in session.calls)


def test_parent_child_tool_defaults_to_parent_level(monkeypatch, mock_transport):
    tool = build_pc(monkeypatch, mock_transport)
    variables, _ = collect(
        tool,
        {
            "parent_child_chunks": {"parent_mode": "paragraph", "parent_child_chunks": PAIRS},
            "embedding_model": MODEL,
        },
    )
    assert variables["report"]["level"] == "parent"
    assert variables["result"]["parent_child_chunks"] == PAIRS


def test_parent_child_tool_missing_input(monkeypatch, mock_transport):
    tool = build_pc(monkeypatch, mock_transport)
    with pytest.raises(DedupInputError, match="`parent_child_chunks`"):
        collect(tool, {"embedding_model": MODEL})


def test_both_tools_are_single_tool_subclasses():
    assert EmeansDedup.kind == "general" and EmeansDedupParentChild.kind == "parent_child"


def test_max_chunks_enforced_before_embedding(monkeypatch, mock_transport):
    session = make_stub_session()
    tool = build_tool(monkeypatch, mock_transport, session=session)
    with pytest.raises(DedupInputError) as ei:
        collect(
            tool,
            {"chunks": [f"c{i}" for i in range(2001)], "embedding_model": MODEL},
        )
    assert str(ei.value).startswith("Document has 2001 chunks, above max_chunks=2000.")
    assert session.calls == []
    # a lower explicit max_chunks is honoured
    with pytest.raises(DedupInputError, match="max_chunks=3"):
        collect(tool, {"chunks": ["a", "b", "c", "d"], "embedding_model": MODEL, "max_chunks": 3})


def test_embedding_error_surfaces(monkeypatch, mock_transport):
    def bad(texts):
        raise ValueError("provider says no")

    tool = build_tool(monkeypatch, mock_transport, session=make_stub_session(bad))
    with pytest.raises(EmbeddingError, match=r"Embedding model call failed \(ValueError\)"):
        collect(tool, {"chunks": ["a one", "b two"], "embedding_model": MODEL})


def _dedup_methods(requests):
    return [json.loads(r.content)["method"] for r in requests if r.url.path == "/dedup"]


def test_general_tool_forwards_method(monkeypatch):
    requests: list = []
    transport = make_mock_transport(make_sidecar_handler("k", requests))
    tool = build_tool(monkeypatch, transport)
    params = {"chunks": ["alpha text", "beta text"], "embedding_model": MODEL}
    variables, texts = collect(tool, {**params, "method": "hybrid"})
    assert variables["report"]["method"] == "hybrid"
    assert texts[-1].endswith("; method hybrid")
    collect(tool, params)
    collect(tool, {**params, "method": ""})
    assert _dedup_methods(requests) == ["hybrid", "auto", "auto"]


def test_parent_child_tool_forwards_method(monkeypatch):
    requests: list = []
    transport = make_mock_transport(make_sidecar_handler("k", requests))
    tool = build_tool(monkeypatch, transport, cls=EmeansDedupParentChild)
    for level in ("parent", "child"):
        variables, _ = collect(
            tool,
            {
                "parent_child_chunks": {"parent_mode": "paragraph", "parent_child_chunks": PAIRS},
                "embedding_model": MODEL,
                "dedup_level": level,
                "method": "hybrid",
            },
        )
        assert variables["report"]["method"] == "hybrid"
    assert _dedup_methods(requests) == ["hybrid", "hybrid"]


def test_general_tool_reports_auto_reason(monkeypatch):
    transport = make_mock_transport(make_sidecar_handler("k", []))
    tool = build_tool(monkeypatch, transport)
    params = {"chunks": ["alpha text", "beta text"], "embedding_model": MODEL}
    assert collect(tool, params)[0]["report"]["auto_reason"] == "cpu_backend"
    assert collect(tool, {**params, "method": ""})[0]["report"]["auto_reason"] == "cpu_backend"
    variables, _ = collect(tool, {**params, "method": "hybrid"})
    assert "auto_reason" not in variables["report"]


def test_parent_child_tool_reports_auto_reason(monkeypatch):
    transport = make_mock_transport(make_sidecar_handler("k", []))
    tool = build_tool(monkeypatch, transport, cls=EmeansDedupParentChild)
    for level in ("parent", "child"):
        params = {
            "parent_child_chunks": {"parent_mode": "paragraph", "parent_child_chunks": PAIRS},
            "embedding_model": MODEL,
            "dedup_level": level,
        }
        assert collect(tool, params)[0]["report"]["auto_reason"] == "cpu_backend"
        variables, _ = collect(tool, {**params, "method": "hybrid"})
        assert "auto_reason" not in variables["report"]


def test_invalid_method_rejected(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    with pytest.raises(DedupInputError, match="`method` must be auto, exact or hybrid."):
        collect(tool, {"chunks": ["a", "b"], "embedding_model": MODEL, "method": "fast"})
