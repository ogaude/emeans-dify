import json

import httpx
import pytest

from emeans_tools_lib.client import (
    EmeansClient,
    SidecarAuthError,
    SidecarConnectionError,
    SidecarHTTPError,
    SidecarRedirectError,
    SidecarTimeoutError,
)
from emeans_tools_lib.dedup_flow import DedupInputError, detect_input, run_dedup
from emeans_tools_lib.packing import pack_f32
from tests.fakes import fake_embed, make_mock_transport, make_sidecar_handler


def client(transport, key="k"):
    return EmeansClient("http://emeans-server:8000", key, transport=transport)


def test_detect_general():
    inp = detect_input(["a", "b"], None)
    assert inp.kind == "general" and inp.general == ["a", "b"]


def test_detect_parent_child():
    pcc = {
        "parent_mode": "paragraph",
        "parent_child_chunks": [{"parent_content": "p", "child_contents": []}],
    }
    inp = detect_input(None, pcc)
    assert inp.kind == "parent_child" and inp.parent_mode == "paragraph"


@pytest.mark.parametrize(
    "chunks,pcc",
    [
        (None, None),
        ([], {}),
        ([], None),
        (None, {}),
        (["a"], {"parent_mode": "paragraph", "parent_child_chunks": [{"parent_content": "p"}]}),
    ],
)
def test_detect_invalid(chunks, pcc):
    with pytest.raises(DedupInputError) as ei:
        detect_input(chunks, pcc)
    assert "exactly one of `chunks`" in str(ei.value)
    assert "`parent_child_chunks`" in str(ei.value)


def test_detect_json_string():
    assert detect_input(json.dumps(["a", "b"]), None).general == ["a", "b"]


def test_run_dedup_general():
    transport = make_mock_transport(make_sidecar_handler("k"))
    out = run_dedup(
        detect_input(["alpha text", "beta text", "alpha text!"], None),
        embed_fn=fake_embed,
        client=client(transport),
        threshold=0.95,
    )
    assert out.result == ["alpha text", "beta text"]
    assert out.report["n_input"] == 3 and out.report["n_kept"] == 2
    assert out.report["threshold"] == 0.95
    assert out.report["dropped"][0]["index"] == 2
    assert out.report["dropped"][0]["kept_index"] == 0
    assert out.report["dropped"][0]["reason"] == "semantic"
    assert out.summary == "dropped 1 of 3 chunks at 0.95 (0 exact, 1 semantic); method exact"


def test_run_dedup_parent_child_drops_children_with_parent():
    pairs = [
        {"parent_content": "alpha text", "child_contents": ["a1", "a2"]},
        {"parent_content": "beta text", "child_contents": ["b1"]},
        {"parent_content": "Alpha text!", "child_contents": ["a3"]},
    ]
    pcc = {"parent_mode": "paragraph", "parent_child_chunks": pairs}
    out = run_dedup(
        detect_input(None, pcc),
        embed_fn=fake_embed,
        client=client(make_mock_transport(make_sidecar_handler("k"))),
        threshold=0.95,
    )
    assert out.result == {"parent_mode": "paragraph", "parent_child_chunks": pairs[:2]}
    assert out.report["dropped"][0]["index"] == 2
    assert out.summary == "dropped 1 of 3 parents at 0.95 (0 exact, 1 semantic); method exact"


def test_probe_then_batches_of_32():
    sizes = []

    def embed(batch):
        sizes.append(len(batch))
        return fake_embed(batch)

    texts = [f"distinct chunk number {i} with words {i * 7}" for i in range(70)]
    run_dedup(
        detect_input(texts, None),
        embed_fn=embed,
        client=client(make_mock_transport(make_sidecar_handler("k"))),
        threshold=0.999,
    )
    assert sizes == [8, 32, 30]


def test_single_element_skips_embedding_and_sidecar():
    def no_embed(batch):
        raise AssertionError("must not embed")

    out = run_dedup(
        detect_input(["only"], None),
        embed_fn=no_embed,
        client=None,
        threshold=0.95,  # type: ignore[arg-type]
    )
    assert out.result == ["only"]


def test_embedding_count_mismatch():
    with pytest.raises(RuntimeError, match="returned 1 vectors for 2 texts"):
        run_dedup(
            detect_input(["a", "b"], None),
            embed_fn=lambda b: [[1.0, 0.0]],
            client=client(make_mock_transport(make_sidecar_handler("k"))),
            threshold=0.95,
        )


def test_client_sends_bearer_and_wire_payload():
    seen = []
    c = client(make_mock_transport(make_sidecar_handler("k", seen)))
    packed = pack_f32([[1.0, 0.0], [0.0, 1.0]])
    c.dedup(packed, 0.9)
    req = seen[0]
    assert req.headers["authorization"] == "Bearer k"
    body = json.loads(req.content)
    assert body == {"vectors": packed.to_wire(), "threshold": 0.9, "method": "auto"}


def test_client_auth_error_hides_key():
    c = client(make_mock_transport(make_sidecar_handler("right")), key="s3cret-key")
    with pytest.raises(SidecarAuthError) as ei:
        c.health()
    assert "API key rejected" in str(ei.value)
    assert "s3cret-key" not in str(ei.value)


def test_client_http_error_envelope():
    def h(request):
        return httpx.Response(500, json={"error": {"code": "internal", "message": "boom"}})

    with pytest.raises(SidecarHTTPError) as ei:
        client(httpx.MockTransport(h)).health()
    assert ei.value.status == 500 and ei.value.code == "internal"
    assert "boom" in str(ei.value)


def test_client_connect_and_timeout():
    def conn(request):
        raise httpx.ConnectError("refused http://u:pw@x")

    def to(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(SidecarConnectionError) as ei:
        client(httpx.MockTransport(conn)).health()
    assert "pw" not in str(ei.value) and "emeans-server:8000" in str(ei.value)
    with pytest.raises(SidecarTimeoutError):
        client(httpx.MockTransport(to)).health()


def test_client_does_not_follow_redirects():
    def h(request):
        return httpx.Response(302, headers={"location": "http://evil/"})

    with pytest.raises(SidecarRedirectError):
        client(httpx.MockTransport(h)).health()


def sidecar(seen=None):
    return client(make_mock_transport(make_sidecar_handler("k", seen)))


def recording_embed(log):
    def embed(batch):
        log.extend(batch)
        return fake_embed(batch)

    return embed


def test_exact_dups_never_embedded_and_blanks_pass_through():
    texts = ["Alpha text", "  ", "alpha   TEXT", "beta words", "", "alpha text!"]
    embedded: list[str] = []
    out = run_dedup(
        detect_input(texts, None),
        embed_fn=recording_embed(embedded),
        client=sidecar(),
        threshold=0.95,
    )
    assert embedded == ["Alpha text", "beta words", "alpha text!"]
    assert out.result == ["Alpha text", "  ", "beta words", ""]
    by_index = {d["index"]: d for d in out.report["dropped"]}
    assert by_index[2]["reason"] == "exact" and by_index[2]["similarity"] == 1.0
    assert by_index[2]["kept_index"] == 0
    assert by_index[5]["reason"] == "semantic" and by_index[5]["kept_index"] == 0
    assert out.report["n_blank"] == 2 and out.report["n_exact"] == 1
    assert out.report["n_semantic"] == 1 and out.report["n_dropped"] == 2
    assert out.summary == (
        "dropped 2 of 6 chunks at 0.95 (1 exact, 1 semantic); 2 blank chunks kept untouched; method exact"
    )


def test_preview_is_first_80_original_chars():
    long = "Z" * 100
    out = run_dedup(
        detect_input([long, long.lower()], None),
        embed_fn=fake_embed,
        client=sidecar(),
        threshold=0.95,
    )
    assert out.report["dropped"][0]["preview"] == "z" * 80 + "\u2026"
    short = run_dedup(
        detect_input(["Hello", "hello"], None), embed_fn=fake_embed, client=sidecar(), threshold=0.9
    )
    assert short.report["dropped"][0]["preview"] == "hello"


PAIRS = [
    {"parent_content": "P0 intro", "child_contents": ["alpha text", "beta words"]},
    {"parent_content": "P1 other", "child_contents": ["Alpha Text", "gamma stuff"]},
    {"parent_content": "P2 third", "child_contents": ["ALPHA text", "beta  WORDS"]},
    {"parent_content": "P3 empty", "child_contents": []},
]


def test_child_level_cross_parent():
    out = run_dedup(
        detect_input(None, {"parent_mode": "paragraph", "parent_child_chunks": PAIRS}),
        embed_fn=fake_embed,
        client=sidecar(),
        threshold=0.95,
        dedup_level="child",
    )
    assert out.result["parent_mode"] == "paragraph"
    parents = out.result["parent_child_chunks"]
    assert [p["parent_content"] for p in parents] == ["P0 intro", "P1 other", "P3 empty"]
    assert parents[0]["child_contents"] == ["alpha text", "beta words"]
    assert parents[1]["child_contents"] == ["gamma stuff"]
    assert out.report["dropped_parents"] == [{"parent_index": 2, "reason": "no_children_left"}]
    assert out.report["level"] == "child" and out.report["n_input"] == 6
    d = {e["index"]: e for e in out.report["dropped"]}
    assert d[2]["parent_index"] == 1 and d[2]["kept_index"] == 0
    assert d[4]["parent_index"] == 2 and d[5]["kept_index"] == 1
    assert "2 parents" not in out.summary and "1 parents removed" in out.summary


def test_parent_level_reports_dropped_parents():
    pairs = [
        {"parent_content": "alpha text", "child_contents": ["a"]},
        {"parent_content": "Alpha  Text", "child_contents": ["b"]},
    ]
    out = run_dedup(
        detect_input(None, {"parent_mode": "paragraph", "parent_child_chunks": pairs}),
        embed_fn=fake_embed,
        client=sidecar(),
        threshold=0.95,
    )
    assert out.result["parent_child_chunks"] == pairs[:1]
    assert out.report["dropped_parents"] == [{"parent_index": 1, "reason": "duplicate_parent"}]


def test_full_doc_parent_level_is_untouched():
    pairs = [{"parent_content": "whole doc", "child_contents": ["a", "b"]}]

    def no_embed(batch):
        raise AssertionError("must not embed")

    out = run_dedup(
        detect_input(None, {"parent_mode": "full_doc", "parent_child_chunks": pairs}),
        embed_fn=no_embed,
        client=None,  # type: ignore[arg-type]
        threshold=0.95,
    )
    assert out.result["parent_child_chunks"] == pairs
    assert "full_doc: only one parent; use child level" in out.summary


def test_report_cap_and_truncated():
    texts = ["same text"] * 1001
    out = run_dedup(
        detect_input(texts, None),
        embed_fn=fake_embed,
        client=sidecar(),
        threshold=0.95,
        max_chunks=2000,
    )
    assert len(out.report["dropped"]) == 200
    assert out.report["truncated"] == 1000 - 200
    assert out.report["n_dropped"] == 1000
    assert len(json.dumps(out.report)) < 64_000
    assert out.summary.startswith("dropped 1000 of 1001 chunks")


def test_kept_text_is_byte_identical():
    texts = ["  Keep ME  \n", "other\u00e9", "OTHER\u00e9"]
    out = run_dedup(
        detect_input(texts, None), embed_fn=fake_embed, client=sidecar(), threshold=0.95
    )
    assert out.result == texts[:2]


def test_max_chunks_fails_before_embedding():
    def no_embed(batch):
        raise AssertionError("must not embed")

    with pytest.raises(DedupInputError) as ei:
        run_dedup(
            detect_input(["a"] * 11, None),
            embed_fn=no_embed,
            client=None,  # type: ignore[arg-type]
            threshold=0.95,
            max_chunks=10,
        )
    assert str(ei.value) == (
        "Document has 11 chunks, above max_chunks=10. "
        "Raise max_chunks (up to 5000) or split the document."
    )


def test_output_size_guard():
    with pytest.raises(DedupInputError, match="Estimated output size .* limit of 100 bytes"):
        run_dedup(
            detect_input(["x" * 200, "y" * 200], None),
            embed_fn=fake_embed,
            client=sidecar(),
            threshold=0.99,
            max_output_bytes=100,
        )


def test_expect_narrows_hint():
    with pytest.raises(DedupInputError, match="into `chunks`"):
        detect_input(None, None, expect="general")
    with pytest.raises(DedupInputError, match="into `parent_child_chunks`"):
        detect_input(None, None, expect="parent_child")


def _sent_methods(requests):
    return [json.loads(r.content).get("method") for r in requests if r.url.path == "/dedup"]


def test_run_dedup_forwards_hybrid_and_reports_method():
    requests: list = []
    transport = make_mock_transport(make_sidecar_handler("k", requests))
    out = run_dedup(
        detect_input(["alpha text", "beta text", "alpha text!"], None),
        embed_fn=fake_embed,
        client=client(transport),
        threshold=0.95,
        method="hybrid",
    )
    assert _sent_methods(requests) == ["hybrid"]
    assert out.report["method"] == "hybrid" and out.report["method_requested"] == "hybrid"
    assert out.summary.endswith("; method hybrid")


def test_run_dedup_default_method_is_auto():
    requests: list = []
    transport = make_mock_transport(make_sidecar_handler("k", requests))
    out = run_dedup(
        detect_input(["alpha text", "beta text"], None),
        embed_fn=fake_embed,
        client=client(transport),
        threshold=0.95,
    )
    assert _sent_methods(requests) == ["auto"]
    assert out.report["method"] == "exact" and out.report["method_requested"] == "auto"
    assert out.report["auto_reason"] == "cpu_backend"
    assert "auto_reason" not in out.summary and "cpu_backend" not in out.summary
    assert out.summary.endswith("; method exact")


@pytest.mark.parametrize("method", ["exact", "hybrid"])
def test_run_dedup_explicit_method_has_no_auto_reason(method):
    transport = make_mock_transport(make_sidecar_handler("k", []))
    out = run_dedup(
        detect_input(["alpha text", "beta text"], None),
        embed_fn=fake_embed,
        client=client(transport),
        threshold=0.95,
        method=method,
    )
    assert "auto_reason" not in out.report


def test_run_dedup_older_sidecar_without_auto_reason():
    inner = make_sidecar_handler("k", [])

    def handler(request):
        resp = inner(request)
        if request.url.path != "/dedup":
            return resp
        body = json.loads(resp.content)
        body["meta"].pop("auto_reason", None)
        return httpx.Response(resp.status_code, json=body)

    out = run_dedup(
        detect_input(["alpha text", "beta text"], None),
        embed_fn=fake_embed,
        client=client(make_mock_transport(handler)),
        threshold=0.95,
    )
    assert out.report["method"] == "exact"
    assert "auto_reason" not in out.report


def test_run_dedup_no_sidecar_call_reports_method_none():
    requests: list = []
    transport = make_mock_transport(make_sidecar_handler("k", requests))
    out = run_dedup(
        detect_input(["only one"], None),
        embed_fn=fake_embed,
        client=client(transport),
        threshold=0.95,
        method="hybrid",
    )
    assert _sent_methods(requests) == []
    assert out.report["method"] == "none" and "method" not in out.summary
    assert "auto_reason" not in out.report
    assert "auto_reason" not in out.report
    full_doc = {
        "parent_mode": "full_doc",
        "parent_child_chunks": [{"parent_content": "p", "child_contents": ["c"]}],
    }
    out = run_dedup(
        detect_input(None, full_doc),
        embed_fn=fake_embed,
        client=client(transport),
        threshold=0.95,
    )
    assert out.report["method"] == "none" and "method" not in out.summary
    assert "auto_reason" not in out.report
