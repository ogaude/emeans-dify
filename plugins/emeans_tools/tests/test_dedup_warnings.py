"""Data-quality warnings of the dedup tools: spaceless chunks and collapsed embeddings."""

from emeans_tools_lib.client import EmeansClient
from emeans_tools_lib.dedup_flow import detect_input, run_dedup
from tests.fakes import (
    StubSession,
    fake_embed,
    make_mock_transport,
    make_sidecar_handler,
    make_stub_session,
)
from tests.test_tool_emeans_dedup import MODEL, build_tool, collect
from tools.emeans_dedup_parent_child import EmeansDedupParentChild


def spaceless(i: int) -> str:
    return f"Quartz{i}" + "ledgerhollowglacier" * 7


def collapsing_embed(texts):
    """Identical vector for every text starting with 'zz'; fake_embed for the rest."""
    base = fake_embed(texts)
    return [[1.0] + [0.0] * 63 if t.startswith("zz") else v for t, v in zip(texts, base)]


def run(chunks=None, pcc=None, embed=fake_embed, **kw):
    transport = make_mock_transport(make_sidecar_handler("k"))
    return run_dedup(
        detect_input(chunks, pcc),
        embed_fn=embed,
        client=EmeansClient("http://emeans-server:8000", "k", transport=transport),
        threshold=0.95,
        **kw,
    )


def test_no_warning_for_normal_chunks():
    out = run(["alpha text", "beta text", "gamma words here", "delta"])
    assert "warnings" not in out.report
    assert "warning" not in out.summary


def test_warning_spaceless_chunks():
    out = run([spaceless(i) for i in range(3)] + ["alpha text", "beta text", "gamma words"])
    (w,) = out.report["warnings"]
    assert w["code"] == "spaceless_chunks" and w["count"] == 3 and w["share"] == 0.5
    assert "removed" in w["message"] and "max chunk length" in w["message"]
    assert "; warning: 3 chunks (50%) no-space chunks over 100 characters" in out.summary


ZH = "这是一个关于向量检索和文本去重的段落，用于验证中文内容不会被误判为缺少空格。" * 5
JA = (
    "これはベクトル検索と重複排除についての段落であり、日本語の文章が誤検出されないことを確認します。"
    * 5
)
URL = "https://example.com/docs/" + "a-very-long-path-segment/" * 6 + "?q={i}"
B64 = "LXEWQrcmsEQBYnyp+6wy9chTD7GQPMTbAiWHF5IaSIGh/OQ2OFT/iIz/S454ddYAwmgjkEEqjPebN9CxEUiw+llOUZrkmTErKUM7fdipf/Bo3vy6l1W21dAOhMUk1nsG"  # sha256 digests, base64 encoded
HEX = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08" * 2
MIXED = "Vector search keeps the most relevant passages 向量检索保持相关 and drops near duplicates"


def _only_spaceless(maker):
    chunks = [maker(i) for i in range(3)] + ["alpha text", "beta text", "gamma words"]
    return run(chunks).report.get("warnings", [])


def test_cjk_prose_is_not_spaceless():
    assert len(ZH) > 100 and len(JA) > 100
    assert _only_spaceless(lambda i: ZH + str(i) + "。") == []
    assert _only_spaceless(lambda i: JA + str(i) + "。") == []


def test_unbroken_ascii_letters_are_spaceless():
    run_on = "quartzledgerhollowglacier" * 6
    (w,) = _only_spaceless(lambda i: run_on + "xyz"[i % 3] * (i + 1))
    assert w["code"] == "spaceless_chunks" and w["count"] == 3


def test_urls_base64_and_hex_are_not_spaceless():
    assert _only_spaceless(lambda i: URL.format(i=i)) == []
    assert _only_spaceless(lambda i: B64 + str(i)) == []
    assert _only_spaceless(lambda i: HEX + str(i)) == []


def test_mixed_cjk_among_english_has_no_spaceless_warning():
    text = MIXED + ", so each chunk reads naturally in both languages and stays well apart."
    assert len(text) > 100
    assert _only_spaceless(lambda i: f"{text} {i}") == []
    # Without whitespace, 10 CJK characters among 90 English letters is below the letter-share
    # bar (95%), so it is not flagged either.
    glued = "quartzledger" * 8 + "向量检索保持相关性高"
    assert len(glued) > 100
    assert _only_spaceless(lambda i: glued + "x" * i) == []


def test_spaceless_below_threshold_is_silent():
    # Under the minimum count even though the share is high.
    assert "warnings" not in run([spaceless(0), spaceless(1), "alpha text"]).report
    # 3 of 40 (7.5%): under both the share and the absolute count.
    many = [f"distinct sentence number {i} about topic {i * 7}" for i in range(37)]
    assert "warnings" not in run([spaceless(i) for i in range(3)] + many).report


def test_spaceless_absolute_count_triggers_below_share():
    many = [f"distinct sentence number {i} about topic {i * 7}" for i in range(200)]
    out = run([spaceless(i) for i in range(20)] + many)
    (w,) = out.report["warnings"]
    assert w["code"] == "spaceless_chunks" and w["count"] == 20


def test_warning_identical_embeddings_leaves_result_unchanged():
    chunks = [f"zz distinct {i} words" for i in range(4)] + ["alpha text", "beta text"]
    out = run(chunks, embed=collapsing_embed)
    (w,) = out.report["warnings"]
    assert w["code"] == "identical_embeddings" and w["count"] == 3
    assert w["share"] == round(3 / 6, 4)
    assert "identical embedding" in w["message"]
    assert "; warning: 3 chunks (50%) distinct texts share an identical embedding" in out.summary
    # Dedup behaves exactly as it would for any identical vectors.
    assert out.result == ["zz distinct 0 words", "alpha text", "beta text"]
    assert out.report["n_dropped"] == 3


def test_warning_child_level():
    pcc = {
        "parent_mode": "paragraph",
        "parent_child_chunks": [
            {
                "parent_content": "alpha text",
                "child_contents": [f"zz child {i} words" for i in range(5)],
            },
            {"parent_content": "beta text", "child_contents": ["beta child"]},
        ],
    }
    out = run(pcc=pcc, embed=collapsing_embed, dedup_level="child")
    (w,) = out.report["warnings"]
    assert w["code"] == "identical_embeddings" and w["count"] == 4
    assert "; warning: 4 children" in out.summary


def test_tool_reports_both_warnings(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport, session=StubSession(collapsing_embed))
    chunks = [f"zz{i}" + "ledgerhollowglacier" * 7 for i in range(4)] + ["alpha", "beta text"]
    variables, texts = collect(tool, {"chunks": chunks, "embedding_model": MODEL})
    codes = [w["code"] for w in variables["report"]["warnings"]]
    assert codes == ["spaceless_chunks", "identical_embeddings"]
    assert texts[0].count("; warning: ") == 2


def test_parent_child_tool_warns(monkeypatch, mock_transport):
    tool = build_tool(
        monkeypatch, mock_transport, session=make_stub_session(), cls=EmeansDedupParentChild
    )
    parents = [{"parent_content": spaceless(i), "child_contents": []} for i in range(3)]
    variables, texts = collect(
        tool,
        {
            "parent_child_chunks": {"parent_mode": "paragraph", "parent_child_chunks": parents},
            "embedding_model": MODEL,
        },
    )
    (w,) = variables["report"]["warnings"]
    assert w["code"] == "spaceless_chunks" and w["count"] == 3
    assert "; warning: 3 parents (100%)" in texts[0]


def test_tool_no_warnings_key_when_clean(monkeypatch, mock_transport):
    tool = build_tool(monkeypatch, mock_transport)
    variables, texts = collect(
        tool, {"chunks": ["alpha text", "beta text"], "embedding_model": MODEL}
    )
    assert "warnings" not in variables["report"]
    assert "warning" not in texts[0]
