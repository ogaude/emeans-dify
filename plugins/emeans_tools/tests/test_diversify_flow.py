import pytest

from emeans_tools_lib.client import EmeansClient
from emeans_tools_lib.diversify_flow import DiversifyInputError, run_diversify
from tests.fakes import fake_embed, make_mock_transport, make_sidecar_handler


def client():
    return EmeansClient(
        "http://emeans-server:8000", "k", transport=make_mock_transport(make_sidecar_handler("k"))
    )


def run(items, query="alpha one", **kw):
    return run_diversify(
        items, query, embed_docs=fake_embed, embed_query=fake_embed, client=client(), **kw
    )


def test_items_accepted_as_json_string():
    out = run('[{"content": "alpha one", "metadata": {}}]', top_n=3)
    assert len(out.result) == 1


def test_non_list_rejected():
    with pytest.raises(DiversifyInputError, match="list of objects"):
        run({"content": "x"})
    with pytest.raises(DiversifyInputError, match="list of objects"):
        run(["text"])


def test_unusable_items_excluded_and_reported():
    items = [{"content": " ", "title": "blank"}, {"content": "alpha one", "title": "ok"}]
    out = run(items, top_n=0)
    assert len(out.result) == 1
    assert out.report["n_unusable"] == 1
    assert out.report["dropped"] == [{"index": 0, "title": "blank", "reason": "no_text"}]


def test_summary_text_used_when_content_missing():
    out = run([{"summary": "alpha one", "metadata": {"score": 0.7}}], top_n=0)
    assert out.result[0]["metadata"]["score"] == 0.7
    assert out.report["score_source"] == "retrieval"


def test_too_many_documents():
    with pytest.raises(DiversifyInputError, match="exceed the limit"):
        run([{"content": f"doc {i}"} for i in range(3)], max_documents=2)


def test_missing_metadata_is_created_without_mutating_input():
    items = [{"content": "alpha one"}]
    out = run(items, top_n=0)
    assert "metadata" in out.result[0] and "metadata" not in items[0]
