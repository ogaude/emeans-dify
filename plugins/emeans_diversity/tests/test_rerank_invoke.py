import math

import pytest

from tests.conftest import OPENAI_KEY, creds
from tests.fakes import fake_embed

QUERY = "python snake habitat"
DOCS = [
    "python snake habitat in the rainforest",
    "python snake habitat and diet of pythons",
    "habitat of the python snake in africa",
    "stock market index closes higher on trading",
    "stock trading volume rises on the market",
    "market trading stock exchange index report",
]


def cos(a: str, b: str) -> float:
    va, vb = fake_embed(a), fake_embed(b)
    dot = sum(x * y for x, y in zip(va, vb))
    return dot / (math.sqrt(sum(x * x for x in va)) * math.sqrt(sum(y * y for y in vb)))


def invoke(model, credentials, docs=DOCS, top_n=None, query=QUERY, threshold=None):
    return model._invoke(
        model="m",
        credentials=credentials,
        query=query,
        docs=docs,
        top_n=top_n,
        score_threshold=threshold,
    )


def test_top_n_subset_uses_sidecar(model, sidecar_requests):
    result = invoke(model, creds(), top_n=2)
    assert len(result.docs) == 2
    idx = [d.index for d in result.docs]
    assert len(set(idx)) == 2 and all(0 <= i < 6 for i in idx)
    for d in result.docs:
        assert d.text == DOCS[d.index]
        assert d.score == pytest.approx(cos(QUERY, DOCS[d.index]), abs=1e-9)
    div = [r for r in sidecar_requests if r[0] == "/diversify"]
    assert len(div) == 1
    body = div[0][1]
    assert body["top_n"] == 2 and body["method"] == "cluster" and "fill" not in body
    assert body["scores"] == pytest.approx([cos(QUERY, d) for d in DOCS], abs=1e-9)
    assert {DOCS[i] for i in idx} and (min(idx) < 3 <= max(idx))


@pytest.mark.parametrize("top_n", [None, 0, 6, 9])
def test_all_path_orders_by_cosine_without_sidecar(model, sidecar_requests, top_n):
    result = invoke(model, creds(), top_n=top_n)
    assert len(result.docs) == 6
    scores = [d.score for d in result.docs]
    assert scores == sorted(scores, reverse=True)
    assert sidecar_requests == []


def test_openai_protocol_and_key(model, embed_requests):
    credentials = creds(
        embedding_protocol="openai",
        embedding_url="http://oai/v1",
        embedding_model="emb-1",
        embedding_api_key=OPENAI_KEY,
    )
    result = invoke(model, credentials, top_n=2)
    assert len(result.docs) == 2
    path, body, headers = embed_requests[0]
    assert path == "/v1/embeddings"
    assert body["model"] == "emb-1" and body["encoding_format"] == "float"
    assert headers["authorization"] == f"Bearer {OPENAI_KEY}"


def test_prefixes_only_in_embedding_input(model, embed_requests):
    result = invoke(model, creds(query_prefix="query: ", doc_prefix="passage: "), top_n=2)
    sent = [t for _, body, _ in embed_requests for t in body["inputs"]]
    assert "query: " + QUERY in sent
    assert all(("passage: " + d) in sent for d in DOCS)
    assert all(d.text in DOCS for d in result.docs)


def test_max_candidates_limits_embedding(model, embed_requests):
    result = invoke(model, creds(max_candidates="3"), top_n=2)
    sent = [t for _, body, _ in embed_requests for t in body["inputs"]]
    assert len(sent) == 4
    assert {d.index for d in result.docs} <= {0, 1, 2}


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2", 2),
        ("", None),
        ("abc", None),
        ("0", None),
        ("50", 3),
        ("2.0", 2),  # parsed like the other numeric fields, not dropped to "= top_n"
        (" 1e0 ", 1),
        ("2.5", None),  # not a whole number: "= top_n", as before
        ("-2", None),
        ("nan", None),
    ],
)
def test_cluster_count(model, sidecar_requests, raw, expected):
    invoke(model, creds(cluster_count=raw, max_candidates="3"), top_n=2)
    assert sidecar_requests[-1][1]["k"] == expected


def test_mmr_and_lambda(model, sidecar_requests):
    invoke(model, creds(method="mmr", **{"lambda": "0.3"}), top_n=2)
    body = sidecar_requests[-1][1]
    assert body["method"] == "mmr" and body["lambda"] == 0.3


def test_fill_round_robin(model, sidecar_requests):
    invoke(model, creds(fill="round_robin"), top_n=3)
    assert sidecar_requests[-1][1]["fill"] == "round_robin"


def test_empty_docs(model, sidecar_requests, embed_requests):
    result = invoke(model, creds(), docs=[], top_n=2)
    assert result.docs == []
    assert sidecar_requests == [] and embed_requests == []


def test_plugin_flow_does_not_depend_on_input_order(model, sidecar_requests):
    """Relevance, index mapping and truncation are order-free; mmr is used because the fake
    sidecar's cluster stand-in is not (the real sidecar's cluster mode is covered by its own tests)."""
    import itertools
    import random

    def invoke_mmr(docs):
        return invoke(model, creds(method="mmr"), docs=docs, top_n=3)

    def picked(docs):
        return sorted((d.text, round(d.score, 9)) for d in invoke_mmr(docs).docs)

    base = picked(DOCS)
    orders = list(itertools.permutations(range(len(DOCS))))
    random.Random(3).shuffle(orders)
    for order in orders[:60]:
        docs = [DOCS[i] for i in order]
        assert picked(docs) == base
        assert all(d.text == docs[d.index] for d in invoke_mmr(docs).docs)


BLANKY = [DOCS[0], DOCS[3], "  ", "", " "]


def test_all_path_with_blanks_honours_top_n(model, sidecar_requests):
    # WR-01: top_n >= live candidates, but blank docs must not push the result past top_n.
    result = invoke(model, creds(), docs=BLANKY, top_n=2)
    assert [d.index for d in result.docs] == [0, 1]
    assert all(d.text == BLANKY[d.index] for d in result.docs)
    assert sidecar_requests == []


def test_all_path_honours_score_threshold(model, sidecar_requests):
    # WR-01: the "all" branch applies score_threshold like the diversified branch does.
    hi, lo = cos(QUERY, BLANKY[0]), cos(QUERY, BLANKY[1])
    assert hi > lo
    result = invoke(model, creds(), docs=BLANKY, top_n=None, threshold=(hi + lo) / 2)
    assert [d.index for d in result.docs] == [0]
    assert result.docs[0].score >= (hi + lo) / 2
    assert sidecar_requests == []


def test_all_blank_docs_honour_top_n_and_threshold(model):
    blanks = ["", " ", "  "]
    assert [d.index for d in invoke(model, creds(), docs=blanks, top_n=2).docs] == [0, 1]
    assert invoke(model, creds(), docs=blanks, top_n=None, threshold=0.5).docs == []


def test_none_docs_do_not_raise(model, sidecar_requests, embed_requests):
    assert invoke(model, creds(), docs=None, top_n=2).docs == []
    assert sidecar_requests == [] and embed_requests == []


@pytest.mark.parametrize("credentials", [None, {"sidecar_url": "ftp://x"}])
def test_non_str_docs_do_not_raise(model, credentials):
    # Non-str items are treated as blank; the config-error case goes through the fallback.
    docs = [DOCS[0], None, 42, DOCS[3]]
    result = invoke(model, creds() if credentials is None else creds(**credentials), docs=docs)
    assert sorted(d.index for d in result.docs) == [0, 1, 2, 3]
    assert all(d.text == ("" if d.index in (1, 2) else docs[d.index]) for d in result.docs)
