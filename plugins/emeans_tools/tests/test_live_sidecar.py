"""Live tests against a running sidecar. Run with:

EMEANS_LIVE_URL=http://127.0.0.1:18000 EMEANS_LIVE_KEY=live-key uv run pytest -q -m live
"""

import os

import pytest

from emeans_tools_lib.client import EmeansClient
from emeans_tools_lib.packing import pack_f32
from provider.emeans import EmeansProvider
from tests.fakes import make_stub_session
from tools.emeans_cluster import EmeansCluster
from tools.emeans_dedup import EmeansDedup

URL = os.environ.get("EMEANS_LIVE_URL")
KEY = os.environ.get("EMEANS_LIVE_KEY")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not (URL and KEY), reason="EMEANS_LIVE_URL / EMEANS_LIVE_KEY not set"),
]

MODEL = {"provider": "fake", "model": "fake", "model_type": "text-embedding"}


def test_health():
    body = EmeansClient(URL, KEY).health()
    assert body["status"] == "ok" and body["service"] == "emeans-server"


def test_provider_validation():
    EmeansProvider()._validate_credentials({"sidecar_url": URL, "api_key": KEY})
    with pytest.raises(Exception, match="API key rejected") as ei:
        EmeansProvider()._validate_credentials({"sidecar_url": URL, "api_key": "wrong-key-xyz"})
    assert "wrong-key-xyz" not in str(ei.value)


def test_dedup_tool_against_real_sidecar():
    tool = EmeansDedup.from_credentials({"sidecar_url": URL, "api_key": KEY}, user_id="u")
    tool.session = make_stub_session()
    variables = {}
    for m in tool._invoke(
        {
            "chunks": [
                "the quick brown fox",
                "completely different sentence about databases",
                "the quick brown fox",
                "The quick brown fox!",
            ],
            "embedding_model": MODEL,
            "threshold": 0.95,
        }
    ):
        if m.type.value == "variable":
            variables[m.message.variable_name] = m.message.variable_value
    assert variables["result"] == [
        "the quick brown fox",
        "completely different sentence about databases",
    ]
    assert sorted(d["index"] for d in variables["report"]["dropped"]) == [2, 3]


CLUSTER_CHUNKS = [
    "alpha alpha alpha one",
    "zebra quux quux one",
    "alpha alpha alpha two",
    "zebra quux quux two",
    "alpha alpha alpha six",
    "zebra quux quux six",
]


def _run_cluster(params):
    tool = EmeansCluster.from_credentials({"sidecar_url": URL, "api_key": KEY}, user_id="u")
    tool.session = make_stub_session()
    variables, texts = {}, []
    base = {"chunks": CLUSTER_CHUNKS, "embedding_model": MODEL}
    for m in tool._invoke({**base, **params}):
        if m.type.value == "variable":
            variables[m.message.variable_name] = m.message.variable_value
        elif m.type.value == "text":
            texts.append(m.message.text)
    return variables, texts


def test_cluster_tool_revival_off_against_real_sidecar():
    variables, texts = _run_cluster({"k": 2, "unused_threshold": 0})
    report = variables["clusters"]
    assert report["unused_threshold"] == 0 and report["trained"] is True
    assert report["k_used"] == 2 and sorted(variables["cluster_sizes"]) == [3, 3]
    assert "no clustering" not in texts[0]


def test_cluster_response_shape_matches_plugin_reader():
    # cluster_flow reads unused_threshold and trained from meta; pin the real sidecar's shape.
    rows = [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]
    meta = EmeansClient(URL, KEY).cluster(pack_f32(rows), k=2, unused_threshold=0)["meta"]
    assert meta["unused_threshold"] == 0 and meta["trained"] is True


def test_cluster_tool_k_at_least_n_against_real_sidecar():
    chunks = CLUSTER_CHUNKS + [CLUSTER_CHUNKS[0]]  # 7 chunks, 6 distinct
    variables, texts = _run_cluster({"chunks": chunks, "k": 6})
    assert variables["clusters"]["trained"] is False
    assert variables["clusters"]["k_used"] == 6
    assert texts[0].startswith("7 chunks -> 6 clusters")
    assert texts[0].endswith("k >= distinct chunk count (6): one per cluster, no clustering")
