from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from tests import fakes
from tests.fakes import DATASET_ID, World, uid

SCRIPT = Path(__file__).resolve().parents[1] / "dedup_knowledge_base.py"
_spec = importlib.util.spec_from_file_location("dedup_knowledge_base", SCRIPT)
dkb = importlib.util.module_from_spec(_spec)
sys.modules["dedup_knowledge_base"] = dkb
_spec.loader.exec_module(dkb)


def make_world(**kw) -> World:
    w = World(**kw)
    # Oldest document: a clean paragraph plus a disabled one that must be skipped.
    w.add_doc(
        1,
        "oldest.md",
        100,
        [
            "The warranty lasts two years from the purchase date.",
            ("A disabled paragraph about shipping.", {"enabled": False}),
            "Returns are accepted within thirty days.",
        ],
    )
    w.add_doc(
        2,
        "middle.md",
        200,
        [
            "Unrelated   text about\nbilling cycles.",
            "Returns are accepted within thirty days. ~reworded",
        ],
    )
    # Newest: repeats the oldest warranty paragraph verbatim (extra whitespace) and billing.
    w.add_doc(
        3,
        "newest.md",
        300,
        [
            "The warranty  lasts two years from the purchase date.",
            "Something entirely new here.",
        ],
    )
    # Not completed: must never be compared.
    w.add_doc(4, "indexing.md", 400, ["Never compared."], indexing_status="indexing")
    return w


def run(world: World, tmp_path: Path, monkeypatch, *extra: str, proto: str = "openai"):
    for k, v in {
        "DIFY_DATASET_API_KEY": fakes.DATASET_KEY,
        "EMBED_API_KEY": fakes.EMBED_KEY,
        "EMEANS_API_KEY": fakes.SIDECAR_KEY,
    }.items():
        monkeypatch.setenv(k, v)
    report = tmp_path / "report.json"
    argv = [
        "--dify-api-url",
        fakes.DIFY_URL,
        "--dataset-id",
        DATASET_ID,
        "--embed-protocol",
        proto,
        "--embed-url",
        fakes.EMBED_URL,
        "--sidecar-url",
        fakes.SIDECAR_URL,
        "--report",
        str(report),
        *(["--embed-model", "m"] if proto == "openai" else []),
        *extra,
    ]
    code = dkb.main(argv, transport=world.transport())
    return code, report


def test_oldest_copy_is_kept_and_report_written(tmp_path, monkeypatch, capsys):
    w = make_world(page_cap=2)  # forces several pages and exercises has_more
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 0
    data = json.loads(report.read_text())
    assert data["version"] == 1
    assert data["dataset_id"] == DATASET_ID
    assert data["threshold"] == 0.95
    assert data["method"] == "exact"
    by_seg = {e["segment_id"]: e for e in data["dropped"]}
    newest_warranty = uid(3 * 1000 + 1)
    assert newest_warranty in by_seg
    entry = by_seg[newest_warranty]
    assert entry["kept_segment_id"] == uid(1 * 1000 + 1)
    assert entry["kept_document_name"] == "oldest.md"
    assert entry["reason"] == "identical_text"
    assert entry["similarity"] == 1.0
    # Near duplicate comes from the sidecar and also drops the later copy.
    near = by_seg[uid(2 * 1000 + 2)]
    assert near["reason"] == "cosine"
    assert near["kept_segment_id"] == uid(1 * 1000 + 3)
    # Oldest segments never appear as dropped.
    assert uid(1 * 1000 + 1) not in by_seg
    assert data["embedding"]["origin"] == "http://embed.test:8080"
    assert data["sidecar"]["origin"] == "http://sidecar.test:8000"
    assert data["sidecar"]["backend"] == "cpu"
    assert data["sidecar"]["method_used"] == "exact"
    assert data["sidecar"]["fallback_reason"] is None
    out = capsys.readouterr().out
    assert "--apply --from-report" in out


def test_skips_are_counted_and_not_embedded(tmp_path, monkeypatch):
    w = make_world()
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 0
    counts = json.loads(report.read_text())["counts"]
    assert counts["skipped_disabled"] == 1
    assert counts["skipped_not_completed"] == 1
    assert counts["documents"] == 4
    assert counts["identical_text"] == 1
    assert "A disabled paragraph about shipping." not in w.embedded
    assert "Never compared." not in w.embedded
    # The later identical copy is reported without being embedded.
    assert not any(t.startswith("The warranty  lasts") for t in w.embedded)
    assert counts["dropped"] == len(json.loads(report.read_text())["dropped"])


def test_dry_run_makes_no_segment_write(tmp_path, monkeypatch):
    w = make_world()
    code, _ = run(w, tmp_path, monkeypatch)
    assert code == 0
    assert w.posts_to_segments() == []
    assert not [e for e in w.log if e[0] in ("DELETE", "PUT", "PATCH")]
    assert [e for e in w.log if e[1] == "sidecar.test" and e[2] == "/dedup"]


@pytest.mark.parametrize("proto", ["openai", "tei"])
def test_both_embedding_protocols(tmp_path, monkeypatch, proto):
    w = make_world()
    code, report = run(w, tmp_path, monkeypatch, proto=proto)
    assert code == 0
    paths = {e[2] for e in w.log if e[1] == "embed.test"}
    assert paths == {"/embeddings" if proto == "openai" else "/embed"}
    data = json.loads(report.read_text())
    assert any(e["reason"] == "cosine" for e in data["dropped"])
    assert data["embedding"]["protocol"] == proto


def test_wire_vectors_are_unit_norm_float32(tmp_path, monkeypatch):
    w = make_world()
    run(w, tmp_path, monkeypatch)
    body = w.bodies[0][1]
    assert body["vectors"]["dtype"] == "float32"
    assert body["method"] == "exact"
    assert body["threshold"] == 0.95
    n, d = body["vectors"]["shape"]
    assert d == 8
    assert n == len(w.embedded)


def test_no_key_leaks(tmp_path, monkeypatch, capsys):
    w = make_world()
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 0
    blob = report.read_text() + capsys.readouterr().out
    for key in fakes.ALL_KEYS:
        assert key not in blob


def test_key_not_in_error_output(tmp_path, monkeypatch, capsys):
    w = make_world(embed_status=401)
    code, _ = run(w, tmp_path, monkeypatch)
    assert code == 2
    cap = capsys.readouterr()
    for key in fakes.ALL_KEYS:
        assert key not in cap.out + cap.err
    assert "embed.test" in cap.err


def test_non_http_scheme_rejected(tmp_path, monkeypatch, capsys):
    w = make_world()
    monkeypatch.setenv("DIFY_DATASET_API_KEY", fakes.DATASET_KEY)
    code = dkb.main(
        [
            "--dify-api-url",
            "file:///etc/passwd",
            "--dataset-id",
            DATASET_ID,
            "--embed-protocol",
            "tei",
            "--embed-url",
            fakes.EMBED_URL,
            "--sidecar-url",
            fakes.SIDECAR_URL,
        ],
        transport=w.transport(),
    )
    assert code == 2
    assert w.log == []


def test_pack_f32_roundtrip():
    import base64
    import struct

    packed = dkb.pack_f32([[1.0, 2.0], [3.0, 4.0]])
    assert packed["shape"] == [2, 2]
    assert struct.unpack("<4f", base64.b64decode(packed["data"])) == (1.0, 2.0, 3.0, 4.0)


def test_embed_validation_rejects_nan(tmp_path, monkeypatch):
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"[[NaN, 1.0]]")

    client = httpx.Client(base_url="http://embed.test", transport=httpx.MockTransport(handler))
    with pytest.raises(dkb.ScriptError):
        dkb.embed_texts(client, "tei", None, ["x"], origin="http://embed.test")


# --- apply ----------------------------------------------------------------------------------


def make_report(
    entries: list[tuple[str, str]], kept: str = uid(1001), kept_doc: str = uid(1), **over
) -> dict:
    data = {
        "version": 1,
        "dataset_id": DATASET_ID,
        "dropped": [
            {
                "document_id": d,
                "segment_id": s,
                "kept_document_id": kept_doc,
                "kept_segment_id": kept,
            }
            for d, s in entries
        ],
    }
    data.update(over)
    return data


def run_apply(world: World, tmp_path: Path, monkeypatch, report: dict, *extra: str):
    monkeypatch.setenv("DIFY_DATASET_API_KEY", fakes.DATASET_KEY)
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report))
    argv = [
        "--dify-api-url",
        fakes.DIFY_URL,
        "--dataset-id",
        DATASET_ID,
        "--apply",
        "--from-report",
        str(path),
        "--sleep",
        "0",
        *extra,
    ]
    return dkb.main(argv, transport=world.transport())


def test_apply_disables_exactly_the_report_entries(tmp_path, monkeypatch, capsys):
    w = make_world()
    entries = [(uid(3), uid(3001)), (uid(2), uid(2002))]
    posted: list[bytes] = []
    orig = w.handler

    def spy(request):
        if request.method == "POST":
            posted.append(request.content)
        return orig(request)

    w.handler = spy
    code = run_apply(w, tmp_path, monkeypatch, make_report(entries))
    assert code == 0
    assert w.posts_to_segments() == [
        ("POST", "dify.test", f"/v1/datasets/{DATASET_ID}/documents/{d}/segments/{s}")
        for d, s in entries
    ]
    assert all(json.loads(b) == {"segment": {"enabled": False}} for b in posted)
    assert not [e for e in w.log if e[1] in ("embed.test", "sidecar.test")]
    assert not [e for e in w.log if e[0] == "DELETE"]
    assert "disabled 2 of 2 segments" in capsys.readouterr().out


@pytest.mark.parametrize(
    "report",
    [
        make_report([(uid(3), uid(3001))], dataset_id=uid(12345)),
        make_report([(uid(3), uid(3001))], version=2),
        make_report([(uid(3), "../../etc")]),
        make_report([("not-a-uuid", uid(3001))]),
        make_report([(uid(3), uid(3001)), (uid(3), uid(3001))]),
        make_report([(uid(3), uid(3001))], kept=uid(3001)),
        {
            "version": 1,
            "dataset_id": DATASET_ID,
            "dropped": [{"document_id": uid(3), "segment_id": uid(3001)}],
        },
        make_report([(uid(3), uid(3001))], kept="../../etc"),
        make_report([(uid(3), uid(3001))], kept_doc="../../etc"),
        make_report([(uid(3), uid(3001))], kept_doc=None),
        # One kept segment, two different kept documents.
        make_report(
            [(uid(3), uid(3001))],
            dropped=[
                *make_report([(uid(3), uid(3001))])["dropped"],
                *make_report([(uid(3), uid(3002))], kept_doc=uid(2))["dropped"],
            ],
        ),
    ],
)
def test_apply_refuses_bad_reports_before_any_request(tmp_path, monkeypatch, report):
    w = make_world()
    assert run_apply(w, tmp_path, monkeypatch, report) == 4
    assert w.log == []


def test_apply_requires_from_report(monkeypatch, capsys):
    monkeypatch.setenv("DIFY_DATASET_API_KEY", fakes.DATASET_KEY)
    w = make_world()
    code = dkb.main(
        ["--dify-api-url", fakes.DIFY_URL, "--dataset-id", DATASET_ID, "--apply"],
        transport=w.transport(),
    )
    assert code == 2
    assert "never recomputes" in capsys.readouterr().err
    assert w.log == []


def test_apply_retries_429_then_succeeds(tmp_path, monkeypatch, capsys):
    w = make_world()
    seen: dict[str, int] = {}

    def status(seg_id: str) -> int:
        seen[seg_id] = seen.get(seg_id, 0) + 1
        return 429 if seen[seg_id] < 3 else 200

    w.segment_status = status
    code = run_apply(w, tmp_path, monkeypatch, make_report([(uid(3), uid(3001))]))
    assert code == 0
    assert seen[uid(3001)] == 3
    assert "disabled 1 of 1" in capsys.readouterr().out


def test_apply_stops_on_4xx_naming_segment(tmp_path, monkeypatch, capsys):
    w = make_world()
    w.segment_status = lambda seg_id: 404
    code = run_apply(w, tmp_path, monkeypatch, make_report([(uid(3), uid(3001))]))
    assert code == 2
    cap = capsys.readouterr()
    assert uid(3001) in cap.err + cap.out
    assert fakes.DATASET_KEY not in cap.err + cap.out
    assert len(w.posts_to_segments()) == 1


def test_apply_gives_up_after_retries(tmp_path, monkeypatch):
    w = make_world()
    w.segment_status = lambda seg_id: 503
    assert run_apply(w, tmp_path, monkeypatch, make_report([(uid(3), uid(3001))])) == 2
    assert len(w.posts_to_segments()) == 4  # first try plus 3 retries


# --- limits and errors ------------------------------------------------------------------------


def test_over_max_vectors_stops_with_exit_3(tmp_path, monkeypatch, capsys):
    w = make_world(max_vectors=3)
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 3
    err = capsys.readouterr().err
    assert "5" in err and "3" in err and "MAX_VECTORS" in err
    assert w.sidecar_calls == 0
    assert w.embedded == []
    assert not report.exists()


def test_over_max_body_bytes_stops_with_exit_3(tmp_path, monkeypatch):
    w = make_world(max_body_bytes=16)
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 3
    assert w.sidecar_calls == 0
    assert not report.exists()


def big_world(**kw) -> World:
    w = World(**kw)
    w.add_doc(1, "big.md", 100, [f"Distinct paragraph {i}." for i in range(dkb.EMBED_BATCH + 8)])
    return w


def test_limits_are_checked_after_one_embedding_batch(tmp_path, monkeypatch):
    w = big_world(max_body_bytes=64)
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 3
    assert len(w.embedded) == dkb.EMBED_BATCH  # the rest is never embedded
    assert w.sidecar_calls == 0
    assert not report.exists()


def test_body_limit_counts_the_json_envelope(tmp_path, monkeypatch):
    n, d = dkb.EMBED_BATCH + 8, len(fakes.fake_embed("x"))
    base64_only = 4 * math.ceil(4 * n * d / 3)
    w = big_world(max_body_bytes=base64_only)
    code, _ = run(w, tmp_path, monkeypatch)
    assert code == 3  # the base64 alone fits, the request body does not
    assert w.sidecar_calls == 0
    w = big_world(max_body_bytes=dkb.dedup_body_bytes(n, d))
    code, _ = run(w, _sub(tmp_path, "ok"), monkeypatch)
    assert code == 0
    assert len(w.embedded) == n
    body = json.dumps(w.bodies[0][1])
    assert len(body) <= dkb.dedup_body_bytes(n, d)


@pytest.mark.parametrize("status", [401, 500])
def test_embedding_errors_show_origin_only(tmp_path, monkeypatch, capsys, status):
    w = make_world(embed_status=status)
    code, _ = run(w, tmp_path, monkeypatch, "--sleep", "0")
    assert code == 2
    err = capsys.readouterr().err.strip()
    assert "\n" not in err
    assert "http://embed.test:8080" in err
    assert "/embeddings" not in err


# --- CR-01: repeated rows from offset pagination


def _sub(base: Path, name: str) -> Path:
    (base / name).mkdir()
    return base / name


def _client(w: World):
    return dkb.make_client(fakes.DIFY_URL, fakes.DATASET_KEY, 5.0, w.transport())


def test_paged_drops_repeated_rows():
    w = make_world(page_cap=2, repeat_rows=True)
    raw = (
        _client(w)
        .get(f"/datasets/{DATASET_ID}/documents", params={"page": 2, "limit": 2})
        .json()["data"]
    )
    first = (
        _client(w)
        .get(f"/datasets/{DATASET_ID}/documents", params={"page": 1, "limit": 2})
        .json()["data"]
    )
    assert raw[0]["id"] == first[-1]["id"]
    docs = dkb.list_documents(_client(w), DATASET_ID, sleep=0)
    assert len(docs) == 4
    assert len({d["id"] for d in docs}) == 4
    segs = dkb.list_segments(_client(w), DATASET_ID, uid(1), sleep=0)
    assert len(segs) == 3
    assert len({s["id"] for s in segs}) == 3


def test_repeated_page_row_gives_same_report(tmp_path, monkeypatch):
    code, base_path = run(make_world(page_cap=2), _sub(tmp_path, "a"), monkeypatch)
    code2, rep_path = run(
        make_world(page_cap=2, repeat_rows=True), _sub(tmp_path, "b"), monkeypatch
    )
    assert code == 0 and code2 == 0
    base = json.loads(base_path.read_text())
    rep = json.loads(rep_path.read_text())
    assert rep["counts"]["documents"] == 4
    assert rep["counts"]["segments_compared"] == base["counts"]["segments_compared"]
    assert {e["segment_id"] for e in rep["dropped"]} == {e["segment_id"] for e in base["dropped"]}
    assert all(e["segment_id"] != e["kept_segment_id"] for e in rep["dropped"])


def test_self_duplicate_entry_stops_dry_run(tmp_path, monkeypatch, capsys):
    seg = dkb.Seg(uid(1), "a.md", uid(1001), 1, "same text")
    info = {
        "documents": 1,
        "skipped_disabled": 0,
        "skipped_not_completed": 0,
        "skipped_empty": 0,
        "doc_forms": [],
    }
    monkeypatch.setattr(dkb, "collect_segments", lambda *a, **k: ([seg, seg], info))
    code, report = run(make_world(), tmp_path, monkeypatch)
    assert code == 2
    assert "own duplicate" in capsys.readouterr().err
    assert not report.exists()


def test_dry_run_then_apply_never_disables_a_kept_copy(tmp_path, monkeypatch):
    code, report_path = run(
        make_world(page_cap=2, repeat_rows=True), _sub(tmp_path, "d"), monkeypatch
    )
    assert code == 0
    report = json.loads(report_path.read_text())
    w = make_world()
    assert run_apply(w, _sub(tmp_path, "e"), monkeypatch, report) == 0
    kept = {e["kept_segment_id"] for e in report["dropped"]}
    posted = [p[2].rsplit("/", 1)[1] for p in w.posts_to_segments()]
    assert not kept & set(posted)
    assert set(posted) == {e["segment_id"] for e in report["dropped"]}


# --- WR-01: a kept copy is never disabled by the same report


def _entry(doc: str, seg: str, kept: str) -> dict:
    kept_doc = uid(int(kept.replace("-", ""), 16) // 1000)
    return {
        "document_id": doc,
        "segment_id": seg,
        "kept_document_id": kept_doc,
        "kept_segment_id": kept,
    }


@pytest.mark.parametrize(
    "entries",
    [
        # A -> kept B and B -> kept A: applying would disable both copies.
        [_entry(uid(1), uid(1001), uid(2001)), _entry(uid(2), uid(2001), uid(1001))],
        # Chain: Y -> kept X, X -> kept A; X is disabled although Y names it as kept.
        [_entry(uid(3), uid(3001), uid(2001)), _entry(uid(2), uid(2001), uid(1001))],
    ],
)
def test_apply_refuses_kept_segment_disabled_by_same_report(tmp_path, monkeypatch, capsys, entries):
    w = make_world()
    report = {"version": 1, "dataset_id": DATASET_ID, "dropped": entries}
    assert run_apply(w, tmp_path, monkeypatch, report) == 4
    assert w.log == []
    assert "kept copy" in capsys.readouterr().err


def chain_world() -> World:
    w = World()
    w.add_doc(1, "a.md", 100, ["Alpha topic paragraph."])
    # Cosine near duplicate of A (same vector in the fake embedder).
    w.add_doc(2, "x.md", 200, ["Alpha topic paragraph. ~reworded"])
    # Identical text to X (after whitespace collapsing).
    w.add_doc(3, "y.md", 300, ["Alpha topic  paragraph. ~reworded", "Beta, unrelated."])
    return w


def test_dry_run_never_emits_chains(tmp_path, monkeypatch):
    code, report_path = run(chain_world(), tmp_path, monkeypatch, "--sleep", "0")
    assert code == 0
    report = json.loads(report_path.read_text())
    by_seg = {e["segment_id"]: e for e in report["dropped"]}
    a, x, y = uid(1001), uid(2001), uid(3001)
    assert set(by_seg) == {x, y}
    assert by_seg[x]["kept_segment_id"] == a
    assert by_seg[y]["kept_segment_id"] == a
    assert by_seg[y]["kept_document_name"] == "a.md"
    assert by_seg[y]["via_segment_ids"] == [x]
    assert by_seg[y]["reason"] == "identical_text"
    kept = {e["kept_segment_id"] for e in report["dropped"]}
    assert not kept & set(by_seg)
    # The resolved report is accepted by apply and keeps A.
    w = chain_world()
    assert run_apply(w, _sub(tmp_path, "apply"), monkeypatch, report) == 0
    posted = {p[2].rsplit("/", 1)[1] for p in w.posts_to_segments()}
    assert posted == {x, y}


def test_resolve_chains_stops_on_a_loop():
    a = dkb.Seg(uid(1), "a.md", uid(1001), 1, "a")
    b = dkb.Seg(uid(2), "b.md", uid(2001), 1, "b")
    dropped = [dkb._entry(a, b, 1.0, "cosine"), dkb._entry(b, a, 1.0, "cosine")]
    with pytest.raises(dkb.ScriptError, match="loops"):
        dkb.resolve_chains(dropped, {s.segment_id: s for s in (a, b)})


# --- WR-02: sidecar /dedup indices are validated, never wrapped


@pytest.mark.parametrize(
    "bad",
    [
        {"index": -1, "kept_index": 0, "similarity": 0.99},
        {"index": 1, "kept_index": -1, "similarity": 0.99},
        {"index": 0, "kept_index": 1, "similarity": 0.99},
        {"index": 1, "kept_index": 1, "similarity": 0.99},
        {"index": 99, "kept_index": 0, "similarity": 0.99},
        {"index": True, "kept_index": 0, "similarity": 0.99},
        {"index": 1.0, "kept_index": 0, "similarity": 0.99},
        {"index": 1, "kept_index": 0, "similarity": float("nan")},
        {"index": 1, "kept_index": 0},
    ],
)
def test_dry_run_refuses_bad_dedup_indices(tmp_path, monkeypatch, capsys, bad):
    import httpx

    w = make_world()
    orig = w.handler

    def handler(request):
        if request.url.host == "sidecar.test" and request.url.path == "/dedup":
            w.sidecar_calls += 1
            body = json.dumps({"kept": [0], "dropped": [bad], "meta": {}})  # allows NaN
            return httpx.Response(200, content=body, headers={"content-type": "application/json"})
        return orig(request)

    w.handler = handler
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 2
    assert "unexpected /dedup response" in capsys.readouterr().err
    assert w.sidecar_calls == 1
    assert not report.exists()


# --- WR-03: --sleep also drives the dry run's retries


def test_dry_run_honours_sleep_on_429(tmp_path, monkeypatch):
    import httpx

    w = make_world()
    orig = w.handler
    hits = {"docs": 0}
    sleeps: list[float] = []
    monkeypatch.setattr(dkb.time, "sleep", sleeps.append)

    def handler(request):
        if request.url.host == "dify.test" and request.url.path.endswith("/documents"):
            hits["docs"] += 1
            if hits["docs"] == 1:
                return httpx.Response(429, json={"message": "slow down"})
        return orig(request)

    w.handler = handler
    code, report = run(w, tmp_path, monkeypatch, "--sleep", "0")
    assert code == 0
    assert hits["docs"] == 2
    assert sleeps == [0.0]
    assert report.exists()


# --- IN-01: empty chunks are counted in the report and the summary


def test_empty_segments_are_counted(tmp_path, monkeypatch, capsys):
    w = make_world()
    w.add_doc(5, "blank.md", 500, ["   \n  ", "Another new paragraph."])
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 0
    assert json.loads(report.read_text())["counts"]["skipped_empty"] == 1
    assert "skipped empty 1" in capsys.readouterr().out


# --- IN-02: embedding and /dedup calls retry 429/5xx


def test_embedding_and_dedup_retry_429(tmp_path, monkeypatch):
    import httpx

    w = make_world()
    orig = w.handler
    hits = {"embed": 0, "dedup": 0}

    def handler(request):
        if request.url.host == "embed.test":
            hits["embed"] += 1
            if hits["embed"] == 1:
                return httpx.Response(429, json={})
        if request.url.host == "sidecar.test" and request.url.path == "/dedup":
            hits["dedup"] += 1
            if hits["dedup"] == 1:
                return httpx.Response(503, json={})
        return orig(request)

    w.handler = handler
    code, report = run(w, tmp_path, monkeypatch, "--sleep", "0")
    assert code == 0
    assert hits == {"embed": 2, "dedup": 2}
    assert report.exists()


def test_embedding_401_is_not_retried(tmp_path, monkeypatch):
    w = make_world(embed_status=401)
    code, _ = run(w, tmp_path, monkeypatch, "--sleep", "0")
    assert code == 2
    assert len([e for e in w.log if e[1] == "embed.test"]) == 1


# --- IN-03: the dry run never silently replaces a (possibly edited) report


def test_dry_run_refuses_existing_report(tmp_path, monkeypatch, capsys):
    (tmp_path / "report.json").write_text('{"edited": true}')
    w = make_world()
    code, report = run(w, tmp_path, monkeypatch)
    assert code == 2
    assert "--overwrite" in capsys.readouterr().err
    assert json.loads(report.read_text()) == {"edited": True}
    assert w.log == []


def test_dry_run_overwrite_replaces_report(tmp_path, monkeypatch):
    (tmp_path / "report.json").write_text('{"edited": true}')
    code, report = run(make_world(), tmp_path, monkeypatch, "--overwrite")
    assert code == 0
    assert json.loads(report.read_text())["version"] == 1


# --- WR-02 (re-review): the kept copies must still be live when applying


def _break(world: World, how: str) -> None:
    oldest = world.docs[0]
    if how == "doc_deleted":
        world.docs.remove(oldest)
    elif how == "doc_disabled":
        oldest["enabled"] = False
    elif how == "doc_archived":
        oldest["archived"] = True
    elif how == "seg_deleted":
        world.segments[oldest["id"]] = world.segments[oldest["id"]][1:]
    elif how == "seg_disabled":
        world.segments[oldest["id"]][0]["enabled"] = False
    elif how == "seg_not_completed":
        world.segments[oldest["id"]][0]["status"] = "indexing"


@pytest.mark.parametrize(
    "how",
    [
        "doc_deleted",
        "doc_disabled",
        "doc_archived",
        "seg_deleted",
        "seg_disabled",
        "seg_not_completed",
    ],
)
def test_apply_refuses_when_a_kept_copy_is_no_longer_live(tmp_path, monkeypatch, capsys, how):
    w = make_world()
    _break(w, how)
    code = run_apply(w, tmp_path, monkeypatch, make_report([(uid(3), uid(3001))]))
    assert code == 4
    assert w.posts_to_segments() == []
    err = capsys.readouterr().err
    assert uid(1001) in err and "nothing disabled" in err


def test_apply_reads_each_kept_document_once(tmp_path, monkeypatch):
    w = make_world()
    report = make_report([(uid(3), uid(3001)), (uid(2), uid(2002))])
    report["dropped"][1]["kept_segment_id"] = uid(1003)
    assert run_apply(w, tmp_path, monkeypatch, report) == 0
    seg_lists = [e for e in w.log if e[0] == "GET" and e[2].endswith(f"{uid(1)}/segments")]
    assert len(seg_lists) == 1
    assert len(w.posts_to_segments()) == 2


def test_report_records_the_method_the_sidecar_ran(tmp_path, monkeypatch):
    w = make_world(dedup_fallback="probe_covers_all_clusters")
    code, report = run(w, tmp_path, monkeypatch, "--method", "hybrid")
    assert code == 0
    data = json.loads(report.read_text())
    assert data["method"] == "hybrid"
    assert data["sidecar"]["method_used"] == "exact"
    assert data["sidecar"]["fallback_reason"] == "probe_covers_all_clusters"
