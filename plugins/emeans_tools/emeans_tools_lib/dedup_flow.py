"""Pure dedup flow: parse input, embed in batches, call the sidecar, rebuild the structure."""

from __future__ import annotations

import hashlib
import json
from array import array
from dataclasses import dataclass
from typing import Any, Literal

from .batching import EmbeddingError, EmbedFn, embed_all
from .client import EmeansClient
from .normalize import exact_prepass
from .packing import pack_f32

__all__ = ["EmbedFn", "EmbeddingError"]

DEFAULT_MAX_OUTPUT_BYTES = 4_000_000
PREVIEW_CHARS = 80

# Data-quality warnings (advisory; they never change dedup results). A warning fires when at least
# WARN_MIN_COUNT chunks are affected and either they are at least WARN_MIN_SHARE of the relevant
# chunks or there are at least WARN_MIN_COUNT_ABS of them.
SPACELESS_MIN_CHARS = 100
# A spaceless chunk is run-together words: at least this share of its characters must be ASCII
# letters. CJK prose (no spaces between words) and hex hashes fall far below it; random base64
# averages about 81% letters, so the bar sits well above that; chunks containing a URL scheme separator are skipped as well.
SPACELESS_MIN_LETTER_SHARE = 0.95
SPACELESS_URL_MARKER = "://"
WARN_MIN_COUNT = 3
WARN_MIN_SHARE = 0.10
WARN_MIN_COUNT_ABS = 20

_SPACELESS_MESSAGE = (
    "chunks longer than {n} characters contain no whitespace; the chunker probably removed "
    "spaces (paragraphs longer than the max chunk length are re-split and re-joined without "
    "a separator); an embedding model with a small vocabulary may also map such long words to an "
    "unknown token, so these chunks can collapse to the same embedding"
)
_COLLAPSED_MESSAGE = (
    "many distinct texts share an identical embedding; the embedding model cannot tell them "
    "apart (for example unbroken long words mapped to an unknown token)"
)
_SHORT = {
    "spaceless_chunks": "no-space chunks over {n} characters (chunker removed spaces?)",
    "identical_embeddings": "distinct texts share an identical embedding",
}

_WIRE_HINT = (
    "Wire the chunker output into exactly one of `chunks` (general chunks) "
    "or `parent_child_chunks` (parent-child chunks)."
)


class DedupInputError(ValueError):
    pass


@dataclass
class ChunkInput:
    kind: Literal["general", "parent_child"]
    general: list[str] | None = None
    parent_mode: str | None = None
    pairs: list[dict] | None = None


@dataclass
class DedupOutcome:
    result: list[str] | dict
    report: dict
    summary: str


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError:
            raise DedupInputError(
                f"Input is a string that is not valid JSON. {_WIRE_HINT}"
            ) from None
    return value


def detect_input(
    chunks: Any,
    parent_child_chunks: Any,
    expect: Literal["general", "parent_child"] | None = None,
) -> ChunkInput:
    """Parse the tool inputs. `expect` narrows the error hint for single-input tools."""
    chunks = _maybe_json(chunks)
    pcc = _maybe_json(parent_child_chunks)
    if expect == "general" and not (isinstance(chunks, list) and chunks):
        raise DedupInputError("No chunks received. Wire the General Chunker output into `chunks`.")
    if expect == "parent_child" and not (isinstance(pcc, dict) and pcc):
        raise DedupInputError(
            "No chunks received. Wire the Parent-child Chunker output into `parent_child_chunks`."
        )
    has_general = isinstance(chunks, list) and len(chunks) > 0
    has_pc = isinstance(pcc, dict) and len(pcc) > 0
    if has_general == has_pc:
        raise DedupInputError(
            ("Both inputs are set. " if has_general else "No chunks received. ") + _WIRE_HINT
        )
    if has_general:
        if not all(isinstance(c, str) for c in chunks):
            raise DedupInputError(f"`chunks` must be a list of strings. {_WIRE_HINT}")
        return ChunkInput(kind="general", general=list(chunks))
    pairs = pcc.get("parent_child_chunks")
    mode = pcc.get("parent_mode")
    if not isinstance(pairs, list) or not pairs or mode is None:
        raise DedupInputError(
            "`parent_child_chunks` needs the keys parent_mode and parent_child_chunks. "
            + _WIRE_HINT
        )
    for p in pairs:
        if not isinstance(p, dict) or not isinstance(p.get("parent_content"), str):
            raise DedupInputError("Each parent-child entry needs a string `parent_content`.")
    return ChunkInput(kind="parent_child", parent_mode=str(mode), pairs=list(pairs))


def _preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + "\u2026"


def _children_of(pair: dict) -> list[str]:
    kids = pair.get("child_contents")
    if kids is None:
        return []
    if not isinstance(kids, list) or not all(isinstance(c, str) for c in kids):
        raise DedupInputError("Each parent's `child_contents` must be a list of strings.")
    return kids


def _text_bytes(result: list[str] | dict) -> int:
    if isinstance(result, list):
        return sum(len(t.encode("utf-8")) for t in result)
    total = 0
    for p in result["parent_child_chunks"]:
        total += len(p["parent_content"].encode("utf-8"))
        total += sum(len(c.encode("utf-8")) for c in _children_of(p))
    return total


def _is_triggered(count: int, total: int) -> bool:
    if count < WARN_MIN_COUNT or total <= 0:
        return False
    return count >= WARN_MIN_COUNT_ABS or count / total >= WARN_MIN_SHARE


def _is_spaceless(text: str) -> bool:
    """Long run-together ASCII words: no whitespace, mostly ASCII letters, no URL."""
    if len(text) <= SPACELESS_MIN_CHARS or SPACELESS_URL_MARKER in text:
        return False
    if any(c.isspace() for c in text):
        return False
    letters = sum(1 for c in text if c.isascii() and c.isalpha())
    return letters >= SPACELESS_MIN_LETTER_SHARE * len(text)


def data_quality_warnings(
    texts: list[str], blank_count: int, rows: list[list[float]] | None
) -> list[dict]:
    """Advisory checks on the chunk list and its embeddings.

    `spaceless_chunks`: chunks over SPACELESS_MIN_CHARS characters with no whitespace, at least
    SPACELESS_MIN_LETTER_SHARE ASCII letters and no URL, as a share of the non-blank chunks. `identical_embeddings`: embedded (already distinct) texts whose
    float32 vector equals the vector of an earlier text, as a share of the embedded texts.
    """
    out: list[dict] = []
    non_blank = len(texts) - blank_count
    spaceless = sum(1 for t in texts if _is_spaceless(t))
    if _is_triggered(spaceless, non_blank):
        out.append(
            {
                "code": "spaceless_chunks",
                "count": spaceless,
                "share": round(spaceless / non_blank, 4),
                "message": _SPACELESS_MESSAGE.format(n=SPACELESS_MIN_CHARS),
            }
        )
    if rows:
        seen: set[bytes] = set()
        shared = 0
        for row in rows:
            key = hashlib.sha256(array("f", row).tobytes()).digest()
            if key in seen:
                shared += 1
            else:
                seen.add(key)
        if _is_triggered(shared, len(rows)):
            out.append(
                {
                    "code": "identical_embeddings",
                    "count": shared,
                    "share": round(shared / len(rows), 4),
                    "message": _COLLAPSED_MESSAGE,
                }
            )
    return out


def _empty_report(threshold: float, level: str, n: int, method: str = "auto") -> dict:
    return {
        "threshold": threshold,
        "level": level,
        "n_input": n,
        "n_kept": n,
        "n_dropped": 0,
        "n_exact": 0,
        "n_semantic": 0,
        "n_blank": 0,
        "dropped": [],
        "truncated": 0,
        "method": "none",
        "method_requested": method,
    }


def run_dedup(
    inp: ChunkInput,
    *,
    embed_fn: EmbedFn,
    client: EmeansClient,
    threshold: float,
    dedup_level: Literal["parent", "child"] = "parent",
    max_chunks: int = 2000,
    report_cap_entries: int = 200,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    method: Literal["auto", "exact", "hybrid"] = "auto",
) -> DedupOutcome:
    general = inp.kind == "general"
    child_level = (not general) and dedup_level == "child"
    pairs: list[dict] = [] if general else list(inp.pairs or [])
    owner: list[int | None] = []

    if general:
        texts = list(inp.general or [])
        noun, level = "chunks", "chunk"
        owner = [None] * len(texts)
    elif child_level:
        texts = []
        for pi, pair in enumerate(pairs):
            for child in _children_of(pair):
                texts.append(child)
                owner.append(pi)
        noun, level = "children", "child"
    else:
        if inp.parent_mode == "full_doc":
            report = _empty_report(threshold, "parent", len(pairs), method)
            note = "full_doc: only one parent; use child level"
            summary = (
                f"dropped 0 of {len(pairs)} parents at {threshold:g} (0 exact, 0 semantic); {note}"
            )
            result = {"parent_mode": inp.parent_mode, "parent_child_chunks": pairs}
            return DedupOutcome(result=result, report=report, summary=summary)
        texts = [p["parent_content"] for p in pairs]
        noun, level = "parents", "parent"
        owner = [None] * len(texts)

    n = len(texts)
    if n > max_chunks:
        raise DedupInputError(
            f"Document has {n} chunks, above max_chunks={max_chunks}. "
            "Raise max_chunks (up to 5000) or split the document."
        )

    unique, exact_dropped, blanks = exact_prepass(texts)
    semantic: dict[int, tuple[int, float]] = {}
    used_method = "none"
    fallback_reason: str | None = None
    auto_reason: str | None = None
    rows: list[list[float]] | None = None
    if len(unique) >= 2:
        rows = embed_all([texts[i] for i in unique], embed_fn)
        resp = client.dedup(pack_f32(rows), threshold, method=method)
        meta = resp.get("meta") or {}
        used_method = meta.get("method") or "none"
        fallback_reason = meta.get("fallback_reason")
        auto_reason = meta.get("auto_reason")
        for d in resp["dropped"]:
            semantic[unique[d["index"]]] = (unique[d["kept_index"]], float(d["similarity"]))

    drops: dict[int, tuple[int, float, str]] = {}
    for i, (kept_i, sim) in semantic.items():
        drops[i] = (kept_i, sim, "semantic")
    for i, kept_i in exact_dropped.items():
        # The first occurrence may itself have been dropped; point at the chunk that survives.
        while kept_i in semantic:
            kept_i = semantic[kept_i][0]
        drops[i] = (kept_i, 1.0, "exact")

    entries: list[dict] = []
    for i in sorted(drops):
        kept_i, sim, reason = drops[i]
        entry: dict[str, Any] = {
            "index": i,
            "kept_index": kept_i,
            "similarity": sim,
            "reason": reason,
            "preview": _preview(texts[i]),
        }
        if child_level:
            entry["parent_index"] = owner[i]
        entries.append(entry)

    dropped_parents: list[dict] = []
    result: list[str] | dict
    if general:
        result = [t for i, t in enumerate(texts) if i not in drops]
    elif child_level:
        survivors: dict[int, list[str]] = {}
        for i, t in enumerate(texts):
            if i not in drops:
                survivors.setdefault(owner[i], []).append(t)  # type: ignore[arg-type]
        out_pairs: list[dict] = []
        for pi, pair in enumerate(pairs):
            original = _children_of(pair)
            kept_kids = survivors.get(pi, [])
            if original and not kept_kids:
                dropped_parents.append({"parent_index": pi, "reason": "no_children_left"})
            elif len(kept_kids) != len(original):
                out_pairs.append({**pair, "child_contents": kept_kids})
            else:
                out_pairs.append(pair)
        result = {"parent_mode": inp.parent_mode, "parent_child_chunks": out_pairs}
    else:
        for i in sorted(drops):
            dropped_parents.append({"parent_index": i, "reason": "duplicate_parent"})
        result = {
            "parent_mode": inp.parent_mode,
            "parent_child_chunks": [p for i, p in enumerate(pairs) if i not in drops],
        }

    n_exact = sum(1 for e in entries if e["reason"] == "exact")
    n_semantic = len(entries) - n_exact
    cut = max(0, len(entries) - report_cap_entries)
    report: dict[str, Any] = {
        "threshold": threshold,
        "level": level,
        "n_input": n,
        "n_kept": n - len(entries),
        "n_dropped": len(entries),
        "n_exact": n_exact,
        "n_semantic": n_semantic,
        "n_blank": len(blanks),
        "dropped": entries[:report_cap_entries],
        "truncated": cut,
        "method": used_method,
        "method_requested": method,
    }
    if fallback_reason:
        report["fallback_reason"] = fallback_reason
    if auto_reason:
        report["auto_reason"] = auto_reason
    warnings = data_quality_warnings(texts, len(blanks), rows)
    if warnings:
        report["warnings"] = warnings
    if not general:
        parents_cut = max(0, len(dropped_parents) - report_cap_entries)
        report["dropped_parents"] = dropped_parents[:report_cap_entries]
        report["truncated"] += parents_cut

    estimate = int(_text_bytes(result) * 1.2) + len(json.dumps(report).encode("utf-8"))
    if estimate > max_output_bytes:
        raise DedupInputError(
            f"Estimated output size {estimate} bytes is above the limit of {max_output_bytes} "
            "bytes. Split the document into smaller parts."
        )

    summary = (
        f"dropped {len(entries)} of {n} {noun} at {threshold:g} "
        f"({n_exact} exact, {n_semantic} semantic)"
    )
    if blanks:
        summary += f"; {len(blanks)} blank {noun} kept untouched"
    if child_level and dropped_parents:
        summary += f"; {len(dropped_parents)} parents removed (no children left)"
    if used_method != "none":
        summary += f"; method {used_method}"
    for w in warnings:
        short = _SHORT[w["code"]].format(n=SPACELESS_MIN_CHARS)
        summary += f"; warning: {w['count']} {noun} ({w['share']:.0%}) {short}"
    return DedupOutcome(result=result, report=report, summary=summary)
