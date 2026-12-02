"""Real-embedding sanity set: public-domain Project Gutenberg paragraphs embedded with TEI.

Subcommands: fetch (download books), prepare (split and select 10k paragraphs), embed (call a
running TEI server, write the 768-d cache). Only recipes and results are committed; texts and
embeddings stay under .cache/realset/ (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

CACHE = Path(__file__).parent / ".cache" / "realset"
RAW = CACHE / "raw"
MANIFEST = CACHE / "manifest.json"
PARAGRAPHS = CACHE / "paragraphs.jsonl"
EMBEDDINGS = CACHE / "bge-base.npy"
MODEL_ID = "BAAI/bge-base-en-v1.5"
TEI_IMAGE = "ghcr.io/huggingface/text-embeddings-inference:cpu-1.10"
DIM = 768
TARGET_N = 10_000
MIN_CHARS, MAX_CHARS = 200, 1000
# Public-domain (US) Project Gutenberg ebook ids.
BOOKS = {
    1342: "Pride and Prejudice",
    11: "Alice's Adventures in Wonderland",
    84: "Frankenstein",
    2701: "Moby Dick",
    98: "A Tale of Two Cities",
    1661: "The Adventures of Sherlock Holmes",
    74: "The Adventures of Tom Sawyer",
    345: "Dracula",
    1232: "The Prince",
    174: "The Picture of Dorian Gray",
    1400: "Great Expectations",
    120: "Treasure Island",
    2600: "War and Peace",
    1260: "Jane Eyre",
    76: "Adventures of Huckleberry Finn",
    158: "Emma",
}
_START = re.compile(r"\*\*\* ?START OF .*?\*\*\*", re.IGNORECASE | re.DOTALL)
_END = re.compile(r"\*\*\* ?END OF .*", re.IGNORECASE | re.DOTALL)


def strip_gutenberg(text: str) -> str:
    m = _START.search(text)
    if m:
        text = text[m.end() :]
    return _END.sub("", text, count=1)


def split_paragraphs(text: str) -> list[str]:
    """Drop the Gutenberg header/footer, join wrapped lines, keep 200-1000 character paragraphs."""
    body = strip_gutenberg(text.replace("\r\n", "\n"))
    out: list[str] = []
    for block in re.split(r"\n\s*\n", body):
        para = " ".join(block.split())
        if MIN_CHARS <= len(para) <= MAX_CHARS:
            out.append(para)
    return out


def select(paragraphs: list[tuple[int, str]], n: int = TARGET_N, seed: int = 1234):
    """Deduplicate exact repeats, then pick n deterministically."""
    seen: set[str] = set()
    uniq: list[tuple[int, str]] = []
    for book, para in paragraphs:
        if para not in seen:
            seen.add(para)
            uniq.append((book, para))
    if len(uniq) > n:
        idx = sorted(random.Random(seed).sample(range(len(uniq)), n))
        uniq = [uniq[i] for i in idx]
    return uniq


def dataset_source() -> dict:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    return {
        "name": "Project Gutenberg paragraphs",
        "books": sorted(int(b) for b in manifest.get("books", BOOKS)),
        "sha256": manifest.get("sha256", {}),
        "model": MODEL_ID,
        "tei_image": TEI_IMAGE,
        "dim": DIM,
    }


def load_embeddings(n: int, d: int, seed: int) -> np.ndarray:
    if d != DIM:
        raise ValueError(f"realset is {DIM}-d, got d={d}")
    if n > TARGET_N:
        raise ValueError(f"realset has at most {TARGET_N} rows, got n={n}")
    if not EMBEDDINGS.exists():
        raise FileNotFoundError(f"{EMBEDDINGS} missing: run `python realset.py embed` first")
    x = np.load(EMBEDDINGS, mmap_mode="r")
    if n == len(x):
        return x
    idx = np.sort(np.random.default_rng(seed).choice(len(x), size=n, replace=False))
    return np.ascontiguousarray(x[idx])


def cmd_fetch(_args) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    sums: dict[str, str] = {}
    for book in BOOKS:
        dest = RAW / f"pg{book}.txt"
        if not dest.exists():
            url = f"https://gutenberg.pglaf.org/cache/epub/{book}/pg{book}.txt"
            print(f"fetch {url}", flush=True)
            with urllib.request.urlopen(url, timeout=60) as resp:
                dest.write_bytes(resp.read())
        sums[str(book)] = hashlib.sha256(dest.read_bytes()).hexdigest()
    MANIFEST.write_text(json.dumps({"books": list(BOOKS), "sha256": sums}, indent=2))
    return 0


def cmd_prepare(args) -> int:
    paras: list[tuple[int, str]] = []
    for book in BOOKS:
        text = (RAW / f"pg{book}.txt").read_text(encoding="utf-8", errors="replace")
        paras += [(book, p) for p in split_paragraphs(text)]
    chosen = select(paras, TARGET_N, args.seed)
    with PARAGRAPHS.open("w") as fh:
        for book, para in chosen:
            fh.write(json.dumps({"book": book, "text": para}) + "\n")
    print(f"{len(paras)} candidate paragraphs, {len(chosen)} selected")
    return 0 if len(chosen) == TARGET_N else 1


def cmd_embed(args) -> int:
    rows = [json.loads(line) for line in PARAGRAPHS.read_text().splitlines() if line.strip()]
    texts = [r["text"] for r in rows]
    out = np.empty((len(texts), DIM), dtype=np.float32)
    for start in range(0, len(texts), 32):
        chunk = texts[start : start + 32]
        body = json.dumps({"inputs": chunk, "normalize": True, "truncate": True}).encode()
        req = urllib.request.Request(
            args.url.rstrip("/") + "/embed", body, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            batch = np.asarray(json.loads(resp.read()), dtype=np.float32)
        if batch.shape != (len(chunk), DIM) or not np.isfinite(batch).all():
            raise ValueError(f"bad embedding batch at {start}: shape {batch.shape}")
        out[start : start + len(batch)] = batch
        if (start // 32) % 20 == 0:
            print(f"embedded {start + len(batch)}/{len(texts)}", flush=True)
    np.save(EMBEDDINGS, out)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").set_defaults(fn=cmd_fetch)
    sp = sub.add_parser("prepare")
    sp.add_argument("--seed", type=int, default=1234)
    sp.set_defaults(fn=cmd_prepare)
    se = sub.add_parser("embed")
    se.add_argument("--url", default="http://127.0.0.1:18291")
    se.set_defaults(fn=cmd_embed)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
