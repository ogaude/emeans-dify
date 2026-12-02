# Phase 4 live evidence: whole-knowledge-base dedup and Dify rerank latency

Run on 2026-12-01 against a local Dify 1.20.0 stack (compose project `emeans-e2e`), TEI
`cpu-1.10` (`BAAI/bge-small-en-v1.5` for embeddings, `BAAI/bge-reranker-base` for the reranker, 3g cap),
and the CPU e-means sidecar (`backend: cpu`, faiss 1.16.0, numpy 2.5.5). No GPU was used. The owner
approved starting the stack and the Marketplace install of `langgenius/huggingface_tei` into this local
test Dify ("start-full", 2026-12-01). Free memory shown at the gate: 30 GB total, 15 GB available
(`free -g`), no emeans, dify or e2e containers running before the start (about 25 unrelated containers on
the host, left alone).

## Setup

`bash scripts/e2e/run_phase4.sh` (refuses with exit 2 unless `.e2e/phase4-choice.env` holds
`E2E_OWNER_APPROVED=yes`). It packages `emeans_diversity`, brings up Dify, TEI (embedder and reranker) and
the sidecar, installs the plugin, registers the rerank variants `div-cluster-tei` and `div-chain-tei`,
creates the knowledge base `phase4-kb-dedup` (high quality, TEI embedding) and uploads the two fixtures
through the Dataset API with a Dataset API key scoped to that one knowledge base.

- Host access to the sidecar and TEI: both are published on loopback only (`127.0.0.1:18101` sidecar,
  `127.0.0.1:18102` TEI) through the compose overrides `scripts/e2e/compose.phase4-sidecar-ports.yaml` and
  `compose.phase4-tei-ports.yaml`. The KB script runs on the host, not inside a container.
- Keys: the sidecar key is in `.e2e/secrets.env`, the dataset key in `.e2e/phase4-dataset-key.env`
  (mode 600, both gitignored). The console prints the dataset key masked. When the
  `phase4-kb-dedup` knowledge base is re-created, the driver mints a new dataset key and overwrites
  the key file without revoking the old key, which stays valid in the local Dify (scoped to the
  removed dataset). Remove stale keys in the Dify console or with
  `DELETE /console/api/datasets/api-keys/<key id>`.
- Fixtures: `scripts/e2e/fixtures/kb_dedup_older.md` (12 paragraphs on sourdough baking) uploaded first,
  `kb_dedup_newer.md` (12 paragraphs: 5 verbatim copies of older paragraphs, 3 lightly reworded copies,
  4 new ones) uploaded after the older one finished indexing (`kb-upload` waits for indexing, then the
  driver `run_phase4.sh` sleeps 3 s), so `created_at` differs. One paragraph per chunk (separator `\n\n`,
  max 400 tokens, no overlap). Both documents indexed: 12 segments each.

## KB dedup script (PROOF-02)

Commands (keys come from the environment, nothing on the command line):

```bash
set -a; . .e2e/phase4.env; . .e2e/phase4-dataset-key.env; . .e2e/secrets.env; set +a
uv run examples/dedup_knowledge_base.py --dataset-id $DS_ID --embed-protocol tei \
  --report .e2e/phase4-report.json                  # dry run
uv run examples/dedup_knowledge_base.py --dataset-id $DS_ID --apply --from-report .e2e/phase4-report.json
```

The dry run now refuses (exit 2) to replace an existing report, which may hold review edits. To
repeat it, remove `.e2e/phase4-report.json` first or add `--overwrite`.

(`DIFY_API_URL=http://127.0.0.1:18580/v1`, `EMBED_URL=http://127.0.0.1:18102`,
`EMEANS_URL=http://127.0.0.1:18101`, from `.e2e/phase4.env`.)

### Dry run

Output (captured before the summary line gained the `skipped empty N` field; the current script
prints `skipped empty 0` after `skipped not completed 0`): `documents 2, segments compared 24, skipped
disabled 0, skipped not completed 0, duplicates found 8 (5 identical text)`, then `report written ... (dry run, nothing changed in Dify)`. Dataset API state read
back right after the dry run: 24 segments, 24 enabled, 0 disabled.

Report (`method: exact`, threshold 0.95): 8 entries in `dropped`, all in `kb_dedup_newer.md`, all kept
ids in `kb_dedup_older.md`.

| newer position | reason | similarity | preview |
|---|---|---|---|
| 1 | identical_text | 1.0 | Hydration describes the weight of water ... |
| 2 | identical_text | 1.0 | Shaping gives the loaf its final structure ... |
| 3 | identical_text | 1.0 | Scoring is the practice of slashing the ... |
| 4 | identical_text | 1.0 | Cooling the bread on a wire rack for at ... |
| 5 | identical_text | 1.0 | A starter that smells of acetone is usually ... |
| 6 | cosine | 0.9992 | A sourdough starter is a living culture ... |
| 7 | cosine | 0.9970 | Cold proofing in the refrigerator overnight ... |
| 8 | cosine | 0.9918 | Steam in the first part of the bake keeps ... |

The 5 verbatim copies are `identical_text`. The 3 reworded copies came out as `cosine` at 0.9992, 0.9970
and 0.9918, all above the 0.95 threshold (the plan expected about 0.97; the measured values are higher
because bge-small treats these light rewordings as near-identical). The 4 new paragraphs of the newer
document (positions 9 to 12) were not reported.

### Apply

`--apply --from-report .e2e/phase4-report.json` printed `disabled 8 of 8 segments`. Read back through
the Dataset API (`console.py kb-state`):

| | segments | `enabled: true` | `enabled: false` |
|---|---|---|---|
| before apply | 24 | 24 | 0 |
| after apply | 24 | 16 | 8 |

- The 8 segments with `enabled: false` are exactly the 8 `segment_id`s in the report (set equality
  checked in code: true).
- Older document: 12 of 12 still `enabled: true`. Newer document: enabled flags `000000001111`, so
  positions 1 to 8 disabled, 9 to 12 (the new paragraphs) enabled.
- Segment count before == after == 24: nothing deleted. The script has no DELETE code path (`grep -c
  "DELETE\|\.delete("` on `examples/dedup_knowledge_base.py` prints 0), and the stack's nginx access
  log holds 0 `DELETE` requests and 8 requests to `/v1/datasets/.../segments/...` (the 8 disables).

Screenshot: `01-kb-disabled-segments.png` (the newer document's chunk list, chunks 01 to 05 shown
"Disabled"). The page shows no keys.

## Dify latency (PROOF-04)

Layer 2 of the rerank latency: Dify Retrieval Testing (`hit-test`, hybrid search) wall time per rerank
option, measured by `benchmarks/latency_dify.py`: 3 warm-up then 20 timed calls per option, five queries
in rotation, on the phase-3 coffee knowledge base A (16 chunks). Raw records:
`benchmarks/results/latency_dify.jsonl`. The wall time includes the helper's interpreter start and the
console round trip, so only the differences between options carry meaning.

| top_k | pool | option | p50 ms | p95 ms | added over no reranker (p50) | chained over bge (p50) |
|---:|---:|---|---:|---:|---:|---:|
| 3 | 4 | none | 92.9 | 117.4 | 0 | |
| 3 | 4 | bge-reranker-base alone | 189.3 | 249.6 | +96.4 | |
| 3 | 4 | emeans_diversity (div-cluster-tei) | 137.6 | 146.9 | +44.7 | |
| 3 | 4 | emeans_diversity after bge (div-chain-tei) | 312.1 | 398.5 | +219.2 | +122.8 |
| 10 | 11 | none | 97.1 | 104.3 | 0 | |
| 10 | 11 | bge-reranker-base alone | 397.3 | 527.1 | +300.2 | |
| 10 | 11 | emeans_diversity (div-cluster-tei) | 217.9 | 243.5 | +120.8 | |
| 10 | 11 | emeans_diversity after bge (div-chain-tei) | 465.8 | 574.4 | +368.7 | +68.5 |

The plain bge row uses the Marketplace provider `langgenius/huggingface_tei` 0.1.12 with the rerank
model `BAAI/bge-reranker-base` (pointed at `http://tei-rerank:80`). That plugin and model entry were
already installed and active in this local stack from the Phase 2 run, so `run_phase4.sh` found it and
did not install anything from the Marketplace (the `install-marketplace` helper in `console.py` was not
exercised). Host load average: 2.1 before the first option, 5.6 before the last (unrelated workloads), so the tail
percentiles are noisy. Discussion and the caveat about the tiny pool: `benchmarks/README.md`, section
"Through Dify (Retrieval Testing)".

## Gaps

- Not part of this run: parent-child knowledge bases (`doc_forms` was `text_model` only), the `hybrid`
  method (`exact` was used), and a retrieval check that disabled chunks no longer come back.
- The three reworded pairs landed far above the 0.95 threshold, so this run does not probe the threshold
  boundary.
- Latency pools are small (4 and 11 candidates, from a knowledge base of 16 chunks); the Dify
  numbers do not extend to 50 or 100 candidates. The chat path (chatflow) was not timed, only Retrieval
  Testing. The `bge` row is present, so there is no missing configuration.
- Marketplace install route: not exercised, because the provider was already installed (see above).

## Teardown

`bash scripts/e2e/dify_down.sh` (sidecar, TEI embedder and reranker, then Dify), followed by
`docker ps --filter name=emeans-e2e -q` printing nothing. Volumes were kept.
