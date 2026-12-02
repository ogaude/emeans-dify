# Phase 2 end-to-end evidence

Commit ids quoted here refer to the pre-release development history, which is not public; the
public repository starts with a single initial commit.

Run on 2026-11-30 against a local Dify, the packaged `emeans_tools` 0.1.0 plugin and the rebuilt CPU
sidecar (hybrid `/dedup`, `/diversify`). The owner approved starting the stack and chose
"start-with-rerank" (a second TEI container serving a reranker) after seeing memory (30 GB total, 14 GB
available, 7 GB swap used) and the container list (about 25 unrelated containers, none named
`emeans-e2e`). The GPU was not used: CPU sidecar and CPU TEI images only, no ROCm compose override.
The API key and the admin password live only in the gitignored `.e2e/secrets.env` and are never printed
here.

## Setup

| Item | Value |
|---|---|
| Dify | `langgenius/dify-api:1.20.0`, `langgenius/dify-web:1.20.0`, compose project `emeans-e2e` |
| Plugin daemon | `langgenius/dify-plugin-daemon:0.6.15-local` (DAEMON_VERSION) |
| Embedding | TEI `ghcr.io/huggingface/text-embeddings-inference:cpu-1.10`, model `BAAI/bge-small-en-v1.5` (384 dimensions), alias `tei` |
| Rerank | same TEI image, model `BAAI/bge-reranker-base` (3g cap; MiniLM-L-6 was used in the first run), compose profile `rerank`, alias `tei-rerank` (see Gaps: `BAAI/bge-reranker-base` was OOM-killed at the 2 GB cap) |
| Sidecar | image `emeans-server:cpu` (rebuilt from the working tree), `EMEANS_DEVICE=cpu`, API key required |
| Package | `dist/emeans_tools-0.1.0.difypkg`, 143,889 bytes, sha256 `66081d1354738e01b50fc2679d3853cf9cfa1d954a2d8093f33c7d2473d3817e` (same as the 02-05 release build) |
| Plugin identifier | `ogaude/emeans_tools:0.1.0@2cc3acec093b632495d95f0f26a92d3f268235301f42010de98e8316e21d1ab5` |
| Host ports | nginx 18580, ssl 18543, plugin debug 15004 |
| Install path | local `.difypkg` upload (not remote debugging), via `scripts/e2e/console.py upload-install` |

### Local-testing settings

`FORCE_VERIFYING_SIGNATURE=false` is set in the e2e Dify `docker/.env` for local testing only, so an
unsigned `.difypkg` installs. Production installs should keep signature verification on (self-signing
is a V2 item). The same applies to the other settings in `scripts/e2e/dify_up.sh` (`FILES_URL` and
`INTERNAL_FILES_URL`, needed because Dify 1.20.0 plugins fetch uploads through them).

### Reproduce

```bash
E2E_OWNER_APPROVED=yes E2E_RERANK=yes bash scripts/e2e/run_phase2.sh   # bash, not zsh
bash scripts/e2e/sidecar_evidence_p2.sh                                # /health dedup block, /diversify probes
python3 scripts/e2e/run_pipeline.py run <pipeline_id> scripts/e2e/fixtures/general_dups.md \
  '{"Dilmiter":"\\n\\n","Maximum_Chunk_Length":400,"Chunk_Overlap_Length":0,"clean_1":true}'
python3 scripts/e2e/run_pipeline.py outputs <pipeline_id>              # every output of the e-means node
bash scripts/e2e/dify_down.sh
```

`run_phase2.sh` rebuilds the sidecar image (`dify_up.sh` runs `docker compose ... up -d --build`), starts `tei-rerank` only when
`E2E_RERANK=yes`, installs 0.1.0 and generates the pipeline DSLs from the Phase 1 dedup DSLs with
`repoint_pipeline.py --tool ... --set key=value`. That script also regenerates the node's `paramSchemas`
and `output_schema` from the tool yaml, so the editor shows the 0.1.0 parameters (the Method dropdown) and
the new outputs. The general pipeline's user-input variables are required at run time, so
`run_pipeline.py run` takes them as the optional JSON argument (the Phase 1 runs used the same
delimiter and length, with the chunk overlap set to 0 here).

## Install

`run_phase2.sh` packaged 0.1.0 (the pinned dify CLI 0.6.15 checksum was verified), uninstalled the 0.0.3
package left from Phase 1 (`uninstalled ogaude/emeans_tools:0.0.3@8b44...a6b0`), uploaded the new package
and printed `install success`. `list-plugins` shows the identifier above. The tool-provider credential
`e2e` (sidecar URL and key) survived the reinstall (`the credential name 'e2e' is already used` on the
second add), and every run below used it. Five pipelines imported with status `completed` and no
dependency prompt (cluster reorder, cluster representatives, cluster parent-child, dedup exact, dedup
hybrid). The tool page (`02-installed-tools.png`) lists "e-means Tools 0.1.0", LOCAL PLUGIN, "5 ACTIONS
INCLUDED" (dedup, dedup parent-child, cluster, ...).

## Success criterion 1

Hybrid `/dedup` with exact decisions below the configured N and e-means blocking above it, FP32 final
decisions. Sidecar from a container on the Dify network (`scripts/e2e/sidecar_evidence_p2.sh`):

```
GET /health (key): {"version": "0.1.0", "backend": "cpu",
  "dedup": {"hybrid_min_n": 5000, "block_cluster_size": 50, "neighbor_clusters": 5}}
```

Real embeddings, same document through the real tool (`large_doc.md`, 1216 chunks from the general
chunker, delimiter `\n\n`, max length 400, overlap 0, TEI `bge-small-en-v1.5`, threshold 0.95). The input is
below `hybrid_min_n`, so `auto` would pick exact; hybrid was forced with the new Method dropdown
(`tool_configurations.method`) to compare on real data:

| Method setting | `report.method` | `report.method_requested` | fallback_reason | n_input | n_dropped (exact / semantic) | n_kept | Indexed segments |
|---|---|---|---|---|---|---|---|
| Exact | exact | exact | none | 1216 | 52 (15 / 37) | 1164 | 1164 |
| Hybrid | hybrid | hybrid | none | 1216 | 50 (15 / 35) | 1166 | 1166 |

Both summary lines are the node's `text` output: `dropped 52 of 1216 chunks at 0.95 (15 exact, 37
semantic); method exact` and `dropped 50 of 1216 chunks at 0.95 (15 exact, 35 semantic); method hybrid`.
The dropped-index sets were compared from the two reports (both untruncated): the hybrid set is a subset
of the exact set (hybrid minus exact is empty), and exact drops two more, chunk indexes 334 and 778. Of the
37 semantic drops hybrid found 35: semantic recall 35/37 = 0.946 (the first write-up said 0.96, which counted
the 15 exact-text drops that both methods find; 50 of 52 drops overall). No extra drops, consistent with D-03
(hybrid may keep an extra near-duplicate, never drops a non-duplicate). It is not the 0.99 gate: the gate is
the synthetic recall harness in criterion 2, where the border pairs are controlled.

Cause of the two misses (investigated afterwards):

| Chunk | Partner | Similarity | Own cluster | Partner cluster and its rank among the probed clusters |
|---|---|---|---|---|
| 334 | 19 | 0.951192 | 18 | 24, ranked 10th |
| 778 | 215 | 0.954740 | 23 | 15, ranked 8th |

Only the 5 nearest clusters are probed, and this data is low contrast (random words from a vocabulary of about
60, mean pairwise cosine 0.865, nearest-neighbour 0.937, top-8 centroid similarities within about 0.01), so the
partner's cluster was not among them. Sweep: 10 neighbour clusters give recall 1.000 at cluster sizes 25, 50
and 100; a seed sweep at the defaults gave 0.838 to 0.973. The default was raised from 5 to 16 neighbour
clusters after this run, with a low-contrast recall test added (synthetic, 3 seeds, cluster size 50:
5 neighbours 0.960 to 0.987, 10 neighbours 0.980 to 0.993, 16 neighbours 1.000). `auto` never picks hybrid below 5000 chunks and Dify caps
input at 2000, so only an explicit `method=hybrid` is affected. Follow-up after this run: a CPU timing sweep
(5k to 200k vectors, d 384) found hybrid slower than exact at every size on CPU (1.4x to 3.7x on clustered
data, 4x to 11x on low-contrast data at 16 neighbours), and on low-contrast data at 100k its recall fell to
0.85. `auto` now always picks exact on the CPU backend (`meta.auto_reason` `cpu_backend`, `/health`
`dedup.auto_hybrid` false); explicit `method=hybrid` still runs. Redeployed afterwards (see Redeploy).

Correction to the earlier Phase 1 note: the Phase 1 run on the same file reported `dropped 910 of 1216`. That is
not chunk overlap (0 in both runs). Phase 1 sent a real `\n\n` delimiter with `clean_1` false; the Phase 2 runs
sent the literal four-character `\n\n` (from the JSON `"\\n\\n"` in the reproduce command) with `clean_1` true.
With a real newline delimiter, the General Chunker (0.0.7) re-splits every paragraph over 400 characters on
spaces and re-joins with an empty string, giving spaceless chunks (3 spaces across 1216 chunks); with the literal
form nothing matches and another path keeps the spaces (55,488 spaces). BERT tokenisation maps words over 100
characters to `[UNK]`, so 810 chunks became `[CLS][UNK][SEP]`, 316 distinct embeddings, 306 kept and 910
dropped; reproduced exactly on the sidecar. Upstream 0.0.16 decodes escapes (both spellings become real
newlines) and still drops the spaces (3 spaces for both forms). This is a chunker bug, not a dedup bug (upstream issue langgenius/dify-official-plugins#4381, fix PR #4382 open).

## Success criterion 2

Recall harness (no Dify involved). From `02-01-SUMMARY.md` (threshold 0.95, defaults block size 50, m 5):
the gate (drop recall and pair recall) is 1.0000 / 1.0000 at thresholds 0.90, 0.95 and 0.98 on 4000 base
rows plus mixed near-duplicates plus 300 border-straddling pairs, with 108 of 816 exact drops at 0.95
crossing cluster labels (the check requires at least 30). Negative control (neighbor_clusters 0): drop
recall 0.9510, below the 0.99 gate, so the harness can fail.

| size \ m | 1 | 3 | 5 | 8 |
|---|---|---|---|---|
| 20 | 0.9853 / 0.9477 | 0.9963 / 0.9988 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 50 | 0.9804 / 0.9330 | 0.9988 / 0.9984 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |
| 100 | 0.9951 / 0.9933 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 1.0000 / 1.0000 |

Fresh run in this session: `cd emeans-server && uv run pytest -q tests/test_dedup_recall.py` printed
`5 passed, 2 deselected in 1.93s` (the two deselected are the `slow` recall table and 50k timing; the 50k
timing from 02-01 was exact 3.0 s, hybrid 4.4 s with both finding 5000 drops, so hybrid is not a CPU
speedup at that size and the docs say so).

## Success criterion 3

`/diversify` from the Dify network, synthetic 12 vectors in 3 topic groups of 4 (d 8), query close to
group 0, status codes and `selected` from the response (`scripts/e2e/sidecar_evidence_p2.sh`):

| Request | HTTP | selected | meta |
|---|---|---|---|
| cluster, top_n 4 | 200 | [0, 4, 8, 10] | method_used cluster, k_used 4, relevance_source cosine, backend cpu |
| mmr, top_n 4 | 200 | [0, 2, 4, 8] | method_used mmr, relevance_source cosine |
| top_n 0 | 200 | all 12 in input order | method_used all |
| top_n omitted | 200 | all 12 in input order | method_used all |
| 0 vectors (n=0) | 200 | [] | method_used none, n 0 |

Cluster mode returns the best of each cluster first (indexes 0, 4, 8 are one per group) and then fills
by relevance (10). n=1 and top_n >= n are covered by `tests/test_diversify.py` and `test_api_diversify.py`
(unit tests, not repeated here). A first attempt at the n=0 probe with a zero query vector returned
`422 zero_norm`, correct for an invalid query; the probe was fixed to send a unit query.

## Success criterion 4

Cluster tool in knowledge pipelines (published pipeline API, TEI embeddings, `max_chunks` 2000, default
cluster size 10). Segment counts come from the dataset documents API and the dataset UI (screenshots).
All outputs are from the node execution (`run_pipeline.py outputs`).

| Run | Fixture and settings | e-means output | Indexed segments |
|---|---|---|---|
| General, reorder | `general_dups.md`, delimiter `\n\n`, max length 400, `mode=reorder` | `28 chunks -> 3 clusters (reorder)`; `cluster_sizes` [15, 3, 10]; `labels` non-decreasing: fifteen 0, three 1, ten 2 | 28 = result length (`04-cluster-reorder-segments.png`) |
| General, representatives | same fixture, `mode=representatives`, `representative=closest` | `28 chunks -> 3 clusters, kept 3 representatives (closest)`; `labels` [1, 0, 2] (one per kept chunk, in output order); `clusters.dropped` lists the 25 removed chunks with their cluster and representative | 3 = n_output (`05-cluster-representatives-segments.png`) |
| Parent-child, reorder | `parent_child_dups.md`, paragraph parents, child delimiter `\n`, child length 256, `mode=reorder` | `30 parents -> 3 clusters (reorder)`; `cluster_sizes` [4, 18, 8]; labels non-decreasing; `result.parent_child_chunks` entries keep their `child_contents` and `parent_content` | 30 parents (`06-cluster-parent-child-segments.png`) |

Extra outputs on every run: `labels`, `cluster_sizes`, `clusters` (members per cluster, `representative_index`,
`preview`, `dropped`, `k_used`, `n_input`, `n_output`, `n_blank`, `order`). The `text` output is the
one-line summary above. The Knowledge Base node's chunks picker offers `e-means Cluster / result
(General_structure)` next to `General Chunker / result` (`10-kb-picker-cluster-result.png`), and the
pipeline editor shows the node with MODE `reorder` and the full 0.1.0 form (`08-cluster-node-panel.png`,
`07-pipeline-cluster-canvas.png`). The Dedup node's Method dropdown lists Auto, Exact, Hybrid
(`03-dedup-method-dropdown.png`). Run History (clock icon next to Test Run) lists the published run and its
Tracing tab expands the e-means node with its `text`, `files` and `json` outputs (`11-cluster-node-outputs.png`);
the per-node LAST RUN tab says "The results of the last run will be displayed here" for a run made
through the published-run API, so the extra outputs (`labels`, `cluster_sizes`, `clusters`) were read
through the console API rather than in that tab.

## Success criterion 5

Chatflow `Start -> Knowledge Retrieval -> e-means Diversify -> Format results -> Answer`
(`scripts/e2e/apps/diversify_chatflow.yml`, exported with secrets excluded; screenshots
`12-chatflow-canvas.png`, `13-diversify-node-panel.png`, `15-chatflow-answer-log.png`). The knowledge
base is `scripts/e2e/fixtures/diversify_topics.md` (28 short paragraphs on four coffee subtopics:
espresso, roasting, growing regions, health; several near-paraphrases per subtopic), indexed with the
`general_cluster` pipeline (reorder mode, so all 28 chunks are kept, one paragraph per chunk: max length
200, delimiter `\n\n`) and TEI `bge-small-en-v1.5` embeddings, high-quality index, semantic search. Knowledge
Retrieval has top_k 10, no Dify rerank (`reranking_enable` false); e-means Diversify has top_n 3, TEI
embedding model, `method` cluster, the Knowledge Retrieval `result` as `retrieval_results` and
`sys.query` as `query`. The Format results node (a template transform) renders KR top 3 and the diversified
list side by side so the answer is readable without an LLM. Runs use the published app through
`/v1/chat-messages` and read the node executions back with `scripts/e2e/run_chatflow.py`.

Query used for the comparison: "What should I know about coffee: espresso, roasting, where it grows and its
health effects?" (scores are `metadata.score`).

| Run | Knowledge Retrieval (count, first 3) | Diversify result (count <= top_n 3, descending) | report |
|---|---|---|---|
| (a) cluster, no rerank | 10 items; top 3: health 0.719, health 0.711, roasting 0.697 | 3 items: health 0.719, roasting 0.697, growing regions 0.648 (one per subtopic) | `method_used` cluster, `k_used` 3, `score_source` `retrieval`, `n_input` 10, `n_selected` 3 |
| (b) mmr, lambda 0.5 | same 10 | 3 items: health 0.719, health 0.711, roasting 0.697 (identical to plain top 3) | `method_used` mmr, `score_source` `retrieval` |
| (b2) mmr, lambda 0.2 (extra) | same 10 | 3 items: health 0.719, roasting 0.697, espresso crema 0.674 | `method_used` mmr, `score_source` `retrieval` |
| (c) cluster + TEI rerank | same 10 | 3 items: roasting rerank 0.0179 (retrieval 0.697), growing regions 0.0104 (retrieval 0.648), health 0.0083 (retrieval 0.711) | `score_source` `rerank`, `rerank_missing` 0, `method_used` cluster |

Score honesty. In (a) and (b) the KR scores are kept untouched: `metadata.score` of every returned item
equals its Knowledge Retrieval score and the report says `score_source: retrieval`. In (c) the rerank
score replaces `metadata.score` and the original retrieval score is kept in `metadata.original_score`;
results are sorted by the score used. All 10 documents were scored (`rerank_missing` 0), so the rerank
`score_threshold` floor dropped none. The MiniLM scores are small and monotone with relevance only within
this one query, which the report's `score_source` makes explicit; the rerank model was configured in
the tool's optional `Rerank model` field as `cross-encoder/ms-marco-MiniLM-L-6-v2` through the TEI
provider (credentials added over the console API: `server_url http://tei-rerank:80`, `invoke_timeout`,
`max_retries`).

Compared with Knowledge Retrieval alone on the same query: plain top 3 returned two health paragraphs (a
paraphrase pair) and one roasting paragraph; cluster diversify returned one paragraph from each of three
subtopics (health, roasting, growing regions). The first query tried ("How is an espresso shot made and
why does it taste sour?") is a narrow question: KR top 3 were all espresso, cluster diversify returned two
espresso paragraphs and one roasting paragraph (a narrow question has little breadth to offer).
For that narrow query, the diversified top 3 were `0.772, 0.764, 0.587` versus KR's `0.772, 0.764, 0.739`:
the third pick swapped an espresso paraphrase for a roasting paragraph.

D-12 (LLM context picker). With an LLM node added after e-means Diversify in the editor (no model provider
configured, so no model was set), its Context "Set variable" picker offers, under E-MEANS DIVERSIFY, `text`
(String), `files`, `json` and `result` (Array[Object]), and under KNOWLEDGE RETRIEVAL `result`
(Array[Object]) (`14-llm-context-picker.png`). The `report` object is not offered. An LLM node was not run;
the node was removed again afterwards and the exported chatflow has no LLM node.

DSL import check: `console.py import-app` of the committed chatflow DSL returned `completed` and created a
draft app (the import check app was deleted afterwards). Imported apps are drafts, so publish before using
`/v1/chat-messages` (it answers `Workflow not published` otherwise). The exported DSL holds the knowledge base
reference as an encrypted dataset id that only resolves in the workspace it was exported from, so on another
workspace re-select the knowledge base in the Knowledge Retrieval node.

## Redeploy (sidecar main@d2baf51, emeans_tools 0.1.2)

Owner-approved redeploy of the running stack on 2026-11-30, after the follow-up fixes above. Same rules as
the first run: CPU sidecar and CPU TEI only, no GPU, no ROCm override, stack not torn down, TEI rerank
container left as is (`cross-encoder/ms-marco-MiniLM-L-6-v2`).

| Item | Value |
|---|---|
| Sidecar | `emeans-server:cpu` rebuilt from main d2baf51, only that container recreated (compose project `emeans-e2e-sidecar`); `/health` from the Dify network: `dedup` `{"auto_hybrid": false, "hybrid_min_n": 5000, "block_cluster_size": 50, "neighbor_clusters": 16}`, backend cpu |
| Package | `dist/emeans_tools-0.1.2.difypkg`, 146,248 bytes, sha256 `c31183dd45880d054a3e6e5267b1759d7d6ff688dcd75941f1b50120100cc9d2` (pinned dify CLI 0.6.15 checksum verified) |
| Plugin identifier | `ogaude/emeans_tools:0.1.2@1031cd345682a74a3c560a60847a975f0a080a2aa95233353566edcd8c406ef8` |
| Install | 0.1.0 uninstalled, 0.1.2 uploaded and installed (`install success`); the credential `e2e` survived (`the credential name 'e2e' is already used`); Integrations > Tools shows e-means Tools 0.1.2 (`16-installed-tools-0.1.2.png`) |
| Pipelines | re-pointed with `repoint_pipeline.py` (the committed pipeline DSLs now carry the 0.1.2 identifier) and re-imported as `r2 dedup auto`, `r2 dedup exact`, `r2 dedup hybrid`, `r2 cluster reorder` (all `completed`). The chatflow needed no re-import: its tool node stores only the provider id, so it resolved to 0.1.2; its committed DSL dependency was updated to the 0.1.2 identifier |

### SC-1 again: `large_doc.md`, same chunker settings as the first run

Delimiter literal `\n\n` (four characters), max length 400, overlap 0, `clean_1` true, TEI `bge-small-en-v1.5`,
threshold 0.95, run through the real tool in Dify:

| Method setting | `report.method` | `method_requested` | n_input | n_dropped (exact / semantic) | n_kept | Indexed segments |
|---|---|---|---|---|---|---|
| auto | exact | auto | 1216 | 52 (15 / 37) | 1164 | 1164 |
| exact | exact | exact | 1216 | 52 (15 / 37) | 1164 | 1164 |
| hybrid (16 neighbour clusters) | hybrid | hybrid | 1216 | 52 (15 / 37) | 1164 | 1164 |

The three dropped-index lists are identical (52 indexes, including 334 and 778 that the 5-cluster hybrid
missed in the first run). Hybrid semantic recall on this file is now 37/37 (was 35/37) with no extra drops.
`auto` picked exact, as expected on the CPU backend. One expectation did not hold in Dify: `meta.auto_reason`
is not part of the tool's report (the plugin report keeps `method`, `method_requested`, `fallback_reason`
and the counts), so the `cpu_backend` reason was confirmed directly on the sidecar instead: a `/dedup`
request with `method` auto from the Dify network returned `meta` `{"method": "exact", "method_requested":
"auto", "backend": "cpu", ..., "auto_reason": "cpu_backend"}`.

### Dedup warnings (0.1.2) in Dify

Same pipeline (`r2 dedup auto`) on `large_doc.md` with the Phase 1 delimiter form: a real newline pair
(JSON `"\n\n"`, decoded to two newline characters) and `clean_1` false.

| Run | Result | `report.warnings` |
|---|---|---|
| Phase 1 form (real newlines, clean off) | `dropped 910 of 1216 chunks at 0.95 (15 exact, 895 semantic); method exact; warning: 913 chunks (75%) no-space chunks over 100 characters (chunker removed spaces?); warning: 885 chunks (74%) distinct texts share an identical embedding`; 306 indexed segments | `spaceless_chunks` count 913, share 0.7508; `identical_embeddings` count 885, share 0.7369 |
| Normal form (literal delimiter, clean on): the auto, exact and hybrid runs above | `dropped 52 of 1216 ...; method <m>` with no suffix | no `warnings` key in any of the three reports |

The 910 drops reproduce the Phase 1 figure exactly; the summary suffix and both warnings fire on the
spaceless run and nothing fires on the normal run. The warning run used the published-run API on the same
dataset as the auto run, so that dataset now holds a second document (306 segments) next to the 1164 of the
normal run. No screenshot was taken for the warnings (read through the node-executions API, as for the other
outputs).

### SC-5 again: chatflow

Query: "What should I know about coffee: espresso, roasting, where it grows and its health effects?" Same
Knowledge Retrieval top 10 on every run (health 0.719, health 0.711, roasting 0.697, ...). Each run changed
the Diversify node in the draft over the console API, published, and asked the published app once.

| Run | Diversify result (descending) | report |
|---|---|---|
| cluster | health 0.719, roasting 0.697, growing regions 0.648 | `method_used` cluster, `k_used` 3, `score_source` retrieval |
| mmr, lambda 0.5 | health 0.719, roasting 0.697, espresso crema 0.674 (the first run returned the plain top 3 here) | `method_used` mmr, `score_source` retrieval |
| cluster + TEI rerank (MiniLM) | roasting 0.0179 (retrieval 0.697), growing regions 0.0104 (0.648), health 0.0083 (0.711) | `score_source` rerank, `rerank_missing` 0 |

Cluster and rerank match the first run; MMR matches the replay prediction. The chatflow was set back to
`cluster`, no rerank model, and published again afterwards. The sidecar `/diversify` probes
(`sidecar_evidence_p2.sh`) all returned 200; the 12-vector mmr probe now selects `[0, 4, 8, 2]` (it was
`[0, 2, 4, 8]` before the redundancy rescale; same four indexes, different order).

Not repeated in this redeploy: the representatives and parent-child cluster runs and the parent-child dedup
(the `parent_child_*` DSLs were repointed to 0.1.2 but not re-imported or run).

## Redeploy 2 (sidecar main@532e9af, emeans_tools 0.1.3)

Owner-approved on 2026-11-30 ("Redeploy + reranker now"). Same rules: CPU sidecar and CPU TEI only, no GPU,
no ROCm override, stack not torn down. Driven by `E2E_OWNER_APPROVED=yes bash scripts/e2e/run_phase2.sh`
(which now also runs `sidecar_evidence_p2.sh`), then the steps below.

| Item | Value |
|---|---|
| Sidecar | `emeans-server:cpu` rebuilt from main 532e9af (sidecar sources unchanged since 89313dd), only that container recreated; `/health` from the Dify network: backend cpu, `dedup` `{"auto_hybrid": false, "block_cluster_size": 50, "neighbor_clusters": 16}` (no `hybrid_min_n`) |
| Package | `dist/emeans_tools-0.1.3.difypkg`, 146,803 bytes, sha256 `6c7bf91de24358289bc984b5f532c34a33d0d641c455f7467733d4149d409b1c` (pinned dify CLI 0.6.15 checksum verified) |
| Plugin identifier | `ogaude/emeans_tools:0.1.3@ebfb0f107e4897afaf0e1f70bf54107422c65437fe1dda3c636ed23c9bb54601` |
| Install | 0.1.2 uninstalled, 0.1.3 uploaded and installed (`install success`); credential `e2e` survived (`the credential name 'e2e' is already used`); Integrations > Tools shows e-means Tools 0.1.3 (`17-installed-tools-0.1.3.png`) |
| Pipelines and chatflow | the committed pipeline and chatflow DSLs carry the 0.1.3 identifier; the dedup method text in the pipeline DSLs was regenerated from the tool yaml (now "Auto always uses exact search ..."); five pipelines re-imported by `run_phase2.sh` plus `r3 dedup auto`; the chatflow tool node stores only the provider id, so it resolved to 0.1.3 without re-import |

### SC-1 again: `large_doc.md`

Same settings as before (literal `\n\n` delimiter, max length 400, overlap 0, `clean_1` true, TEI
`bge-small-en-v1.5`, threshold 0.95), through the real tool in Dify, full reports read from the node-executions API:

| Method setting | `report.method` | `auto_reason` | n_input | n_dropped (exact / semantic) | n_kept | Indexed segments | warnings |
|---|---|---|---|---|---|---|---|
| auto | exact | `cpu_backend` | 1216 | 52 (15 / 37) | 1164 | 1164 | none |
| exact | exact | (absent) | 1216 | 52 (15 / 37) | 1164 | 1164 | none |
| hybrid (16 neighbour clusters) | hybrid | (absent) | 1216 | 52 (15 / 37) | 1164 | 1164 | none |

`auto` resolved to exact and the 0.1.3 report now carries `auto_reason: cpu_backend` (it was missing in 0.1.2).
Hybrid dropped exactly the same 52 indexes as exact, so on this file the drops do not differ (semantic recall
37/37, no extra or missing drop); the normal run has no `warnings` key.

### SC-5 again: chatflow (published app, one question each)

Same query and Knowledge Retrieval top 10 as before.

| Run | Diversify result (descending) | report |
|---|---|---|
| mmr, lambda 0.5 | health 0.719, roasting 0.697, espresso crema 0.674 | `method_used` mmr, `score_source` retrieval |
| cluster | health 0.719, roasting 0.697, growing regions 0.648 | `k_used` 3, `score_source` retrieval |
| cluster + TEI rerank (bge-reranker-base) | roasting 0.8365 (retrieval 0.655), growing regions 0.0623 (0.648), health 0.0421 (0.711) | `score_source` rerank, `rerank_missing` 0, `original_score` kept on every item |

MMR and cluster match Redeploy 1. The chatflow was set back to cluster with no rerank model and published.

### bge-reranker-base retest

`tei-rerank` recreated with `--model-id BAAI/bge-reranker-base` and `mem_limit: 3g` (was 2g), with the other
Dify containers and the host apps running (`free -g`: 10 to 12 GB available).

| Observation | Value |
|---|---|
| Load peak (first `docker stats` after recreate) | 2.54 GiB of 3 GiB |
| Steady state | 2.03 to 2.05 GiB |
| `RestartCount` / `OOMKilled` | 0 / false after the load, direct `/rerank` calls and three chatflow runs (about 8 minutes of observation; same state at the final check) |
| Direct `/rerank` from the Dify network | scores 0.1062 (relevant) and 0.00004 (unrelated) |

Outcome: stays up; the 2 GB limit was too small (loading peaks near 2.5 GiB), 3 GB is enough, so the earlier
OOM was the cap and not the model. The Dify TEI provider got a rerank model entry `BAAI/bge-reranker-base`
(`server_url http://tei-rerank:80`, credential `e2e-rerank-bge`) and the chatflow's `Rerank model` field was set
to it. The cluster + rerank run above is the result, kept in `compose.tei.yaml`.

Two caveats. First, the first attempt added the model entry through the wrong console endpoint (`POST .../models`
answered success but created nothing), so the chatflow failed with `emeans_diversify failed: Exception` until the
entry was created through `.../models/credentials`. Second, the previous MiniLM entry
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) is still listed in Dify but points at the same `tei-rerank` URL, which now
serves bge, so a run that selects that entry is also scored by bge (TEI ignores the model name in the request). It
can be deleted in the console. The Redeploy 1 rerank scores (0.0179, 0.0104, 0.0083) came from MiniLM and are not
comparable to the bge scores here (a different model with a different scale and a different top pick).

Screenshots: `17-installed-tools-0.1.3.png` (Integrations > Tools), `18-model-provider-bge-reranker.png`
(Integrations > Model Provider, Text Embedding Inference expanded: the MiniLM and bge rerank entries and the
bge-small embedding entry).

## Gaps

- Rerank model swap (closed in Redeploy 2). `BAAI/bge-reranker-base` was OOM-killed at the 2 GB cap (17
  restarts). With `mem_limit: 3g` it loads (peak 2.54 GiB, steady 2.03 GiB) and ran the rerank-first chain with
  0 restarts and no OOM; `compose.tei.yaml` now defaults to it. The MiniLM scores in the first run's SC-5 table
  came from the small cross-encoder and are kept as history.
- Knowledge Retrieval `top_k`. With one knowledge base the node's own `top_k` 10 had no effect: the
  retrieval used the knowledge base's own retrieval setting (`top_k` 3 for a pipeline-created dataset) until
  that was raised to 10 (console `PATCH /datasets/<id>`). Anyone testing diversify needs a knowledge base
  whose retrieval setting returns more than top_n documents. Worth a line in the tool docs.
- Editor LAST RUN. For pipelines run through the published-run API, the node panel's LAST RUN tab says
  "The results of the last run will be displayed here". The outputs are visible under Run History >
  Tracing (`11-cluster-node-outputs.png`, scroll inside OUTPUT for `labels`, `cluster_sizes` and `clusters`)
  and through the node-executions API. The editor Test Run button was not exercised (same as Phase 1).
- MMR at lambda 0.5 with these retrieval scores returned the plain top 3 (b above); at lambda 0.2 it
  diversified (b2). Follow-up investigation: a scale mismatch in `select_mmr`. Relevance was min-max rescaled
  over the candidates but redundancy stayed raw cosine, and with bge embeddings every doc pair is already
  about 0.6 cosine, so the penalty barely separated a paraphrase (0.94) from another subtopic. Fixed after
  this run: redundancy is rescaled over the candidate set too. Replaying these 10 documents through the
  fixed code, lambda 0.3 to 0.5 picks health, roasting, espresso crema; 0.6 to 0.8 picks health, roasting,
  health paraphrase; 0.9 and 1.0 return the plain top 3. Redeployed afterwards: lambda 0.5 now picks health, roasting, espresso crema (see Redeploy).
- Hybrid recall on real data was 35 of 37 semantic drops (0.946, criterion 1); cause found and the default
  neighbour clusters was raised 5 to 16 (redeployed; 52 of 52 on this file, see Redeploy). The Phase 1 versus Phase 2 drop counts on `large_doc.md`
  (910 versus 52) are explained: spaceless chunks from Dify's General Chunker (upstream #4381, PR #4382),
  not overlap. The Phase 2 runs used the literal `\n\n` delimiter.
- Representatives and parent-child cluster runs were checked through the segment counts and the node outputs;
  the parent-child run uses the paragraph mode of the Phase 1 fixture only.
- Not run: GPU paths (the GPU was not used), an LLM answer on top
  of the diversified context, the Marketplace install path.

## Screenshot index

| File | Shows |
|---|---|
| `02-installed-tools.png` | Integrations > Tools: e-means Tools 0.1.0, local plugin, 5 actions |
| `03-dedup-method-dropdown.png` | Dedup node panel: Method dropdown with Auto, Exact, Hybrid |
| `04-cluster-reorder-segments.png` | Knowledge base segments after the reorder cluster run (28 chunks) |
| `05-cluster-representatives-segments.png` | Segments after the representatives run (3 chunks) |
| `06-cluster-parent-child-segments.png` | Segments after the parent-child cluster run (30 parents) |
| `07-pipeline-cluster-canvas.png` | Pipeline canvas with the e-means Cluster node (MODE reorder) |
| `08-cluster-node-panel.png` | Cluster node panel: mode, representative, r, cluster size, k, max chunks |
| `09-kb-node-panel.png` | Knowledge Base node wired to the cluster node's result |
| `10-kb-picker-cluster-result.png` | Chunks picker offering e-means Cluster / result (General_structure) |
| `11-cluster-node-outputs.png` | Run History > Tracing: e-means Cluster node output |
| `12-chatflow-canvas.png` | Chatflow canvas: Start, Knowledge Retrieval, e-means Diversify, Format results, Answer |
| `13-diversify-node-panel.png` | Diversify node panel: retrieval results, query, models, top N, method |
| `14-llm-context-picker.png` | LLM node context picker listing the diversify `result` (D-12) |
| `15-chatflow-answer-log.png` | Logs: the chatflow answer, KR top 3 versus diversified top 3 |
| `16-installed-tools-0.1.2.png` | Integrations > Tools after the redeploy: e-means Tools 0.1.2, local plugin, 5 actions |
| `17-installed-tools-0.1.3.png` | Integrations > Tools after redeploy 2: e-means Tools 0.1.3, local plugin |
| `18-model-provider-bge-reranker.png` | Integrations > Model Provider: TEI models including the `BAAI/bge-reranker-base` rerank entry |

## Sign-off

Owner approved on 2026-11-30 after checking the console following Redeploy 2 (sidecar main@532e9af,
emeans_tools 0.1.3, `BAAI/bge-reranker-base` with `mem_limit: 3g`). The stack was then torn down with
`bash scripts/e2e/dify_down.sh`.

Gaps that remain recorded above (the bge-reranker-base OOM gap is closed):

- Knowledge Retrieval `top_k` follows the knowledge base's own retrieval setting when there is one dataset.
- Editor LAST RUN is empty for published-run pipelines; outputs are under Run History > Tracing. The editor
  Test Run button was not exercised.
- Parent-child cluster run covered the paragraph mode of the Phase 1 fixture only.
- Not run: GPU paths (GPU frozen by the owner), an LLM answer on top of the diversified context, the
  Marketplace install path.
- Reproducibility: the rerank model registration in Dify (TEI provider entry for the reranker) is a manual
  console step, not scripted. The leftover MiniLM model entry was removed together with the stack.
