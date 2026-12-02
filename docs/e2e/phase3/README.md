# Phase 3 end-to-end evidence

Commit ids quoted here refer to the pre-release development history, which is not public; the
public repository starts with a single initial commit.

Run on 2026-12-01 against a local Dify 1.20.0, the packaged `emeans_diversity` 0.1.0 plugin and the CPU
sidecar. The owner approved starting the stack and chose "start-with-rerank-recapture-dedup" (TEI reranker
on, emeans_dedup pipeline re-run on this stack). The GPU was not used: CPU sidecar and CPU TEI images only,
no ROCm compose override. The API key and the admin password live only in the gitignored `.e2e/secrets.env`
and are not printed here.

## Setup

| Item | Value |
|---|---|
| Dify | `langgenius/dify-api:1.20.0`, `langgenius/dify-web:1.20.0`, compose project `emeans-e2e` |
| Plugin daemon | `langgenius/dify-plugin-daemon:0.6.15-local` (DAEMON_VERSION) |
| Embedding | TEI `ghcr.io/huggingface/text-embeddings-inference:cpu-1.10`, `BAAI/bge-small-en-v1.5`, alias `tei` |
| Rerank (chain variant) | same TEI image, `BAAI/bge-reranker-base`, 3g cap, profile `rerank`, alias `tei-rerank` |
| Sidecar | image `emeans-server:cpu` rebuilt from the working tree, `EMEANS_DEVICE=cpu`, API key required |
| Package | `dist/emeans_diversity-0.1.0.difypkg`, 128,520 bytes, sha256 `8e36ac2c5336f8f9f6f6fe687c5cf368193362f88528a4b5f5fcbb109c72e6ad` |
| Package (pipelines) | `dist/emeans_tools-0.1.4.difypkg`, 148,660 bytes, sha256 `f135460baa60ba6d47f4b769e219c284e7851297c69775f0b8b5eab19620d6d0` |
| Plugin identifier | `ogaude/emeans_diversity:0.1.0@91de192116cb6e473e3353ba22152c302a89cffaef84d7a5ff244c1352c826d5` |
| Host ports | nginx 18580, ssl 18543, plugin debug 15004 |
| Install path | local `.difypkg` upload, via `scripts/e2e/console.py upload-install` |

### Local-testing settings

`FORCE_VERIFYING_SIGNATURE=false` is set in the e2e Dify `docker/.env` for local testing only, so an
unsigned `.difypkg` installs. Production installs should keep signature verification on.

### Reproduce

```bash
E2E_OWNER_APPROVED=yes E2E_RERANK=yes E2E_DEDUP_EVIDENCE=recapture bash scripts/e2e/run_phase3.sh   # bash, not zsh
python3 scripts/e2e/console.py hit-test <dataset_id> --query Q --top-k 3 --method hybrid_search \
  --rerank-provider ogaude/emeans_diversity/emeans_diversity --rerank-model div-cluster-tei
python3 scripts/e2e/run_chatflow.py <app_id> "<question>" [--full]
python3 scripts/e2e/console.py patch-kr-node <app_id> --datasets A,B --top-k 3 --no-rerank --publish   # baseline
bash scripts/e2e/dify_down.sh
```

Query used throughout (same as Phase 2): "What should I know about coffee: espresso, roasting, where it grows
and its health effects?" Two knowledge bases from `diversity_topics_a.md` (16 paragraphs) and
`diversity_topics_b.md` (12 paragraphs), each covering the four subtopics espresso, roasting, growing regions
and health, indexed one paragraph per chunk with the `general_cluster` pipeline (reorder mode, TEI embeddings).

## Success criterion 1

The plugin installs from the local package and the model credentials save (RRK-01).

- `list-plugins` shows `ogaude/emeans_diversity:0.1.0@91de1921...c826d5` next to emeans_tools 0.1.4.
- Provider path used: `ogaude/emeans_diversity/emeans_diversity` (confirms RESEARCH A5).
- Model variants registered through `console.py set-model-credentials` (validate, then create; every one
  printed `validate: success` and `create: 201`): `div-cluster-tei`, `div-mmr-tei`, `div-cluster-oai`
  (OpenAI-compatible embedding protocol against the TEI `/v1` route), `div-rr-tei` (round-robin fill,
  cluster count 2) and `div-chain-tei` (upstream TEI rerank, then diversify).
- The first attempt at `div-chain-tei` printed `validate: error upstream rerank endpoint: cannot connect to
  http://tei-rerank:80`: the reranker was still loading. The driver now waits for the reranker before
  registering the chain variant; the retry printed `validate: success`.
- Deliberate bad save (wrong sidecar key, `--validate-only`): `validate: error sidecar: API key rejected by
  the e-means sidecar (401). Check the API key matches EMEANS_API_KEY.` One sentence, prefixed `sidecar:`,
  no key value in it.
- Screenshots: `02-diversity-models.png` (provider page with the five rerank models),
  `02b-credential-form.png` (Add model form: required fields, sidecar API key is a masked secret field),
  `01-installed-plugins.png` (Model Provider page with "e-means Diversity Rerank 0.1.0").
- Secret fields on edit (RESEARCH A11), checked on `div-mmr-tei`: the console API returns the key masked
  (`<first 6 chars>************<last 2 chars>`, the first and last characters only). Editing the non-secret field `lambda` from
  0.5 to 0.4 and sending the secret as Dify's `[__HIDDEN__]` placeholder (what the console form sends for an
  untouched secret field, `web/app/components/base/form/utils/secret-input`) returned 200; the stored
  credential still showed the masked key and `lambda` 0.4, and a hybrid hit-test with `div-mmr-tei`
  afterwards succeeded with the diversified result. Sending the masked string itself instead of the
  placeholder is rejected at validation (`sidecar: API key rejected ... (401)`), which is expected: Dify only
  restores the stored secret for `[__HIDDEN__]` (`core/entities/provider_configuration.py:461,1077`).
  `lambda` was set back to 0.5. The edit went through the console API with the form's payload, not by
  clicking in the form.

## Success criterion 2

Retrieval Testing and a two-knowledge-base chatflow with the diversity rerank model (RRK-02, RRK-04).

### Retrieval Testing, before the order fix (`console.py hit-test`, the same `/hit-testing` route the console uses)

Hybrid search, top_k 3, hybrid candidates come from the vector and keyword legs (5 records before rerank
with top_k 3). Scores are `metadata.score` as returned by Dify.

Dataset A:

| Variant | Records | Results (descending score) |
|---|---|---|
| no rerank | 5 | growing 2.39, roasting 1.24, espresso 1.23, health 0.72, roasting 0.70 (keyword-leg scores, not cosine) |
| div-cluster-tei | 3 | health 0.7187, espresso 0.7075, roasting 0.6972 |
| div-mmr-tei | 3 | health 0.7187, espresso 0.7075, roasting 0.6972 |
| div-cluster-oai | 3 | health 0.7187, espresso 0.7075, roasting 0.6972 |
| div-rr-tei | 3 | health 0.7187, espresso 0.7075, roasting 0.6972 |
| div-chain-tei | 3 | espresso 0.2508, roasting 0.1246, growing 0.0623 (upstream rerank scores) |
| semantic, no rerank | 3 | health 0.7187, espresso 0.7075, roasting 0.6972 |
| semantic, div-cluster-tei | 3 | identical to semantic without rerank (reorder-only path, D-02) |

Dataset B:

| Variant | Records | Results (descending score) |
|---|---|---|
| no rerank | 5 | roasting 1.80, espresso 1.56, processing 0.98, health 0.71, espresso crema 0.67 |
| div-cluster-tei, div-mmr-tei, div-cluster-oai | 3 | health 0.7108, espresso crema 0.6736, processing 0.5046 |
| div-rr-tei | 3 | health 0.7108, espresso crema 0.6736, roasting 0.6585 |
| div-chain-tei | 3 | roasting 0.0818, health 0.0421, processing 0.0000 |
| semantic, no rerank and div-cluster-tei | 3 | health 0.7108, espresso crema 0.6736, roasting 0.6585 |

Observations. Record counts are always at most top_k 3 and scores descend. The diversity scores are the
plugin's cosine relevance (health 0.7187 matches the vector store score 0.71870), not the keyword-leg score
that hybrid search shows without rerank. With a single knowledge base the hybrid candidate pool is only 5
chunks, so there is little to diversify: dataset A with the cluster variant picked health, espresso and
roasting (three subtopics) and left the growing-regions chunk out, which was the top hybrid hit without
rerank. The semantic runs return exactly top_k candidates, so rerank can only reorder them (D-02), which is
what the table shows. The wider pool of the two-knowledge-base chatflow below is where diversification shows.
The UI Retrieval Test page (`03-retrieval-testing-result.png`) was run with the dataset's default vector
search and no rerank: 10 retrieved chunks, scores 0.72, 0.71, 0.70, 0.65, 0.65, all from `diversity_topics_a.md`.
Hybrid with a rerank model in the UI: the knowledge base's retrieval setting on dataset A was switched to
hybrid search, rerank model `div-cluster-tei`, top K 3 (`03c-retrieval-setting-hybrid-rerank.png` shows the
Retrieval Setting dialog), and the Retrieval Test page then returned 3 chunks, all from `diversity_topics_a.md`
(`03b-retrieval-testing-hybrid-rerank.png`: health 0.72, espresso 0.71, growing regions 0.65). The UI result
differed from the console API run above in the third chunk (growing regions in the UI, roasting 0.6972 via
the API); cause and fix are in "Why the UI and the API differed" below. The dataset setting was set back to
semantic search, top K 10 afterwards.

#### Why the UI and the API differed (resolved)

- Same request: the browser's payload (read through the Chrome DevTools protocol, `Network.getRequestPostData`)
  was `{"query": <same text>, "attachment_ids": [], "retrieval_model": {"search_method": "hybrid_search",
  "reranking_enable": true, "reranking_model": {...div-cluster-tei}, "top_k": 3, "score_threshold_enabled":
  false, "reranking_mode": "reranking_model"}}`. `console.py hit-test` sends the same fields (plus
  `score_threshold: null`), so there is no payload difference.
- Same pool, different order: the plugin log of the runs shows the same five candidate scores (0.7187,
  0.7075, 0.6972, 0.6484, 0.6215) but at different positions: the dropped `(index, score)` pairs were
  `[(0, 0.6484), (1, 0.6215)]` in most runs, `[(2, 0.6215), (4, 0.6972)]` in some and
  `[(0, 0.6484), (2, 0.6215)]` in others. Dify's hybrid search runs the vector and keyword legs in threads and
  appends each leg's documents to one shared list from its own thread (`.refs/dify/api/core/rag/datasource/retrieval_service.py:116-173,301`), so the order
  of the same documents handed to the reranker is not stable.
- Order-sensitive clustering: the sidecar seeds e-means (`seed` 1234, `emeans_server/core/cluster.py`), so
  it is deterministic for a given input order, but the initial centres are picked by row position. Five
  real embeddings of that pool, tried in all 120 orders, gave three different selections: roasting + espresso
  + health in 24 orders, growing + espresso + health in 47, growing + roasting + health in 49; the same order
  repeated three times gave the same answer. So the difference was non-determinism of the whole path caused
  by the changing pool order, which is a defect in our sidecar for hybrid search: the same set of chunks
  should give the same diversified result.
- Fix (`184fee1`, extended by `5183298`, see "Order independence"): cluster diversify now clusters the rows in a canonical order (lexicographic on the vector
  components) and maps the labels back (then `_cluster_order_free`; since `5183298` `_diversify_canonical` in `emeans-server/src/emeans_server/core/diversify.py`).
  New test `test_cluster_selection_does_not_depend_on_input_order` failed before (43 differing selections over
  48 permutations) and passes; the sidecar suite passes (185 tests). MMR was not changed and was not
  tested for order dependence at `184fee1`; `5183298` extended the canonical order to MMR and every
  tie (see "Order independence").
- After rebuilding only the sidecar container: the same 5-document pool over all 120 orders gives one
  selection (roasting, espresso, health); 10 console API hit-tests gave the identical three records, and a
  UI Retrieval Test gave health 0.72, espresso 0.71, roasting 0.70 (`03d-retrieval-testing-after-order-fix.png`).
  Before the fix the earlier UI screenshot `03b` showed growing regions 0.65 as the third chunk (a valid but
  different pick from another order). The plugin package did not change.

#### Larger candidate pool (hybrid top_k)

In hybrid search each leg (vector, keyword) retrieves `top_k` chunks, the merged pool is deduplicated and the
reranker returns `top_n = top_k` (`.refs/dify/api/core/rag/datasource/retrieval_service.py:896-923`), so the
pool grows with the same `top_k` that sets how many chunks come back. It is a Dify property, not a harness
setting. Dataset A, hybrid, div-cluster-tei:

| top_k | Pool before rerank (no-rerank records) | Result |
|---|---|---|
| 3 | 5 | health 0.7187, espresso 0.7075, roasting 0.6972 |
| 5 | 8 | health 0.7187, espresso 0.7075, roasting 0.6972, health (racing heart) 0.6522, espresso (machines) 0.6495 |
| 10 | 12 | 10 records; the no-rerank order had growing, roasting, espresso, roasting, espresso first, the diversified order starts health, espresso, roasting, health, espresso, growing |

The two-knowledge-base chatflow gets a 20-chunk pool with node top_k 3 because each knowledge base keeps
its own retrieval top_k 10, which is what the harness sets.

### Chatflow, before the order fix (`p3 diversity chatflow`: Start, Knowledge Retrieval over both knowledge bases, Format results, Answer)

Knowledge Retrieval: two datasets, multiple retrieval, top_k 3, rerank model from the diversity provider.
The plugin log shows it receives 20 candidates (10 per knowledge base) and returns 3.

| Run | KR result (3 items, descending) | Subtopics |
|---|---|---|
| no rerank (`--no-rerank`) | health A 0.7187, health B 0.7108, espresso A 0.7075 | health twice (a paraphrase pair), espresso |
| div-cluster-tei | health A 0.7187, espresso A 0.7075, roasting A 0.6972 | health, espresso, roasting |
| div-mmr-tei | health A 0.7187, espresso A 0.7075, roasting A 0.6972 | health, espresso, roasting |
| div-chain-tei | roasting B 0.8365, espresso A 0.2508, health B (caffeine, adenosine) 0.1574 | roasting, espresso, health (scores are the TEI reranker's) |

The text of each result is the stored segment (`run_chatflow.py --full`). Plugin log line for a diversified
call: `rerank n_docs=20 top_n=3 candidates=20 mode=diversified relevance=cosine returned=3` (and
`relevance=upstream` for the chain variant), plus the `dropped (index, score)` line. The lines reach the
daemon log as `plugin stderr` (confirms RESEARCH A1).

Screenshots: `05-chatflow-canvas.png` (canvas with both knowledge bases wired into Knowledge Retrieval),
`05b-kr-node-rerank.png` (Knowledge Retrieval node panel: both knowledge bases, Retrieval Setting dialog with
Rerank Model `div-cluster-tei`, Top K 3), `06-chatflow-logs.png` (run list), `07-chatflow-run-detail.png`
(a div-cluster-tei run: scores 0.719, 0.707, 0.697 with the three subtopics).

An earlier run, before the fixture heading was removed, returned the heading chunk `# Coffee notes, part B`
(score 0.648) as the third result: the cluster step treats an off-topic title chunk as its own cluster. The
heading line was removed from the fixtures and the two heading segments were deleted from the live knowledge
bases; all numbers above are from after that change. The behaviour (a distinct but low-value chunk can win a
cluster slot) is recorded under Gaps.

## Success criterion 3 (first run, before the order fix; re-captured below)

Retrieval survives a sidecar outage and the plugin logs a fallback (RRK-03). The sidecar was stopped with
`docker compose -p emeans-e2e-sidecar -f emeans-server/compose.yaml -f emeans-server/compose.dify.yaml stop emeans-server`.

| Request during the outage | Result |
|---|---|
| hit-test div-cluster-tei, hybrid, dataset A | 3 records in input order with placeholder scores 1.0000, 0.9999, 0.9998 (growing, roasting, espresso: the no-rerank hybrid order); no error in Dify |
| hit-test div-chain-tei, hybrid, dataset A | 3 records in upstream rerank order with the upstream scores 0.2508, 0.1246, 0.0905 |
| chatflow, div-cluster-tei | workflow run succeeded, Knowledge Retrieval returned 3 items with scores 1.0, 0.9999, 0.9998, the answer node printed them (`08-chatflow-run-outage.png`) |

Daemon log (`docker logs emeans-e2e-plugin_daemon-1 | grep "plugin stderr" | grep fallback`):

```
WARNING emeans_diversity: fallback: returning upstream rerank order (sidecar failed: SidecarDNSError)
INFO emeans_diversity: rerank n_docs=5 top_n=3 candidates=3 mode=fallback relevance=upstream returned=3
WARNING emeans_diversity: fallback: returning input order with placeholder scores (sidecar failed: SidecarDNSError)
INFO emeans_diversity: rerank n_docs=20 top_n=3 candidates=3 mode=fallback relevance=placeholder returned=3
```

The lines carry the exception class only: no document text, no query and no key. The sidecar was started
again (`healthy`) and the same div-cluster-tei hybrid call returned the diversified result (0.7187, 0.7075,
0.6972) again. The embedding-endpoint failure path stays covered by unit tests: stopping TEI would also break
Dify's own dataset embedding. The 08 screenshot is the chatflow run during the outage (scores 1.000).
The Retrieval Test page of the UI has no rerank option for the default vector search, so no UI screenshot of
the hybrid outage run exists; the outage hit-test output is in the table above.

## Re-capture on the fixed sidecar image

Sidecar image rebuilt from commit `5183298` (the container holds `_diversify_canonical`; image
`sha256:28c0e22d...`, built 2026-12-01). This supersedes the `184fee1` image used for the earlier
after-fix check. Every case ran 3 times on the evidence app `p3 diversity chatflow` and datasets A and B
(top_k 3, hybrid search for the hit-tests). All 3 runs were identical in every case (logs:
`.e2e/runs/post-fix-matrix.log`, `.e2e/runs/post-fix-outage.log`).

Hybrid hit-tests (score and first letters of the chunk; H health, E espresso, R roasting, G growing regions):

| Dataset | Variant | Result (3 of 3 identical) | Pre-fix result |
|---|---|---|---|
| A | no rerank | 5 records: G 2.3893, R 1.2431, E 1.2283, H 0.7187, R 0.6972 | same |
| A | div-cluster-tei, div-mmr-tei, div-cluster-oai, div-rr-tei | H 0.7187, E 0.7075, R 0.6972 | cluster varied between H, E, R and H, E, G depending on the pool order |
| A | div-chain-tei | E 0.2508, R 0.1246, G 0.0623 | same |
| B | no rerank | 5 records: R 1.8048, E 1.5614, processing 0.9831, H 0.7108, E 0.6736 | same |
| B | div-cluster-tei, div-mmr-tei, div-cluster-oai, div-rr-tei | H 0.7108, E crema 0.6736, processing 0.5046 | cluster and mmr same; div-rr-tei was H, E crema, R 0.6585 before |
| B | div-chain-tei | R 0.0818, H 0.0421, processing 0.0000 | same |

Two-knowledge-base chatflow (KR top_k 3), 3 of 3 identical per variant:

| Variant | KR result | Pre-fix result |
|---|---|---|
| no rerank | H A 0.7187, H B 0.7108, E A 0.7075 | same |
| div-cluster-tei | H A 0.7187, E A 0.7075, **R B (Maillard) 0.6551** | H A, E A, **R A 0.6972** |
| div-cluster-oai | H A 0.7187, E A 0.7075, R B 0.6551 | not run before |
| div-mmr-tei | H A 0.7187, E A 0.7075, R A 0.6972 | same |
| div-rr-tei | H A 0.7187, H B 0.7108, G A 0.6484 | not run before |
| div-chain-tei | R B 0.8365, E A 0.2508, caffeine/adenosine B 0.1574 | same |

Plainly: the post-fix chatflow cluster result differs from the pre-fix one in the third chunk. Both are a
roasting chunk (the other knowledge base's Maillard paragraph, 0.6551, instead of dataset A's 0.6972). The
earlier pick was one of several outcomes the pool order produced; after the fix there is one outcome, the
same in every run. Dataset B's div-rr-tei hit-test result also changed (processing 0.5046 instead of roasting
0.6585 as third) for the same reason. Nothing else changed.

Outage (sidecar stopped, 3 runs each; fallback WARNING lines counted in the daemon log):

| Request | Result | Daemon log |
|---|---|---|
| hit-test div-cluster-tei, hybrid, A | placeholder scores 1.0000, 0.9999, 0.9998, but the chunk order was not identical: G, R, E in two runs and H, E, R in one | `WARNING emeans_diversity: fallback: returning input order with placeholder scores (sidecar failed: SidecarDNSError)` (6 lines for the cluster hit-tests and the chatflow runs) |
| hit-test div-chain-tei, hybrid, A | upstream order and scores E 0.2508, R 0.1246, R 0.0905 in all 3 | `fallback: returning upstream rerank order (sidecar failed: SidecarDNSError)` (3 lines) |
| chatflow div-cluster-tei | succeeded 3 of 3, scores 1.0, 0.9999, 0.9998 | same placeholder line |

The fallback returns the chunks in the order Dify hands them over, and that order varies between calls
(the same pool-order effect), so the placeholder outage results can differ in order between runs; this is
by design (documented input-order fallback), not a defect. After restart, 3 of 3 normal hit-tests and 3 of 3
chatflow runs returned the diversified result again (H, E, R / H, E, R B 0.6551).

Fixed-driver run: `E2E_P3_TAG=" rerun2" bash scripts/e2e/run_phase3.sh` ran end to end again on the fixed image
(exit 0: plugin kept, all five variants `validate: success`, `create: exists, kept`, 16 + 12 + 22 segments, the
chatflow patched and published); 3 chatflow runs on its app returned H 0.7187, E 0.7075, R 0.6551.

Screenshots on the fixed image: `07b-chatflow-run-detail-fixed-image.png` (health 0.719, espresso 0.707,
roasting 0.655 from dataset B) and `08b-chatflow-run-outage-fixed-image.png` (the same chatflow during the
outage, placeholder scores 1.000). The earlier `07` and `08` are the pre-fix captures.

## Order independence of the diversify selection

Question: does the selection depend on the order the chunks arrive in? Checked on real TEI embeddings of the
real pools (5-chunk hybrid pool in all 120 orders; the 12-chunk top_k 10 hybrid pool and the 28 fixture
paragraphs in 300 random orders each; top_n 3, 5 and 10; cluster, MMR and round-robin fill):

| Case | Before `5183298` | After |
|---|---|---|
| cosine relevance, cluster, 5 / 12 / 28 chunks | 1 selection (since `184fee1`; 3 selections before it for the 5-chunk pool) | 1 selection |
| cosine relevance, MMR, 5 / 12 / 28 chunks | 1 selection (order-free already) | 1 selection |
| exact duplicate rows (12 + 6 duplicates), cluster and MMR | 1 selection | 1 selection |
| provided scores with ties (rounded to 0.1), 12 chunks | cluster 4 / 2 selections, MMR 2 / 1 | 1 |
| provided scores with ties, 28 chunks | cluster 45 / 6, MMR 5 / 4, round-robin 6 | 1 |
| all scores equal, 12 / 28 chunks | cluster 28 / 175, MMR 10 / 26 | 1 |

So with real, distinct cosine scores both methods were already order-free once the clustering was
canonical. Exact score ties were order dependent because every tie was broken by input position (`_ranked`,
the MMR argmax, the round-robin fill) and e-means draws its start by position. The fix (`5183298`) runs the whole
selection in a canonical row order (lexicographic on the vector components) and maps the indices and labels
back, so equal scores are broken by vector content, not position. Exact duplicate vectors keep their input
position as the last tie-break, which cannot change what is selected since their content is the same. Float
summation order was checked empirically (the permutation runs above) and made no difference.

Tests: `emeans-server/tests/test_diversify.py` has order-independence tests for cluster, MMR, tied and equal
scores, round-robin, duplicate rows and label mapping; against the `184fee1` code the tied-score test fails,
the others pass (they guard the property). Sidecar suite: 189 passed. Plugin side
(`plugins/emeans_diversity/tests/test_rerank_invoke.py::test_plugin_flow_does_not_depend_on_input_order`, 60
random orders, MMR through the fake sidecar): same documents, same scores, `index` maps to the right text.
Plugin suite: 158 passed. Reading the plugin flow: relevance is computed per document, the threshold filter is
per document, `(-relevance, position)` is used only for exact relevance ties, and the `max_candidates` window
is the first N chunks by position (documented), not by relevance; with 100 as default and Dify's own top_k
limits this only applies to pools above that cap.

## Success criterion 4

`python3 scripts/sync_shared.py --check` printed `shared client in sync (4 copies)`. Both packages were built
by `scripts/package_plugin.sh` from the generated copies (it runs the same check first, the log line
`shared client in sync (4 copies)` precedes both package builds). Both packages were installed from those
builds: emeans_diversity 0.1.0 and emeans_tools 0.1.4.

## Success criterion 5

PROOF-01 has two halves.

1. emeans_dedup in a knowledge pipeline:
   - Existing evidence: `docs/e2e/phase1/README.md` (Success criterion 4, `09-pipeline-general.png` and the
     segment screenshots) and `docs/e2e/phase2/README.md` (dedup method runs,
     `03-dedup-method-dropdown.png`).
   - Re-captured on this stack (`E2E_DEDUP_EVIDENCE=recapture`): pipeline `p3 dedup`, fixture
     `general_dups.md` (28 chunks), delimiter `\n\n`, max length 400, overlap 0, emeans_tools 0.1.4. The
     e-means Dedup node succeeded with `dropped 6 of 28 chunks at 0.95 (2 exact, 4 semantic); method exact`
     and `auto_reason: cpu_backend` in its report; the Knowledge Base node succeeded and 22 segments (28 - 6)
     were indexed (second run, by the driver, below). Screenshot
     `09-dedup-recapture-documents.png` shows the indexed document `general_dups.md`.
   - emeans_tools behaviour did not change in this phase: only the generated client copies with a header.
2. Diversity rerank in a chatflow: Success criterion 2 above (`05`, `06`, `07` screenshots) and the outage
   behaviour in Success criterion 3.

## Run notes

- Latency: the chatflow runs completed in a few seconds each on CPU; per-call timings were not captured
  (PROOF-04 measures it in Phase 4).
- The Dify database volume was reused from earlier phases, so the console also lists older e2e knowledge
  bases and apps (`p2 diversify chatflow`); they are not involved.

## Harness fixes found during the run

| Fix | Where |
|---|---|
| Knowledge pipelines need their user-input variables at run time (`Dilmiter is required in input form`); the driver passed none | `scripts/e2e/run_phase3.sh` (RUN_INPUTS, also for the dedup recapture) |
| `div-chain-tei` validation failed while the reranker was still loading | `scripts/e2e/run_phase3.sh` waits for `tei-rerank` before registering |
| Fixture heading line was indexed as a chunk and returned as a result | `diversity_topics_a.md`, `_b.md` start with the first paragraph |
| Baseline comparison for the chatflow | `console.py patch-kr-node --no-rerank` |
| Knowledge base name and full chunk text per result | `run_chatflow.py` (`--full`) |

No console route, hit-test payload or import parsing needed a change; those worked as written in 03-06.

### End-to-end run of the fixed driver

`run_phase3.sh` was made safe to re-run against a live stack: `E2E_P3_TAG` is appended to the names of the
knowledge bases, the dedup pipeline and the chatflow it creates (ids go to `.e2e/phase3<tag>.env`), an
already installed `emeans_diversity` of the same version is kept (an uninstall would drop the model
variants; `E2E_REINSTALL=yes` forces it), and `set-model-credentials` reports `exists, kept` for a variant
that is already there. It was then run end to end with `E2E_P3_TAG=" rerun"` and exit 0:
`emeans_diversity 0.1.0 already installed, keeping it`; all five variants validated (`validate: success`,
including `div-chain-tei`, so the reranker wait works); the two knowledge pipelines ran with the inputs (16
and 12 chunks, `2 clusters (reorder)`); the dedup pipeline ran (`dropped 6 of 28`, 22 segments); top_k 10 was
set; the chatflow was imported, patched to the two new knowledge bases with `div-cluster-tei` and
published. A chatflow run on it returned health 0.7187, espresso 0.7075, roasting 0.6972, the same result as
the evidence app. The evidence knowledge bases, app and variants were not touched. The extra knowledge bases
and the `p3 diversity chatflow rerun` app remain in the stack (it is torn down at sign-off). The
`exists, kept` message was added after that run and checked only with `py_compile`.

## Gaps

Closed after the first owner review:

- UI screenshot of hybrid Retrieval Testing with a rerank model: closed (`03b`, `03c`).
- Knowledge Retrieval node panel with the rerank model: closed (`05b`).
- Secret fields on edit (A11): closed, see Success criterion 1 (`[__HIDDEN__]` keeps the stored key).
- Small hybrid pool: a Dify property (pool and result size share `top_k`), not a harness setting; shown with
  top_k 5 and 10 above. Left as a user note: a hybrid pool of `top_k` per leg limits how much diversity is
  available.
- Fixed driver not run end to end: closed, see "End-to-end run of the fixed driver".

Remaining:

- Cluster slot for low-value chunks: a short off-topic chunk (a title) can take a cluster slot. Plugin
  behaviour as designed; users should keep headings out of their chunks.
- The A11 edit was driven through the console API with the form's payload, not by clicking in the credential
  form.
- Latency was not captured (Phase 4).
- Not run: GPU paths (GPU frozen), an LLM answer on top of the diversified context, the Marketplace install
  path.

## Screenshots

| File | Shows |
|---|---|
| `01-installed-plugins.png` | Integrations > Model Provider: e-means Diversity Rerank 0.1.0 listed |
| `02-diversity-models.png` | the five div-* rerank models under the provider |
| `02b-credential-form.png` | Add model form for the provider (sidecar URL, key, embedding fields) |
| `03-retrieval-testing.png` | Retrieval Testing page, empty, with earlier hit-test records listed |
| `03-retrieval-testing-result.png` | Retrieval Testing with the coffee query, default vector search, 10 chunks |
| `03b-retrieval-testing-hybrid-rerank.png` | Retrieval Testing, hybrid search with `div-cluster-tei`, top K 3: 3 chunks |
| `03d-retrieval-testing-after-order-fix.png` | Retrieval Testing, same setting after the sidecar order fix: health, espresso, roasting |
| `03c-retrieval-setting-hybrid-rerank.png` | Retrieval Setting dialog: hybrid search, Rerank Model div-cluster-tei, Top K 3 |
| `05-chatflow-canvas.png` | chatflow canvas, Knowledge Retrieval with both knowledge bases |
| `05b-kr-node-rerank.png` | Knowledge Retrieval node panel: both knowledge bases, rerank model div-cluster-tei, Top K 3 |
| `06-chatflow-logs.png` | chatflow run list, all runs successful |
| `07-chatflow-run-detail.png` | a div-cluster-tei run: three results from different subtopics |
| `07b-chatflow-run-detail-fixed-image.png` | chatflow run on the fixed sidecar image: health, espresso, roasting (dataset B) |
| `08b-chatflow-run-outage-fixed-image.png` | outage run on the fixed sidecar image: placeholder scores 1.000 |
| `08-chatflow-run-outage.png` | the chatflow run during the sidecar outage: placeholder scores 1.000 |
| `09-dedup-recapture-documents.png` | dedup pipeline re-run: indexed `general_dups.md` |

## Sign-off

Owner approved on 2026-12-01 after four review rounds (round 1: gaps listed; round 2: UI versus API result
difference; round 3: re-capture and order dependence; round 4: approved). The review rounds produced the
UI hybrid-plus-rerank and node-panel screenshots, the A11 check, the re-runnable driver, and two sidecar
fixes for input-order dependence (`184fee1`, `5183298`). The stack was then torn down with
`bash scripts/e2e/dify_down.sh` (sidecar, TEI and rerank, and Dify projects).

Remaining gaps:

- A11 (secret fields kept on edit) was driven through the console API with the form's payload, not by
  clicking in the credential form.
- Latency was not captured here (Phase 4, PROOF-04).
- Not run: GPU paths (frozen by the owner), an LLM answer on top of the diversified context, the
  Marketplace install path.
