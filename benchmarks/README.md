# Benchmarks

Reproducible clustering benchmark for emeans-dify: e-means (CPU, and ROCm when a GPU is
available) against Lloyd's baselines, on seeded synthetic embeddings at d = 768. Everything
here is local tooling; it is not part of the sidecar or the plugins, and scikit-learn lives only
in this directory. The `git_sha` in the raw records (the "git" ids under Machine in RESULTS.md)
refers to the pre-release development history, which is not public; the public repository starts
with a single initial commit.

## Run

CPU grid (no GPU needed):

```bash
cd benchmarks
uv sync
uv run python run.py --engines emeans_cpu,lloyd_sklearn,lloyd_faiss --n 50,500 \
  --out .cache/smoke.jsonl --budget 300
uv run python report.py --in .cache/smoke.jsonl --out .cache/SMOKE.md
```

Useful flags: `--n` (default `50,500,10000,100000,1000000`), `--k-regimes size50,fixed100`,
`--seed`, `--budget SECONDS`, `--repeats auto|N`, `--resume` (skip cells already in `--out`
with status `ok`, `skipped` or `timeout`; `error` cells run again, the report shows the latest
record per cell, and a truncated last line is ignored),
`--tag`, `--python PATH` (interpreter used for each cell), and `--pre-cell CMD` (shell command
run before every cell that trains, i.e. not for skipped or already-done cells; a non-zero exit aborts the run, used for the GPU idle check).

GPU rows (e-means ROCm) run later with a ROCm-capable interpreter, for example
`--python /path/to/rocm-venv/bin/python --pre-cell ../scripts/gpu_idle_check.sh --engines
emeans_rocm_bf16c,emeans_rocm_fp32`; they are not run by the CPU commands above.
`scripts/gpu_idle_check.sh` fails closed: it exits 0 only when `rocm-smi` succeeds, lists no
KFD process, and every GPU reports use and VRAM allocation below 10 % (override with
`GPU_IDLE_MAX_USE_PCT` / `GPU_IDLE_MAX_VRAM_PCT`). A missing or failing `rocm-smi` or an
unrecognised output format exits non-zero, so the run aborts. On a machine with a second or
integrated GPU that reports `N/A`, set `GPU_IDLE_DEVICE=<index>` (the `GPU[n]` index from
`rocm-smi`) to check only the benchmarked card; an index `rocm-smi` does not report fails
closed, and any KFD process on the machine still counts as busy.

## Fairness and parameters

| Engine | Label | Work per run | Notes |
|---|---|---|---|
| `emeans_cpu` | e-means (CPU) | 5 epochs | `NumpyEmeans(spherical=True, unused_threshold=0.1)`, as the sidecar calls it |
| `lloyd_sklearn` | Lloyd's (scikit-learn) | up to 25 iterations | `KMeans(init="random", n_init=1, algorithm="lloyd", max_iter=25)`; `n_iter_` recorded |
| `lloyd_faiss` | Lloyd's (faiss) | 25 iterations | `faiss.Kmeans(spherical=True, nredo=1, niter=25)` with `max_points_per_centroid = ceil(N/k) + 1` |
| `emeans_rocm_bf16c` | e-means ROCm (centered BF16) | 5 epochs | centered BF16 cast quantizer, trained on the first 100k rows |
| `emeans_rocm_fp32` | e-means ROCm (FP32) | 5 epochs | no quantizer |

- faiss `Kmeans` subsamples to `max_points_per_centroid * k` rows (default 256 per centroid),
  which would make it train on fewer rows than the other engines. `max_points_per_centroid` is
  raised so nothing is subsampled, and the resolved value is recorded in each record.
- Wall time compares different amounts of work per engine (5 e-means epochs vs up to 25 Lloyd's
  iterations). Iteration counts are printed next to wall time in every table.
- One seed (default 1234) drives data generation and every engine.

## Shared scorer

Every engine's centroids are scored by `scorer.spherical_inertia`: centroids are unit
normalised, each row takes its best cosine, and the inertia is `sum(1 - max cosine)` (FP32
matmul in blocks, float64 accumulation). Scoring runs in the parent process, outside the cell
time budget, so quality is comparable across engines. Tables show it per point.

## Data

`gen.py` builds a seeded unit-norm mixture of 256 cones around a shared direction (`mix-v1`;
cone-to-direction cosine a = 0.6, row-to-cone cosine b = 0.7, mean pairwise cosine about 0.42,
like real embedding sets rather than orthogonal noise). The same seed gives the same bytes. Data
is generated chunk by chunk and cached as a memory-mapped `.npy` under `.cache/`.

## Budget and repeats

- Each repeat runs in its own subprocess with a wall budget (default 1800 s). A cell over budget
  is recorded as `status: timeout` with `budget_s`, never dropped.
- Cells with `k >= N` are recorded as `status: skipped`.
- 3 repeats up to N = 10,000, 1 repeat above; the median wall time is reported. Each repeat does
  an untimed warm-up first.

## Record schema

One JSON object per line: `key`, `dataset`, `engine`, `n`, `d`, `k`, `k_regime`, `seed`,
`status` (`ok`, `timeout`, `skipped`, `error`), `budget_s`, `tag`, `generator` (version and
parameters), `params` (including `unused_threshold`, epochs, iterations), `repeats` (per-repeat
`train_s`, `iterations`, `inertia_cos`, engine extras), `wall_s_median`, `inertia_cos`,
`inertia_per_point`, `iterations`, `versions`, `machine` (CPU model, thread count, threadpools,
git SHA).

## Real-data check

Does the synthetic mixture mislead? A real-embedding set was run through the same engines at
N = 10,000, d = 768, in both k regimes.

- Source: 10,000 paragraphs (200 to 1000 characters, exact duplicates removed, seeded
  selection) from 16 public-domain Project Gutenberg books (ids in each record's
  `dataset_source`, with sha256 of every downloaded file). Downloaded with `realset.py fetch`
  from the Project Gutenberg mirror `gutenberg.pglaf.org` because www.gutenberg.org answered
  "temporarily down for maintenance" (HTTP 503) during the run. The texts are public domain in
  the US; only the recipe and the results are committed, not the texts or the embeddings.
- Model: `BAAI/bge-base-en-v1.5` (768-d, normalised) served by TEI
  `ghcr.io/huggingface/text-embeddings-inference:cpu-1.10`; reproduce with
  `docker compose -f compose.yaml --profile realset up -d`, then `realset.py fetch`, `prepare`,
  `embed`, then `docker compose ... down` before timing.
- Same engines, parameters and shared scorer as the synthetic grid; one run (3 repeats, median).

Criterion, written before the run: at N = 10k the real set misleads the synthetic conclusion if,
in either k regime, (a) the order of the three engines by median wall time differs, or (b) the
wall-time ratio e-means / Lloyd's (faiss) differs by more than 2x between synthetic and real, or
(c) the order of e-means versus each Lloyd's baseline by inertia per point flips.

Real embeddings (`results/realset.jsonl`):

| k regime | Engine | Iterations | Wall s (median) | Inertia per point |
|---|---|---:|---:|---:|
| k = 200 | e-means (CPU) | 5 | 0.351 | 0.21584 |
| k = 200 | Lloyd's (scikit-learn) | 25 | 0.183 | 0.21817 |
| k = 200 | Lloyd's (faiss) | 25 | 0.365 | 0.21879 |
| k = 100 | e-means (CPU) | 5 | 0.340 | 0.22654 |
| k = 100 | Lloyd's (scikit-learn) | 25 | 0.101 | 0.22786 |
| k = 100 | Lloyd's (faiss) | 25 | 0.271 | 0.22798 |

Synthetic, same N, seed and engines (re-run for a like-for-like comparison; the full grid in
RESULTS.md measures synthetic again). The re-run's raw records were not committed; its inertia
values are identical to the committed `results/cpu.jsonl` (the engines are deterministic), and
the committed wall times (0.374 / 0.148 / 0.137 s at k = 200, 0.340 / 0.103 / 0.168 s at k = 100)
give the same engine orders and the same verdict (ratio 2.73 at k = 200, 2.02 at k = 100):

| k regime | Engine | Iterations | Wall s (median) | Inertia per point |
|---|---|---:|---:|---:|
| k = 200 | e-means (CPU) | 5 | 0.351 | 0.18044 |
| k = 200 | Lloyd's (scikit-learn) | 22 | 0.149 | 0.18953 |
| k = 200 | Lloyd's (faiss) | 25 | 0.129 | 0.19263 |
| k = 100 | e-means (CPU) | 5 | 0.336 | 0.21802 |
| k = 100 | Lloyd's (scikit-learn) | 25 | 0.094 | 0.22503 |
| k = 100 | Lloyd's (faiss) | 25 | 0.252 | 0.23031 |

Verdict: **synthetic data misleads (by criterion), in the k = 200 regime only.**

- (a) At k = 200 the wall-time order is Lloyd's (faiss) < Lloyd's (scikit-learn) < e-means on
  synthetic, but Lloyd's (scikit-learn) < e-means < Lloyd's (faiss) on real data. At k = 100
  the order is the same on both (scikit-learn < faiss < e-means). Criterion (a) is met.
- (b) e-means / Lloyd's (faiss) wall-time ratio at k = 200: 2.72 synthetic, 0.96 real; the two
  differ by 2.8x, more than 2x. At k = 100: 1.33 synthetic, 1.25 real. Criterion (b) is met.
- (c) e-means has the lowest inertia per point against both baselines in both regimes, on both
  datasets; no flip. Criterion (c) is not met.

Caveat on the cause: the Lloyd's (faiss) repeats on real data at k = 200 ranged from 0.319 s to
0.432 s, against 0.125 s to 0.130 s on synthetic. This host runs about 25 unrelated containers
and its load average was 9 to 10 during these runs, so part of that spread may be load noise,
not data. The criterion was fixed in advance and the verdict follows it; it was not re-run to
change the outcome. The quality finding (e-means lower inertia per point) is the same on both
datasets. Follow-up: a public 768-d embedding dataset (licence to check) is the planned
gap-closure step.

## Results

Full tables are in [RESULTS.md](RESULTS.md); raw records are in `results/cpu.jsonl` (30 cells:
3 engines x N = 50, 500, 10k, 100k, 1M x 2 k regimes) and `results/realset.jsonl`.

Measured on CPU (Intel Core Ultra 5 225, 10 threads, seed 1234, d = 768, 1800 s budget per
cell). 26 cells are `ok`, 3 are `skipped` (k = 100 at N = 50, so k >= N) and 1 is `timeout`: Lloyd's
(faiss) at N = 1M, k = 20000 did not finish within 1800 s. Lloyd's (scikit-learn) finished that
cell in 896 s (20 iterations) and e-means (CPU) in 645 s (5 epochs). At N = 1M with k = 100 the
three engines took 26.5 s (e-means), 17.2 s (Lloyd's scikit-learn) and 26.5 s (Lloyd's faiss).
At N = 100k, k = 2000 they took 7.7 s, 5.8 s and 10.1 s. In every cell where all three finished
with N >= 10k, e-means has the lowest inertia per point. Wall time compares 5 e-means epochs
with up to 25 Lloyd's iterations (the iteration column in RESULTS.md shows the count); it is not
a like-for-like cost per iteration. Caveat: the host is shared with about 25 unrelated containers
(load average 5 to 10 during the grid), so small timings (under about 1 s) are noisy; for example
Lloyd's (faiss) at N = 10k, k = 100 took 0.168 s in the grid and 0.252 s in the Real-data check
re-run.

## Rerank latency

`latency.py` times the diversity plugin's own rerank path (`run_rerank`, the embedding client and
the sidecar client, imported from `plugins/emeans_diversity`) against a live TEI
(`BAAI/bge-small-en-v1.5`, 384-d, image `text-embeddings-inference:cpu-1.10`) and the CPU sidecar,
both on loopback. Each configuration runs 20 timed calls after 3 warm-ups; p50 and p95 are
nearest-rank values. The grid is candidates 10, 25, 50, 100 x top_n 3, 5 x method cluster, mmr,
plus an `embed only` baseline per candidate count.

At 50 candidates the diversity reranker adds 874 ms (p50, cluster, top_n 3) on CPU: 840 ms
embedding, 20 ms sidecar, the remaining 14 ms is the flow itself (relevance cosine, packing, HTTP
framing). With mmr at top_n 3 the total is 889 ms (878 ms embedding, 9 ms sidecar). The sidecar
step stays between 2.6 and 20.6 ms (p50) over the whole grid, so almost all of the added time is
the embedding call: it grows with the candidate count (168 to 211 ms at 10 candidates, 1,590 to
1,689 ms at 100) and is the cost of embedding the candidates with this model on this CPU, not of
diversifying. The `embed only` baseline (query plus candidates, no sidecar) is 831 ms at 50
candidates, so the diversification step itself costs about 43 ms there (874 ms minus 831 ms, within
the run-to-run noise); a deployment that already holds the candidate vectors would pay only the
sidecar part. The embedding share depends on the TEI model, the CPU and the load: the host was
shared with unrelated workloads (load average 1.4 when it started, about 10 to 12 while it ran), so treat the absolute
numbers as an upper bound on a quiet machine. Full table: [RESULTS.md](RESULTS.md) (section
"Diversity rerank latency"); raw records with model, CPU, thread count and git SHA are in
`results/latency.jsonl`. Layer 2, the same call through Dify, is in "Through Dify (Retrieval Testing)" below.

```bash
cd benchmarks
export EMEANS_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose -p emeans-bench-latency -f compose.yaml --profile latency up -d --build
uv run python latency.py --out results/latency.jsonl          # rerank grid
uv run python latency.py pipeline --out results/pipeline_sizes.jsonl   # /dedup and /cluster
docker compose -p emeans-bench-latency -f compose.yaml --profile latency down
```

### Through Dify (Retrieval Testing)

`latency_dify.py` times Dify's Retrieval Testing for four rerank options on a local Dify 1.20.0 stack,
CPU only (TEI `cpu-1.10`: `BAAI/bge-small-en-v1.5` embeddings, `BAAI/bge-reranker-base` reranker,
the CPU sidecar). Each call is `scripts/e2e/console.py hit-test` (hybrid search) run as a subprocess
and wall-timed, 3 warm-up calls then 20 timed calls per option, five fixed queries in rotation, on the
phase-3 coffee knowledge base A (16 chunks, one paragraph per chunk). The wall time includes the
helper's interpreter start (the same for every option), the console API round trip and Dify's
retrieval, so only the differences between options are meaningful, not the absolute figures. "Pool"
is the number of records the no-reranker call returned (the candidates the reranker sees).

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

At the plan's top_k 3 the diversity rerank adds 44.7 ms over no reranker and the chained variant adds
219.2 ms (122.8 ms more than bge alone). At top_k 10 the figures are 120.8 ms and 368.7 ms (68.5 ms
more than bge alone). The diversity-only option is cheaper than bge alone in these runs because it
embeds the pool with the small bge-small model while bge-reranker-base runs a cross-encoder over every
query and chunk pair; the chained option pays for both. The pools are tiny (4 and 11 chunks), so this
says nothing about the 50 and 100 candidate sizes of the layer-1 table, where the embedding call
dominates (874 ms at 50 candidates). Single-machine run with the host shared with unrelated workloads
(load average 2.1 before the first option, 5.6 before the last), 20 runs per option: the p95 column and the sign of
small differences (the 68.5 ms chained-over-bge figure at top_k 10 is smaller than at top_k 3 although
the pool is larger) are noisy. Raw records: `results/latency_dify.jsonl`.

```bash
bash scripts/e2e/run_phase4.sh        # owner-gated: Dify, TEI, sidecar, knowledge bases
python3 benchmarks/latency_dify.py --dataset-id <phase-3 dataset A id> --top-k 3 10 \
  --out benchmarks/results/latency_dify.jsonl
bash scripts/e2e/dify_down.sh
```

## Where the GPU matters

Only corpus-scale jobs benefit from the GPU; rerank-size and per-document calls are CPU
territory. The GPU half is measured on an AMD Radeon RX 9060 XT
(gfx1200, 16 GB; HIP 7.16.26385) with torch 2.14.0+rocm10.1.0 and emeans-rocm 0.2.11, same seed,
data and parameters as the CPU grid; raw records are in `results/rocm.jsonl`,
`results/gpu_dedup.jsonl` and `results/gpu_recall.jsonl`. The host was shared with unrelated
workloads (load average 3 to 8 during the GPU runs), so small timings are noisy.
`results/gpu_recall.jsonl` was re-run on 2026-12-02 (same versions, idle host) after
`gpu_recall.py` began resetting the peak counter before each measured run: its `peak_gpu_bytes`
are per-variant peaks (the uploaded corpus included), and recall and agreement are identical to
the first run.

**Clustering (e-means ROCm against e-means CPU, same 5 epochs, training time only).** All 20
cells ran (18 `ok`, 2 `skipped` for k >= N); none hit the 1800 s budget or an error. Wall time
excludes the host-to-device copy (about 0.013 s at N = 100k, one outlier at 0.087 s; 0.12 s at N = 1M) and an untimed warm-up in
the same process. Centered BF16 is the recipe the sidecar uses; FP32 is the same trainer without
a quantizer.

| N | k | CPU s | ROCm centered BF16 s | ROCm FP32 s | Speedup (centered BF16 / FP32) |
|---:|---:|---:|---:|---:|---:|
| 500 | 10 | 0.030 | 0.042 | 0.033 | 0.7x / 0.9x |
| 500 | 100 | 0.021 | 0.021 | 0.017 | 1.0x / 1.2x |
| 10,000 | 200 | 0.374 | 0.027 | 0.024 | 13.6x / 15.5x |
| 10,000 | 100 | 0.340 | 0.027 | 0.023 | 12.7x / 14.9x |
| 100,000 | 2,000 | 7.731 | 0.567 | 0.566 | 13.6x / 13.7x |
| 100,000 | 100 | 2.439 | 0.366 | 0.295 | 6.7x / 8.3x |
| 1,000,000 | 20,000 | 644.958 | 3.278 | 23.760 | 197x / 27x |
| 1,000,000 | 100 | 26.483 | 0.850 | 0.618 | 31x / 43x |

Inertia per point is within 0.005 of the CPU e-means in every cell with N >= 10k (for example
0.15713 against 0.15687 at N = 1M, k = 20,000), so the speed is not bought with quality. At
N = 1M, k = 20,000 the centered BF16 cast is 7.2x faster than FP32 on the same GPU; at smaller
sizes the two are close. A cold process pays more on its first call: the 04-06 container smoke
test measured a first `/cluster` training of 3,191 ms at n = 25,000, k = 500, which includes
the Triton kernel build (not a benchmark number). Peak VRAM was 4.34 GB (centered BF16) and
4.07 GB (FP32) at N = 1M, k = 20,000.

**Exact dedup (sidecar `dedup_exact_gpu` against `dedup_exact`, threshold 0.95).** 18 cells
(9 sizes x d = 384 and 768); the kept list and dropped map were identical in every cell. The GPU
is not faster below about 1,000 rows (0.39x at n = 100, 0.91x at n = 500, 1.01x at n = 1,000, d =
384). At the per-document sizes 100 to 2,000 the difference is at most about 0.007 s (d 384: 0.0325 s
CPU against 0.0260 s GPU at n = 2,000), so the GPU buys nothing there. The smallest n at which it
saves more than 0.1 s is 20,000 (0.36 s at d = 384, 0.51 s at d = 768; at n = 5,000 it saves
0.04 s). At n = 200,000 it is 6.4x faster at d = 384 (31.2 s to 4.89 s) and 7.8x at d = 768
(50.5 s to 6.46 s). VRAM peak (allocated / reserved) at n = 200,000 was 1.52 / 2.14 GB (d 384)
and 2.14 / 2.36 GB (d 768).

**Low-contrast hybrid-blocking recall (D-13b).** Blocking with the centered BF16 cast or FP32
stays within 0.021 of CPU recall at 21.5k to 215k rows; the BF16 default falls to 0.399 at 215k rows. The
table is in `emeans-server/README.md`, "GPU results".

Conclusion, from these records: clustering is faster on the GPU from N = 10,000 and by far at
corpus scale (N = 1M, k = 20,000: 3.3 s against 645 s), and exact dedup is worth the GPU from
about n = 20,000 rows. Small jobs (hundreds to a few thousand rows) gain nothing and stay on the
CPU.

**CPU territory.** Rerank-size calls (at most 100 documents) and per-document pipeline
calls (at most 2,000 chunks) are CPU jobs, and the GPU cannot beat the CPU time measured here:

- Rerank (`/diversify` at 10 to 100 candidates): the sidecar step is 2.6 to 20.6 ms at p50 on the
  CPU (`results/latency.jsonl`), inside a total of 184 to 1,708 ms that is almost all embedding.
  The GPU exact dedup above is not faster below about 1,000 rows (0.39x at n = 100), so a GPU
  has no room to shorten a step this small.
- Per-document `/dedup` (exact, threshold 0.95) on the CPU sidecar, HTTP request time at p50: 3.1 ms
  at n = 100, 11.8 ms at 500, 24.2 ms at 1,000 and 49.4 ms at 2,000.
- Per-document `/cluster` (target_cluster_size 50): 8.1 ms at n = 100, 15.7 ms at 500, 25.8 ms at
  1,000 and 46.3 ms at 2,000 (`results/pipeline_sizes.jsonl`, 384-d, 20 runs after 3 warm-ups, the
  host load average was about 10).

Only corpus-scale jobs benefit from the GPU: exact dedup from about 20,000 rows and clustering
from N = 10,000, as the rows above show.

<!-- bench:start -->
### Latency on synthetic data

**Cluster count k = ceil(N / 50)**

| N | k | Engine | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---:|---:|---:|---|
| 50 | 1 | e-means (CPU) | 5 | 0.004 | 0.33292 | ok |
| 50 | 1 | Lloyd's (scikit-learn) | 2 | 0.005 | 0.33292 | ok |
| 50 | 1 | Lloyd's (faiss) | 25 | 0.000 | 0.33292 | ok |
| 50 | 1 | e-means ROCm (centered BF16) | 5 | 0.029 | 0.33292 | ok |
| 50 | 1 | e-means ROCm (FP32) | 5 | 0.022 | 0.33292 | ok |
| 500 | 10 | e-means (CPU) | 5 | 0.030 | 0.31808 | ok |
| 500 | 10 | Lloyd's (scikit-learn) | 13 | 0.008 | 0.32104 | ok |
| 500 | 10 | Lloyd's (faiss) | 25 | 0.001 | 0.32534 | ok |
| 500 | 10 | e-means ROCm (centered BF16) | 5 | 0.042 | 0.31743 | ok |
| 500 | 10 | e-means ROCm (FP32) | 5 | 0.033 | 0.31733 | ok |
| 10000 | 200 | e-means (CPU) | 5 | 0.374 | 0.18044 | ok |
| 10000 | 200 | Lloyd's (scikit-learn) | 22 | 0.148 | 0.18953 | ok |
| 10000 | 200 | Lloyd's (faiss) | 25 | 0.137 | 0.19263 | ok |
| 10000 | 200 | e-means ROCm (centered BF16) | 5 | 0.027 | 0.17593 | ok |
| 10000 | 200 | e-means ROCm (FP32) | 5 | 0.024 | 0.17636 | ok |
| 100000 | 2000 | e-means (CPU) | 5 | 7.731 | 0.15819 | ok |
| 100000 | 2000 | Lloyd's (scikit-learn) | 15 | 5.841 | 0.15876 | ok |
| 100000 | 2000 | Lloyd's (faiss) | 25 | 10.095 | 0.15885 | ok |
| 100000 | 2000 | e-means ROCm (centered BF16) | 5 | 0.567 | 0.15846 | ok |
| 100000 | 2000 | e-means ROCm (FP32) | 5 | 0.566 | 0.15848 | ok |
| 1000000 | 20000 | e-means (CPU) | 5 | 644.958 | 0.15687 | ok |
| 1000000 | 20000 | Lloyd's (scikit-learn) | 20 | 896.485 | 0.15761 | ok |
| 1000000 | 20000 | Lloyd's (faiss) | - | - | - | timeout > 1800 s |
| 1000000 | 20000 | e-means ROCm (centered BF16) | 5 | 3.278 | 0.15713 | ok |
| 1000000 | 20000 | e-means ROCm (FP32) | 5 | 23.760 | 0.15713 | ok |

**Cluster count k = 100**

| N | k | Engine | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---:|---:|---:|---|
| 50 | 100 | e-means (CPU) | - | - | - | skipped (k >= N) |
| 50 | 100 | Lloyd's (scikit-learn) | - | - | - | skipped (k >= N) |
| 50 | 100 | Lloyd's (faiss) | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means ROCm (centered BF16) | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means ROCm (FP32) | - | - | - | skipped (k >= N) |
| 500 | 100 | e-means (CPU) | 5 | 0.021 | 0.19725 | ok |
| 500 | 100 | Lloyd's (scikit-learn) | 8 | 0.008 | 0.19526 | ok |
| 500 | 100 | Lloyd's (faiss) | 25 | 0.006 | 0.20029 | ok |
| 500 | 100 | e-means ROCm (centered BF16) | 5 | 0.021 | 0.19745 | ok |
| 500 | 100 | e-means ROCm (FP32) | 5 | 0.017 | 0.19626 | ok |
| 10000 | 100 | e-means (CPU) | 5 | 0.340 | 0.21802 | ok |
| 10000 | 100 | Lloyd's (scikit-learn) | 25 | 0.103 | 0.22503 | ok |
| 10000 | 100 | Lloyd's (faiss) | 25 | 0.168 | 0.23031 | ok |
| 10000 | 100 | e-means ROCm (centered BF16) | 5 | 0.027 | 0.21971 | ok |
| 10000 | 100 | e-means ROCm (FP32) | 5 | 0.023 | 0.21913 | ok |
| 100000 | 100 | e-means (CPU) | 5 | 2.439 | 0.22184 | ok |
| 100000 | 100 | Lloyd's (scikit-learn) | 25 | 1.154 | 0.22744 | ok |
| 100000 | 100 | Lloyd's (faiss) | 25 | 2.223 | 0.23018 | ok |
| 100000 | 100 | e-means ROCm (centered BF16) | 5 | 0.366 | 0.22316 | ok |
| 100000 | 100 | e-means ROCm (FP32) | 5 | 0.295 | 0.22260 | ok |
| 1000000 | 100 | e-means (CPU) | 5 | 26.483 | 0.22081 | ok |
| 1000000 | 100 | Lloyd's (scikit-learn) | 25 | 17.228 | 0.22984 | ok |
| 1000000 | 100 | Lloyd's (faiss) | 25 | 26.507 | 0.22693 | ok |
| 1000000 | 100 | e-means ROCm (centered BF16) | 5 | 0.850 | 0.22067 | ok |
| 1000000 | 100 | e-means ROCm (FP32) | 5 | 0.618 | 0.22052 | ok |
<!-- bench:end -->
