# Benchmarks

Reproducible clustering and dedup benchmarks for emeans-dify: e-means through emeans-core (on the
CPU, faiss e-means; on an AMD GPU, emeans-rocm through emeans-core's `rocm` extra) against Lloyd's
baselines, on seeded synthetic embeddings at d = 768 and a real-embedding set. The dedup and recall
scripts time the sidecar's own functions, which run on emeans-core as well. Everything here is
local tooling; it is not part of the sidecar or the plugins, and scikit-learn lives only in this
directory.

[RESULTS.md](RESULTS.md) has the v1.1 results first, then the v1.0 records and the v1.0 text of
the READMEs in "v1.0 results (history)". The `git_sha` in the raw records (the "git" ids under
Machine in RESULTS.md) refers, for the v1.0 records, to the pre-release development history, which
is not public; the v1.1 records carry ids of this repository's commits.

## Run

Two environments are needed. CPU steps run in a CPU-only process (no torch installed, or
`HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` empty): this directory's
venv for the clustering grid, and an environment with emeans-server and no torch (for example
`emeans-server/.venv`) for the dedup and recall scripts. GPU steps need a ROCm environment with
emeans-core's `rocm` extra and torch from AMD's wheel index (below, `<rocm venv>`). Run the steps
in this order; the GPU steps read the caches the CPU steps write.

Smoke run on the CPU:

```bash
cd benchmarks
uv sync
uv run python run.py --engines emeans_core_cpu,lloyd_sklearn,lloyd_faiss --n 50,500 \
  --out .cache/smoke.jsonl --budget 300
uv run python report.py --in .cache/smoke.jsonl --out .cache/SMOKE.md
```

Full v1.1 runs, from `benchmarks/`:

```bash
# 1. CPU clustering grid and the real set (this directory's venv)
uv run --frozen python run.py --engines emeans_core_cpu,lloyd_sklearn,lloyd_faiss \
  --out results/v1.1/cpu.jsonl --tag v1.1-cpu
uv run --frozen python run.py --dataset realset --n 10000 \
  --engines emeans_core_cpu,lloyd_sklearn,lloyd_faiss --out results/v1.1/realset.jsonl --tag v1.1-realset

# 2. CPU dedup side and CPU recall stage (emeans-server environment, no torch)
../emeans-server/.venv/bin/python gpu_dedup.py --side cpu --out results/v1.1/dedup_cpu.jsonl
../emeans-server/.venv/bin/python gpu_recall.py --stage cpu --out results/v1.1/gpu_recall.jsonl

# 3. GPU clustering grid (each cell runs in the ROCm interpreter)
uv run --frozen python run.py --engines emeans_core_gpu_bf16c,emeans_core_gpu_fp32 \
  --python <rocm venv>/bin/python \
  --pre-repeat '../scripts/gpu_idle_check.sh && rocm-smi --showuse --showmemuse --showpids' \
  --stop-on-error --out results/v1.1/rocm.jsonl --tag v1.1-rocm

# 4. GPU dedup side, against the CPU decisions of step 2
../scripts/gpu_idle_check.sh && <rocm venv>/bin/python gpu_dedup.py --side gpu \
  --cpu-ref results/v1.1/dedup_cpu.jsonl --out results/v1.1/gpu_dedup.jsonl

# 5. GPU recall: blocking fits on the GPU, then scoring in a CPU-only process
../scripts/gpu_idle_check.sh && <rocm venv>/bin/python gpu_recall.py --stage block-gpu
HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  ../emeans-server/.venv/bin/python gpu_recall.py --stage score --out results/v1.1/gpu_recall.jsonl
```

The GPU dedup side and the GPU recall stage check the cached data (presence and sha256) before they
import torch. A GPU fit that ran on the CPU or in another precision, or a GPU duplicate check that
emeans-core redid on the CPU, stops the step with exit status 3 without writing a record for that
cell. Use the same `--cache`, `--sizes`, `--dims` and `--bases` as the CPU run (the
defaults match).

Useful `run.py` flags: `--n` (default `50,500,10000,100000,1000000`), `--k-regimes size50,fixed100`,
`--seed`, `--budget SECONDS`, `--repeats auto|N`, `--resume` (skip cells already in `--out`
with status `ok`, `skipped` or `timeout`; `error` cells run again, the report shows the latest
record per cell, and a truncated last line is ignored; `report.py` stops on that line and names
it, so delete it before building the report), `--tag`, `--python PATH` (interpreter used
for each cell), `--pre-cell CMD` (shell command run before every cell that trains, i.e. not for
skipped or already-done cells; a non-zero exit aborts the run), `--pre-repeat CMD` and
`--stop-on-error`:

- `--pre-repeat CMD` runs the command before each repeat process of a cell that trains, so the GPU
  is checked before every process that will use it, not only once per cell. A non-zero exit aborts
  the run with exit status 2, and the cell is not recorded.
- `--stop-on-error` stops the grid with exit status 3 after the first cell whose status is `error`
  or `timeout`, so a GPU run does not go on after a failure.

`scripts/gpu_idle_check.sh` fails closed: it exits 0 only when `rocm-smi` succeeds, lists no
KFD process, and every GPU reports use and VRAM allocation below 10 % (override with
`GPU_IDLE_MAX_USE_PCT` / `GPU_IDLE_MAX_VRAM_PCT`). A missing or failing `rocm-smi` or an
unrecognised output format exits non-zero, so the run aborts. On a machine with a second or
integrated GPU that reports `N/A`, set `GPU_IDLE_DEVICE=<index>` (the `GPU[n]` index from
`rocm-smi`) to check only the benchmarked card; an index `rocm-smi` does not report fails
closed, and any KFD process on the machine still counts as busy.

To rebuild RESULTS.md from the committed records:

```bash
uv run --frozen python report.py \
  --in results/v1.1/cpu.jsonl results/v1.1/rocm.jsonl results/v1.1/realset.jsonl \
    results/v1.1/dedup_cpu.jsonl results/v1.1/gpu_dedup.jsonl results/v1.1/gpu_recall.jsonl \
    results/v1.1/latency.jsonl \
  --extra results/v1.1/sidecar-runs.md \
  --v10-in results/cpu.jsonl results/rocm.jsonl results/realset.jsonl results/gpu_dedup.jsonl \
    results/gpu_recall.jsonl results/latency.jsonl results/pipeline_sizes.jsonl \
  --v10-extra results/v1.0-history.md --out RESULTS.md
```

## Fairness and parameters

| Engine | Label | Work per run | Notes |
|---|---|---|---|
| `emeans_core_cpu` | e-means (emeans-core, CPU) | 5 epochs | `emeans_core.fit(spherical=True, init="sample", nepochs=5, unused_threshold=0.1, device="cpu")`, the sidecar's recipe |
| `lloyd_sklearn` | Lloyd's (scikit-learn) | up to 25 iterations | `KMeans(init="random", n_init=1, algorithm="lloyd", max_iter=25)`; `n_iter_` recorded |
| `lloyd_faiss` | Lloyd's (faiss) | 25 iterations | `faiss.Kmeans(spherical=True, nredo=1, niter=25)` with `max_points_per_centroid = ceil(N/k) + 1` |
| `emeans_core_gpu_bf16c` | e-means (emeans-core, GPU, centered BF16) | 5 epochs | same `fit` arguments with `device="gpu", precision="bf16-centered", cpu_fallback=False` |
| `emeans_core_gpu_fp32` | e-means (emeans-core, GPU, FP32) | 5 epochs | same with `precision="fp32"` |

- The GPU engines (and the block-gpu stage of `gpu_recall.py`, same rule from
  `engines.require_rocm_engine`) allow no fallback: a fit that emeans-core ran on the CPU, in
  another precision, on another engine than emeans-rocm (its `info["engine"]` must be exactly
  `emeans-rocm` followed by its version or by `(source checkout)`), or on another rung than
  `rocm-triton` (emeans-core's `native` and `native-stock` rungs are refused) raises
  `GpuFallbackRefused` and the cell is recorded as `error`, never as a GPU row (`gpu_recall.py`
  exits 3, writes nothing for that variant and deletes that variant's older cached blocking).
  `--stage score` in turn refuses cached blockings whose corpus, size, engine, rung, backend or
  precision are wrong, whose k or fit constants (epochs, seed, unused threshold, cluster size) are
  not the script's, that are incomplete (an npz or a json alone), or that come from different
  stacks (versions of emeans-core, emeans-rocm, torch, HIP and faiss-cpu, the GPU, or the
  engine), and asks to run block-gpu again; `report.py` in turn refuses a recall table whose GPU
  rows mix stacks. On a machine
  with a GPU but without a supported emeans-rocm the GPU rows show `error (GpuFallbackRefused)`;
  machines without torch or without a usable GPU record other error names.
- The "Engine source" column of the tables is the e-means engine that emeans-core reports for each
  run (`extras.engine` in the records), shortened, for example with the `NumpyEmeans` suffix
  dropped. When the repeats of a cell ran on different engines, the distinct engines are joined
  with ` / `. A `-` means that no engine was reported (Lloyd's engines and older records do not
  report one) or that the cell did not run to completion (skipped, timeout, error), not an
  unknown engine.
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

`versions` always has `emeans-core` and `emeans-rocm` (null when the package is not installed),
next to faiss-cpu, numpy and scikit-learn; skipped cells carry no `versions`. The e-means extras
record `backend`, `precision`, `engine`, `backend_detail`, `rung` and `assign_s`; GPU repeats add
`h2d_s` (host-to-device copy), `gpu`, `hip`, `emeans_rocm_version`, `memory_estimate_bytes`,
`quantizer` and `peak_mem_bytes`. The dedup (`gpu_dedup.py`) and recall (`gpu_recall.py`) records
carry the same `versions` and `machine` blocks.

## Real-data check

Does the synthetic mixture mislead? A real-embedding set was run through the same engines at
N = 10,000, d = 768, in both k regimes.

- Source: 10,000 paragraphs (200 to 1000 characters, exact duplicates removed, seeded
  selection) from 16 public-domain Project Gutenberg books (ids in each record's
  `dataset_source`, with sha256 of every downloaded file), downloaded with `realset.py fetch`.
  The texts are public domain in the US; only the recipe and the results are committed, not the
  texts or the embeddings.
- Model: `BAAI/bge-base-en-v1.5` (768-d, normalised) served by TEI
  `ghcr.io/huggingface/text-embeddings-inference:cpu-1.10`; reproduce with
  `docker compose -f compose.yaml --profile realset up -d`, then `realset.py fetch`, `prepare`,
  `embed`, then `docker compose ... down` before timing.
- Same engines, parameters and shared scorer as the synthetic grid; one run (3 repeats, median).

Criterion, written before the first run: at N = 10k the real set misleads the synthetic
conclusion if, in either k regime, (a) the order of the three engines by median wall time differs,
or (b) the wall-time ratio e-means / Lloyd's (faiss) differs by more than 2x between synthetic and
real, or (c) the order of e-means versus each Lloyd's baseline by inertia per point flips.

Real embeddings (`results/v1.1/realset.jsonl`):

| k regime | Engine | Iterations | Wall s (median) | Inertia per point |
|---|---|---:|---:|---:|
| k = 200 | e-means (emeans-core, CPU) | 5 | 0.446 | 0.21584 |
| k = 200 | Lloyd's (scikit-learn) | 25 | 0.195 | 0.21817 |
| k = 200 | Lloyd's (faiss) | 25 | 0.375 | 0.21879 |
| k = 100 | e-means (emeans-core, CPU) | 5 | 0.418 | 0.22654 |
| k = 100 | Lloyd's (scikit-learn) | 25 | 0.126 | 0.22783 |
| k = 100 | Lloyd's (faiss) | 25 | 0.255 | 0.22798 |

Synthetic, same N, seed and engines (the N = 10k rows of `results/v1.1/cpu.jsonl`):

| k regime | Engine | Iterations | Wall s (median) | Inertia per point |
|---|---|---:|---:|---:|
| k = 200 | e-means (emeans-core, CPU) | 5 | 0.513 | 0.18044 |
| k = 200 | Lloyd's (scikit-learn) | 22 | 0.154 | 0.18953 |
| k = 200 | Lloyd's (faiss) | 25 | 0.131 | 0.19263 |
| k = 100 | e-means (emeans-core, CPU) | 5 | 0.525 | 0.21802 |
| k = 100 | Lloyd's (scikit-learn) | 25 | 0.108 | 0.22503 |
| k = 100 | Lloyd's (faiss) | 25 | 0.144 | 0.23031 |

Verdict on the v1.1 numbers: **synthetic data misleads (by criterion), in both k regimes.**

- (a) At k = 200 the wall-time order is Lloyd's (faiss) < Lloyd's (scikit-learn) < e-means on
  synthetic, but Lloyd's (scikit-learn) < Lloyd's (faiss) < e-means on real data. At k = 100 the
  order is the same on both (scikit-learn < faiss < e-means). Criterion (a) is met at k = 200.
- (b) e-means / Lloyd's (faiss) wall-time ratio at k = 200: 3.91 synthetic, 1.19 real, a factor
  of 3.28 apart. At k = 100: 3.64 synthetic, 1.64 real, a factor of 2.22. Both are above 2x, so
  criterion (b) is met in both regimes.
- (c) e-means has the lowest inertia per point against both baselines in both regimes, on both
  datasets; no flip. Criterion (c) is not met.

Caveat on the cause: these are timings of a few hundred milliseconds or less on a shared host, and
the synthetic rows come from the full grid run while the real set ran on its own, so part of the
gap may be load, not data. Lloyd's (faiss) moves the most: 0.131 s and 0.144 s on synthetic
against 0.375 s and 0.255 s on real data. The verdict follows the criterion fixed in advance; the
quality finding (e-means lower inertia per point) is the same on both datasets. The v1.0 tables
and verdict (k = 200 only) are in RESULTS.md, "v1.0 results (history)".

## Results

Full tables are in [RESULTS.md](RESULTS.md); raw records are in `results/v1.1/cpu.jsonl` (30
cells: 3 engines x N = 50, 500, 10k, 100k, 1M x 2 k regimes), `results/v1.1/rocm.jsonl` and
`results/v1.1/realset.jsonl`.

Measured on CPU (Intel Core Ultra 5 225, 10 threads, seed 1234, d = 768, 1800 s budget per
cell). 26 cells are `ok`, 3 are `skipped` (k = 100 at N = 50, so k >= N) and 1 is `timeout`:
Lloyd's (faiss) at N = 1M, k = 20000 did not finish within 1800 s. Lloyd's (scikit-learn) finished
that cell in 816 s (20 iterations) and e-means in 699 s (5 epochs). At N = 1M with k = 100 the
three engines took 27.7 s (e-means), 19.9 s (Lloyd's scikit-learn) and 25.3 s (Lloyd's faiss). At
N = 100k, k = 2000 they took 8.83 s, 6.05 s and 9.64 s. In every cell where all three finished with
N >= 10k, e-means has the lowest inertia per point, and at N = 1M, k = 20000 it is lower than
Lloyd's (scikit-learn), the only baseline that finished. Wall time compares 5 e-means epochs with
up to 25 Lloyd's iterations (the iteration column shows the count); it is not a like-for-like cost
per iteration. Caveat: the host is shared with unrelated workloads, and the grids started at a
load average of about 1 and ended at 10 to 12 (partly the runs' own BLAS threads in the N = 1M
cells), so small timings (under about 1 s) are noisy.

## Rerank latency

`latency.py` times the diversity plugin's own rerank path (`run_rerank`, the embedding client and
the sidecar client, imported from `plugins/emeans_diversity`) against a live TEI
(`BAAI/bge-small-en-v1.5`, 384-d, image `text-embeddings-inference:cpu-1.10`) and the CPU sidecar,
both on loopback. Each configuration runs 20 timed calls after 3 warm-ups; p50 and p95 are
nearest-rank values. The grid is candidates 10, 25, 50, 100 x top_n 3, 5 x method cluster, mmr,
plus an `embed only` baseline per candidate count.

At 50 candidates the diversity reranker takes 1,083.5 ms (p50, cluster, top_n 3) on CPU: 1,069.1 ms
embedding, 9.4 ms sidecar, and the remaining 5.1 ms is the flow itself (relevance cosine, packing,
HTTP framing). With mmr at top_n 3 the total is 1,095.4 ms (1,076.0 ms embedding, 15.8 ms
sidecar). The sidecar step stays between 3.0 and 15.8 ms (p50) over the whole grid, so almost all
of the time is the embedding call: it grows with the candidate count (218.1 to 239.7 ms at 10
candidates, 1,998.9 to 2,100.8 ms at 100) and is the cost of embedding the candidates with this
model on this CPU, not of diversifying. The `embed only` baseline (query plus candidates, no
sidecar) took 1,146.5 ms at 50 candidates in the same run, more than the reranker's total: the
spread between runs of the embedding call is larger than the whole sidecar step, so the
diversification itself costs about the sidecar step. A deployment that already holds the candidate
vectors would pay only the sidecar part. The host was loaded during this run (load average 8.1 at
the start, 16.5 at the end), so treat the absolute numbers as an upper bound on a quiet machine.
The sidecar reported backend `cpu` and emeans-core 0.2.5. Full table: [RESULTS.md](RESULTS.md)
(section "Diversity rerank latency"); raw records with model, CPU, thread count and git SHA are in
`results/v1.1/latency.jsonl`.

The same call through Dify (Retrieval Testing on a local Dify stack) was measured in v1.0 and not
re-run in v1.1, since it needs the whole Dify stack; its method and figures are in
[RESULTS.md, "v1.0 results (history)"](RESULTS.md#v10-results-history).

```bash
cd benchmarks
export EMEANS_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose -p emeans-bench-latency -f compose.yaml --profile latency up -d --build
uv run --frozen python latency.py --out results/v1.1/latency.jsonl   # rerank grid
docker compose -p emeans-bench-latency -f compose.yaml --profile latency down   # needs EMEANS_API_KEY set
```

## Where the GPU matters

Only corpus-scale jobs benefit from the GPU; rerank-size and per-document calls are CPU
territory. The GPU half is measured on an AMD Radeon RX 9060 XT (gfx1200, 16 GB; HIP 7.16.26385)
with torch 2.14.0+rocm10.1.0, emeans-core 0.2.5 and emeans-rocm 0.2.16, same seed, data and
parameters as the CPU grid; raw records are in `results/v1.1/rocm.jsonl`,
`results/v1.1/gpu_dedup.jsonl`, `results/v1.1/dedup_cpu.jsonl` and `results/v1.1/gpu_recall.jsonl`.
Every GPU repeat ran on the GPU in the requested precision (no fallback).

**Clustering (e-means on the GPU against e-means on the CPU, both through emeans-core, same 5
epochs, training time only).** All 20 GPU cells ran (18 `ok`, 2 `skipped` for k >= N); none hit
the 1800 s budget or an error. Wall time excludes the host-to-device copy (about 13 ms at
N = 100k, 0.12 to 0.13 s at N = 1M) and an untimed warm-up in the same process. Centered BF16 is
the precision the sidecar uses; FP32 is the same trainer without the cast.

| N | k | CPU s | GPU centered BF16 s | GPU FP32 s | Speedup (centered BF16 / FP32) |
|---:|---:|---:|---:|---:|---:|
| 500 | 10 | 0.017 | 0.041 | 0.043 | 0.41x / 0.39x |
| 500 | 100 | 0.028 | 0.021 | 0.021 | 1.32x / 1.35x |
| 10,000 | 200 | 0.513 | 0.028 | 0.024 | 18.1x / 21.1x |
| 10,000 | 100 | 0.525 | 0.032 | 0.021 | 16.3x / 25.0x |
| 100,000 | 2,000 | 8.829 | 0.358 | 0.549 | 24.7x / 16.1x |
| 100,000 | 100 | 3.070 | 0.355 | 0.285 | 8.66x / 10.8x |
| 1,000,000 | 20,000 | 699.108 | 3.290 | 23.843 | 212x / 29.3x |
| 1,000,000 | 100 | 27.677 | 0.849 | 0.605 | 32.6x / 45.7x |

Inertia per point is within 0.005 of the CPU e-means in every cell with N >= 10k (for example
0.15713 against 0.15687 at N = 1M, k = 20,000), so the speed is not bought with quality. At
N = 1M, k = 20,000 the centered BF16 cast is 7.25x faster than FP32 on the same GPU; at smaller
sizes the two are close. Peak VRAM was 4.14 GB (centered BF16) and 3.87 GB (FP32) at N = 1M,
k = 20,000. This peak covers the whole `emeans_core.fit` call, including its FP32 labelling pass
over every row; the v1.0 peak in RESULTS.md covered the upload and the training only, so the two
peaks do not measure the same work. A cold sidecar process pays more on its first call: its
first `/cluster` at n = 20,000, k = 400 took 4,046 ms with an empty Triton cache (see "Sidecar
measurements (v1.1)" in RESULTS.md; not a benchmark number).

**Exact dedup (the sidecar's `dedup_exact_gpu_report` against `dedup_exact`, both on emeans-core,
threshold 0.95).** 18 cells (9 sizes x d = 384 and 768); the kept list and dropped map were
identical in every cell. The GPU is not faster at n = 100 (0.86x at d = 384, 0.27x at d = 768) and
at n = 500, d = 768 (0.86x). At the per-document sizes 100 to 2,000 the GPU saves at most
0.0082 s (d 384: 0.0141 s CPU against 0.0059 s GPU at n = 2,000), so it buys nothing there. The
smallest n at which it saves more than 0.1 s is 20,000 (0.566 s at d = 384, 0.800 s at d = 768;
at n = 5,000 it saves 0.0449 s and 0.0534 s), which still supports the `EMEANS_GPU_MIN_N` default
of 20000. At n = 200,000 it is 13.6x faster at d = 384 (64.0 s to 4.70 s) and 13.0x at d = 768
(87.8 s to 6.74 s). VRAM peak (allocated / reserved) at n = 200,000 was 0.85 / 0.97 GB (d 384) and
1.17 / 1.32 GB (d 768). The CPU side ran at a load average of up to 13.6, and emeans-core's
CPU exact dedup is slower than the v1.0 code from 50k rows up (v1.0 figures in RESULTS.md,
"v1.0 results (history)"), so read the speedups as an upper bound.

**Hybrid dedup on the CPU (same data, cluster size 50, 16 neighbour clusters).** From 5,000 rows
hybrid dropped every row exact dropped (recall 1.000, no false drop). It is slower than exact up to
20,000 rows (0.776 s against 0.653 s at d = 384) and faster from 50,000 (2.34 s against 3.92 s at
d = 384; 24.7 s against 64.0 s and 44.5 s against 87.8 s at 200,000). This corpus is easy for
blocking; the low-contrast corpus below is not.

**Low-contrast hybrid-blocking recall.** Blocking on the GPU with the centered BF16 cast or FP32
stays within 0.011 of the CPU recall at 21.5k to 215k rows (0.788 and 0.786 against 0.782 at 215k);
the BF16 default falls to 0.539 at 215k. No variant produced a false drop in any of the 16 rows.
The GPU fits take 0.034 to 0.628 s, against 0.549 to 18.953 s for the CPU fit. The table is in
RESULTS.md, "Hybrid dedup recall on the low-contrast corpus".

Conclusion, from these records: clustering is faster on the GPU from N = 10,000 and by far at
corpus scale (N = 1M, k = 20,000: 3.29 s against 699 s), and exact dedup is worth the GPU from
about n = 20,000 rows. Small jobs (hundreds to a few thousand rows) gain nothing and stay on the
CPU.

**CPU territory.** Rerank-size calls (at most 100 documents) and per-document pipeline
calls (at most 2,000 chunks) are CPU jobs, and the GPU cannot beat the CPU time measured here:

- Rerank (`/diversify` at 10 to 100 candidates): the sidecar step is 3.0 to 15.8 ms at p50 on the
  CPU (`results/v1.1/latency.jsonl`), inside a total of 227.1 to 2,119.9 ms that is almost all
  embedding.
- Per-document `/dedup` (exact, threshold 0.95): the CPU exact function time (not HTTP time) is
  1.29 ms at n = 100, 2.24 ms at 500, 4.96 ms at 1,000 and 14.1 ms at 2,000 at d = 384, and
  0.404, 2.09, 6.12 and 15.7 ms at d = 768 (`results/v1.1/dedup_cpu.jsonl`); the GPU exact dedup
  above is not faster at n = 100.
- Per-document HTTP request times for `/dedup` and `/cluster` were measured in v1.0 and not re-run
  in v1.1 (they need the latency stack); they are in
  [RESULTS.md, "v1.0 results (history)"](RESULTS.md#v10-results-history).

Only corpus-scale jobs benefit from the GPU: exact dedup from about 20,000 rows and clustering
from N = 10,000, as the rows above show.

<!-- bench:start -->
### Latency on synthetic data

**Cluster count k = ceil(N / 50)**

| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---|---:|---:|---:|---|
| 50 | 1 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 0.004 | 0.33292 | ok |
| 50 | 1 | Lloyd's (scikit-learn) | - | 2 | 0.005 | 0.33292 | ok |
| 50 | 1 | Lloyd's (faiss) | - | 25 | 0.002 | 0.33292 | ok |
| 50 | 1 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 0.031 | 0.33292 | ok |
| 50 | 1 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 0.027 | 0.33292 | ok |
| 500 | 10 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 0.017 | 0.31808 | ok |
| 500 | 10 | Lloyd's (scikit-learn) | - | 13 | 0.009 | 0.32104 | ok |
| 500 | 10 | Lloyd's (faiss) | - | 25 | 0.001 | 0.32534 | ok |
| 500 | 10 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 0.041 | 0.31743 | ok |
| 500 | 10 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 0.043 | 0.31733 | ok |
| 10000 | 200 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 0.513 | 0.18044 | ok |
| 10000 | 200 | Lloyd's (scikit-learn) | - | 22 | 0.154 | 0.18953 | ok |
| 10000 | 200 | Lloyd's (faiss) | - | 25 | 0.131 | 0.19263 | ok |
| 10000 | 200 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 0.028 | 0.17593 | ok |
| 10000 | 200 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 0.024 | 0.17636 | ok |
| 100000 | 2000 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 8.829 | 0.15819 | ok |
| 100000 | 2000 | Lloyd's (scikit-learn) | - | 15 | 6.045 | 0.15876 | ok |
| 100000 | 2000 | Lloyd's (faiss) | - | 25 | 9.642 | 0.15885 | ok |
| 100000 | 2000 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 0.358 | 0.15846 | ok |
| 100000 | 2000 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 0.549 | 0.15848 | ok |
| 1000000 | 20000 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 699.108 | 0.15687 | ok |
| 1000000 | 20000 | Lloyd's (scikit-learn) | - | 20 | 816.037 | 0.15761 | ok |
| 1000000 | 20000 | Lloyd's (faiss) | - | - | - | - | timeout > 1800 s |
| 1000000 | 20000 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 3.290 | 0.15713 | ok |
| 1000000 | 20000 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 23.843 | 0.15713 | ok |

**Cluster count k = 100**

| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---|---:|---:|---:|---|
| 50 | 100 | e-means (emeans-core, CPU) | - | - | - | - | skipped (k >= N) |
| 50 | 100 | Lloyd's (scikit-learn) | - | - | - | - | skipped (k >= N) |
| 50 | 100 | Lloyd's (faiss) | - | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means (emeans-core, GPU, centered BF16) | - | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means (emeans-core, GPU, FP32) | - | - | - | - | skipped (k >= N) |
| 500 | 100 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 0.028 | 0.19725 | ok |
| 500 | 100 | Lloyd's (scikit-learn) | - | 8 | 0.011 | 0.19526 | ok |
| 500 | 100 | Lloyd's (faiss) | - | 25 | 0.005 | 0.20029 | ok |
| 500 | 100 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 0.021 | 0.19745 | ok |
| 500 | 100 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 0.021 | 0.19626 | ok |
| 10000 | 100 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 0.525 | 0.21802 | ok |
| 10000 | 100 | Lloyd's (scikit-learn) | - | 25 | 0.108 | 0.22503 | ok |
| 10000 | 100 | Lloyd's (faiss) | - | 25 | 0.144 | 0.23031 | ok |
| 10000 | 100 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 0.032 | 0.21971 | ok |
| 10000 | 100 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 0.021 | 0.21913 | ok |
| 100000 | 100 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 3.070 | 0.22184 | ok |
| 100000 | 100 | Lloyd's (scikit-learn) | - | 25 | 1.170 | 0.22744 | ok |
| 100000 | 100 | Lloyd's (faiss) | - | 25 | 2.571 | 0.23018 | ok |
| 100000 | 100 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 0.355 | 0.22316 | ok |
| 100000 | 100 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 0.285 | 0.22260 | ok |
| 1000000 | 100 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 27.677 | 0.22081 | ok |
| 1000000 | 100 | Lloyd's (scikit-learn) | - | 25 | 19.931 | 0.22984 | ok |
| 1000000 | 100 | Lloyd's (faiss) | - | 25 | 25.271 | 0.22693 | ok |
| 1000000 | 100 | e-means (emeans-core, GPU, centered BF16) | emeans-rocm 0.2.16 | 5 | 0.849 | 0.22067 | ok |
| 1000000 | 100 | e-means (emeans-core, GPU, FP32) | emeans-rocm 0.2.16 | 5 | 0.605 | 0.22052 | ok |
<!-- bench:end -->
