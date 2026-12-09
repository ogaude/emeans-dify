# emeans-dify

Français: [README.fr.md](README.fr.md)

**emeans-dify** brings e-means to [Dify](https://dify.ai). e-means is a spherical clustering
algorithm from Meta FAIR ([paper](https://arxiv.org/abs/2611.09501)). This repository adds three
things to a Dify workspace: tools that deduplicate and cluster chunks in knowledge pipelines
(`plugins/emeans_tools`), a rerank model that keeps retrieval results covering different
subtopics (`plugins/emeans_diversity`), and a sidecar service that does the vector math
(`emeans-server/`, CPU by default, optional AMD GPU). A script deduplicates a whole existing
knowledge base (`examples/dedup_knowledge_base.py`).

Your data stays on your infrastructure. The sidecar receives vectors only; text goes only to the
embedding endpoints (and the optional upstream rerank model) you configure yourself. The Dify plugins are thin HTTP clients with no torch,
numpy or ROCm inside.

## Architecture

```mermaid
flowchart LR
  subgraph Dify
    API[Dify API] --> Daemon[Plugin daemon]
    Daemon --> Tools[emeans_tools<br/>dedup, cluster, diversify]
    Daemon --> Rerank[emeans_diversity<br/>rerank model]
  end
  Tools -- vectors --> Sidecar
  Rerank -- vectors --> Sidecar
  Tools -- text --> Embed[Embedding endpoint<br/>workspace model, OpenAI-compatible or TEI]
  Rerank -- text --> Embed
  subgraph Sidecar[emeans-server sidecar, FastAPI, one worker]
    CPU[CPU path<br/>numpy, faiss, e-means]
    GPU[GPU path, optional<br/>torch ROCm, emeans-rocm]
  end
  Script[examples/dedup_knowledge_base.py] -- vectors --> Sidecar
  Script -- text --> Embed
  Script -- "list chunks, enabled: false" --> Dataset[Dify Dataset API]
```

The same diagram as a standalone image: [docs/architecture.svg](docs/architecture.svg).

![Architecture](docs/architecture.svg)

## Quick start on CPU

Requirements: Docker with Compose, a running Dify (1.9.0 or later; tested on 1.20.0), and a local
checkout of this repository.

1. Start the sidecar. Pick a secret for the API key; the sidecar refuses to start without one.

   ```bash
   cd emeans-server
   export EMEANS_API_KEY="$(openssl rand -hex 24)"
   docker compose -f compose.yaml up -d --build
   ```

   To reach it from Dify, join Dify's Docker network (`docker network ls`; `docker_default` for
   the stock `dify/docker` checkout) so the plugin daemon sees `http://emeans-server:8000`:

   ```bash
   export DIFY_NETWORK=docker_default
   docker compose -f compose.yaml -f compose.dify.yaml up -d --build
   ```

   If you route the plugin daemon through Dify's `ssrf_proxy`, set `NO_PROXY=emeans-server` on the
   `plugin_daemon` service, otherwise requests to the private address get a 403.
   For a quick host check, uncomment the `ports` line in `compose.yaml` (it binds 127.0.0.1 only).

2. Build the two plugin packages (the script downloads the pinned `dify` CLI and checks its
   sha256):

   ```bash
   scripts/package_plugin.sh emeans_tools
   scripts/package_plugin.sh emeans_diversity
   ```

   The packages are written to `dist/`.

3. Install them in Dify. The simplest route is the Dify Marketplace (Plugins > Marketplace,
   search "e-means"):
   [e-means Tools](https://marketplace.dify.ai/plugin/ogaude/emeans_tools) and
   [e-means Diversity Rerank](https://marketplace.dify.ai/plugin/ogaude/emeans_diversity) are
   listed there, signed by Dify, so step 2 can be skipped. To install your own build instead, use
   Plugins > Install from local package. Dify's plugin daemon refuses unsigned packages by default.
   For local testing only, set `FORCE_VERIFYING_SIGNATURE=false` in `dify/docker/.env` and restart
   the plugin daemon. The alternative that keeps verification on is
   to sign the packages with your own key (`dify signature generate`, then
   `dify signature sign <pkg> -p <key>.private.pem -c community`) and register the public key with
   `THIRD_PARTY_SIGNATURE_VERIFICATION_ENABLED=true` and
   `THIRD_PARTY_SIGNATURE_VERIFICATION_PUBLIC_KEYS`. See [Marketplace status](#marketplace-status)
   for the versions listed there.

4. Enter the credentials. For **e-means Tools**: Sidecar URL `http://emeans-server:8000` and the
   API key. For the **e-means Diversity Rerank** model (Settings > Model Provider): the same
   sidecar URL and key, plus an embedding endpoint (OpenAI-compatible, or Hugging Face TEI).
   Saving checks the sidecar's authenticated `/health` and gives an error that names the failing
   step without echoing a key.

Sidecar details (API, limits, configuration, errors): [emeans-server/README.md](emeans-server/README.md).

## ROCm (AMD GPU)

The default image is CPU only and runs on any host. The `rocm` image target adds torch with the
ROCm user space (`torch[device-gfx1200]==2.14.0+rocm10.1.0` from AMD's wheel index, never PyPI
torch), `emeans-rocm` and a C compiler for Triton's first-use build. It is about 9 GB and is
built locally; no image is published.

```bash
cd emeans-server
getent group video render        # numeric host group ids for /dev/kfd and /dev/dri
export VIDEO_GID=983 RENDER_GID=987 EMEANS_API_KEY="$(openssl rand -hex 24)"
docker compose -f compose.yaml -f compose.rocm.yaml up -d --build
```

The Dockerfile installs the AMD torch pin with uv `--index-strategy unsafe-best-match`, so uv can
find that exact pin on AMD's index while the other dependencies come from PyPI.

- **What runs on the GPU.** With `EMEANS_DEVICE=auto` (set by `compose.rocm.yaml`), a usable GPU
  and at least `EMEANS_GPU_MIN_N` rows (default 20000): exact `/dedup` and `/cluster` with
  `k < n`. Hybrid dedup and `/diversify` always run on the CPU.
- **Fallback.** The GPU is a fast path, never a requirement. Any GPU error returns the CPU result
  (`meta.backend: "cpu"`, `meta.fallback_reason: "gpu_error"`) and keeps the GPU out of use for
  `EMEANS_GPU_COOLDOWN_S` seconds (default 300). Exact dedup or clustering that would need more
  than `EMEANS_GPU_VRAM_FRACTION` (default 0.5) of free VRAM, or that runs out of GPU memory, runs
  on the CPU (`meta.fallback_reason: "gpu_vram"`, no cooldown).
- **Container access.** `compose.rocm.yaml` passes only `/dev/kfd`, `/dev/dri` and the two numeric
  groups to a non-root user. No `privileged`, no `seccomp=unconfined`.
- **gfx1200 (RX 9060 XT).** The wheel extra `device-gfx1200` carries the kernels for that card, so
  `HSA_OVERRIDE_GFX_VERSION` is not needed and should not be set: for a card the wheel does not
  target it makes ROCm load kernels for another ISA (an untested last resort for unsupported
  cards only). `hipErrorNoBinaryForGPU` means the wheel extra does not match the card; check
  `rocminfo | grep gfx`.
- **Shared card.** Run `rocm-smi --showuse --showmemuse --showpids` before heavy jobs: the sidecar
  shares the GPU with anything else you run, and shows up as a KFD process from its first `/health`
  on.

Same result as the CPU, precisely: identical kept and dropped sets on margin-safe data (no pair
within 1e-5 of the threshold cut) and similarities within 1e-5; pairs within 1e-6 of the cut may
differ, because FP32 matrix products on the GPU do not round like the CPU BLAS.

**NVIDIA and other GPUs.** The CPU path works everywhere. The sidecar's backend probe also names
a CUDA torch build (`backend` in `/health`), but only ROCm on gfx1200 was run and measured
here; the CUDA path is untested.

## Using the plugins

- **e-means Tools** ([plugins/emeans_tools/README.md](plugins/emeans_tools/README.md)): five
  tools for knowledge pipelines and chatflows: e-means Dedup and Dedup (parent-child) drop
  duplicate chunks; e-means Cluster and Cluster (parent-child) group chunks by topic, reorder
  them or keep representatives; e-means Diversify keeps retrieval results that cover different
  topics. Vectors come from the workspace's own embedding model.
- **e-means Diversity Rerank** ([plugins/emeans_diversity/README.md](plugins/emeans_diversity/README.md)):
  a rerank model that embeds the query and the retrieved chunks with your embedding endpoint,
  scores them by cosine similarity and asks the sidecar for a diverse subset (e-means clusters or
  MMR). It can chain after an upstream reranker. It returns a subset only when Dify asks for
  fewer results than it passes in.

Dify does not allow a tool provider and a model provider in one plugin, hence two plugins.

## Whole knowledge base dedup

The pipeline tools see one document at a time. [examples/dedup_knowledge_base.py](examples/README.md)
compares every chunk of every document in a knowledge base: a dry run writes a report and changes
nothing; a second, explicit `--apply --from-report <report>` command disables exactly the listed
chunks. It disables, never deletes, and you can enable the chunks again. The oldest copy is kept.

```bash
uv run examples/dedup_knowledge_base.py --dataset-id <dataset uuid>                  # dry run
uv run examples/dedup_knowledge_base.py --dataset-id <dataset uuid> \
  --apply --from-report dedup-report-<dataset uuid>.json                             # disable
```

Live check on a local Dify 1.20.0 stack (two documents of 12 chunks each): the dry run found 8
duplicates (5 identical text, 3 reworded at cosine 0.9992, 0.9970 and 0.9918), apply disabled 8
of 8 segments, the segment count stayed at 24 and no `DELETE` request was made. Details and gaps:
[docs/e2e/phase4/README.md](docs/e2e/phase4/README.md).

## Benchmarks

e-means (CPU, and ROCm on an AMD GPU) against Lloyd's (scikit-learn) and Lloyd's (faiss), on
seeded synthetic embeddings at d = 768, all engines scored by one shared scorer. Wall time
compares different amounts of work (5 e-means epochs against up to 25 Lloyd's iterations; the
iteration column shows the count), so it is not a cost per iteration. Measured on an Intel Core
Ultra 5 225 (10 threads) and an AMD Radeon RX 9060 XT; the host was shared with about 25 unrelated
containers (load average 3 to 10), so timings under about 1 s are noisy.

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

Highlights from these tables:

- At N = 1,000,000 and k = 20,000, e-means on the CPU took 645 s, Lloyd's (scikit-learn) 896 s,
  and Lloyd's (faiss) did not finish within the 1800 s budget (recorded as a timeout). e-means has
  the lowest inertia per point in every cell with N >= 10k where it was compared (at N = 1M,
  k = 20,000 against Lloyd's (scikit-learn), the only baseline that finished).
- Lloyd's (scikit-learn) is faster than CPU e-means in every cell except N = 1M, k = 20,000 (for
  example 17.2 s against 26.5 s at N = 1M, k = 100). The CPU case for e-means is quality per point, and the
  corpus-scale cell above.
- Parity caveat: the engines do different amounts of work and the data is synthetic; read the
  tables as measurements of this setup, not as a ranking of the algorithms.

**Real-data check.** Does the synthetic data mislead? The same engines ran on 10,000 paragraphs of
public-domain books embedded with `BAAI/bge-base-en-v1.5` (768-d), N = 10,000. Verdict, by a
criterion written before the run: **synthetic data misleads at k = 200 only.** At k = 200 the
wall-time order of the engines differs (Lloyd's (scikit-learn) < e-means < Lloyd's (faiss) on real
data, against Lloyd's (faiss) < Lloyd's (scikit-learn) < e-means on synthetic) and the
e-means / Lloyd's (faiss) wall-time ratio moves from 2.72 to 0.96. At k = 100 the order is the
same on both. In both regimes e-means has the lowest inertia per point on both datasets. Part of
the k = 200 gap may be load noise on the shared host. Full discussion:
[benchmarks/README.md](benchmarks/README.md); all tables, including the real-data, GPU dedup and
latency ones: [benchmarks/RESULTS.md](benchmarks/RESULTS.md); raw records in
`benchmarks/results/*.jsonl`.

To refresh the table above from the committed records:

```bash
cd benchmarks
uv run --frozen python report.py --in results/cpu.jsonl results/rocm.jsonl --readme ../README.md
```

## Rerank latency

The diversity rerank adds a cost at query time. Measured through the plugin's own code against a
live TEI (`BAAI/bge-small-en-v1.5`) and the CPU sidecar, 20 timed calls after 3 warm-ups:

- **At 50 candidates the diversity reranker adds 874 ms (p50, cluster, top_n 3)** on the CPU: 840
  ms embedding, 20 ms sidecar, the rest is the flow itself. An `embed only` baseline is 831 ms at
  50 candidates, so almost all of the added time is the embedding call, not the diversification;
  the sidecar step stays between 2.6 and 20.6 ms (p50) over the whole grid (10 to 100 candidates).
  The host was loaded (load average about 10 to 12), so treat these as an upper bound.
- **Through Dify** (Retrieval Testing on a local Dify 1.20.0, CPU, small knowledge base): at top_k
  3 the diversity rerank adds 44.7 ms over no reranker, `bge-reranker-base` alone adds 96.4 ms and
  the diversity rerank chained after bge adds 219.2 ms. At top_k 10 the figures are 120.8 ms,
  300.2 ms and 368.7 ms. The pools are tiny (4 and 11 chunks), so this says nothing about 50 or
  100 candidates, and the absolute figures include the helper's own overhead.

Tables and method: [benchmarks/README.md](benchmarks/README.md), "Rerank latency".

## Where the GPU matters

**Per-document and rerank sizes are CPU territory. Only corpus-scale jobs benefit from the GPU.**
Measured on an AMD Radeon RX 9060 XT (gfx1200, 16 GB), torch 2.14.0+rocm10.1.0, emeans-rocm 0.2.11:

| Job | CPU measured | GPU measured | Verdict |
|---|---|---|---|
| Rerank, `/diversify` at 10 to 100 candidates | sidecar step 2.6 to 20.6 ms (p50) | not on the GPU (runs on CPU) | CPU; embedding dominates (184 to 1,708 ms total) |
| Per-document `/dedup`, 100 to 2,000 chunks | 3.1 ms (n = 100) to 49.4 ms (n = 2,000) per request | exact dedup 0.39x at n = 100, 1.01x at n = 1,000, 1.25x at n = 2,000 (d = 384) | CPU; at most about 0.007 s to gain |
| Per-document `/cluster`, 100 to 2,000 chunks | 8.1 ms (n = 100) to 46.3 ms (n = 2,000) per request | none worth taking | CPU |
| Exact dedup, n = 20,000 | 0.640 s (d = 384), 0.811 s (d = 768) | 0.282 s, 0.300 s | GPU from about here (first n saving more than 0.1 s) |
| Exact dedup, n = 200,000 | 31.2 s (d = 384), 50.5 s (d = 768) | 4.89 s, 6.46 s (6.4x, 7.8x) | GPU |
| e-means clustering, N = 10,000, k = 200 | 0.374 s | 0.027 s (centered BF16) | GPU, 13.6x |
| e-means clustering, N = 1,000,000, k = 20,000 | 645 s | 3.3 s (centered BF16), 23.8 s (FP32) | GPU, about 197x |

The exact dedup rows were measured with the v1.0 exact code; exact dedup now runs through
emeans-core on the CPU and the GPU (see [emeans-server/README.md](emeans-server/README.md)).

Exact dedup on the GPU gave the same kept list and dropped map as the CPU in all 18 measured
cells (margin-safe data; boundary pairs may differ, see above). GPU clustering inertia per point
stays within 0.005 of CPU e-means in every cell with N >= 10k. Peak VRAM at N = 1M, k = 20,000 was
4.34 GB (centered BF16). Below about 1,000 rows the GPU is not faster, and a cold process pays
extra on its first call (a first `/cluster` of 3,191 ms at n = 25,000 included the Triton kernel
build; that is a smoke-test figure, not a benchmark). Sources: `benchmarks/results/rocm.jsonl`,
`gpu_dedup.jsonl`, `latency.jsonl`, `pipeline_sizes.jsonl`, and the "GPU results" section of
[emeans-server/README.md](emeans-server/README.md).

## CI

GitHub Actions (`.github/workflows/ci.yml`, actions pinned to commit SHAs) run ruff, the sidecar,
plugin, example and benchmark tests (`pytest -m "not gpu and not slow"` for the sidecar), a check that the
shared client copies in both plugins are in sync, a check that workflow actions are pinned, and
packaging of both plugins. Nothing in CI uses a GPU; GPU tests are marked `gpu` and run locally
only.

## Marketplace status

Both plugins have been on the Dify Marketplace since 2026-12-03:

| Plugin | Version | Listing | Submission |
|--------|---------|---------|------------|
| `ogaude/emeans_tools` | 0.1.6 | <https://marketplace.dify.ai/plugin/ogaude/emeans_tools> | [langgenius/dify-plugins#4081](https://github.com/langgenius/dify-plugins/pull/4081) |
| `ogaude/emeans_diversity` | 0.1.2 | <https://marketplace.dify.ai/plugin/ogaude/emeans_diversity> | [langgenius/dify-plugins#4082](https://github.com/langgenius/dify-plugins/pull/4082) |

The same packages are attached to the GitHub release
[v1.0.1](https://github.com/ogaude/emeans-dify/releases/tag/v1.0.1). The checks run before
submitting and the review history are in [UPSTREAM.md](UPSTREAM.md). Each new version needs its
own Marketplace PR. The sidecar is not on the Marketplace: you still run `emeans-server` yourself.

## Attribution

- **e-means** is (c) Meta Platforms, Inc. and affiliates, MIT licensed. Paper:
  <https://arxiv.org/abs/2611.09501>. The CPU path uses `emeans-core`, which runs `faiss.contrib.e_means`
  from `faiss-cpu`.
- **emeans-rocm**, the GPU implementation used by the ROCm image, is by the owner of this
  repository.
- **Dify** is by LangGenius; this project is an independent integration.

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 ogaude.
