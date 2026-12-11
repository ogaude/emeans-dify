# emeans-dify

Français: [README.fr.md](README.fr.md)

**emeans-dify** brings e-means to [Dify](https://dify.ai). e-means is Meta FAIR's mini-batch k-means
([paper](https://arxiv.org/abs/2611.09501)), shipped in faiss as `contrib/e_means`.
This repository adds three
things to a Dify workspace: tools that deduplicate and cluster chunks in knowledge pipelines
(`plugins/emeans_tools`), a rerank model that keeps retrieval results covering different
subtopics (`plugins/emeans_diversity`), and a sidecar service that does the vector math
(`emeans-server/`, CPU by default, optional AMD GPU). A script deduplicates a whole existing
knowledge base (`examples/dedup_knowledge_base.py`).

Your data stays on your infrastructure. The sidecar receives vectors only; text goes only to the
embedding endpoints (and the optional upstream rerank model) you configure yourself. The Dify plugins are thin HTTP clients with no torch,
numpy or ROCm inside.

Status: v1.1.1 ([CHANGELOG](CHANGELOG.md)). See also my other
[e-means repositories](https://github.com/ogaude?tab=repositories&q=e-means).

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
    CPU[CPU path<br/>emeans-core, faiss e-means]
    GPU[GPU path, optional<br/>emeans-core, emeans-rocm, torch ROCm]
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
   [e-means Diversity Rerank](https://marketplace.dify.ai/plugin/ogaude/emeans_diversity?utm_source=partner&utm_medium=partner_docs&utm_campaign=model_provider_docs_partner_2026q4&utm_content=ogaude_emeans_diversity_integration_v1_marketplace) are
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
   API key. For the **e-means Diversity Rerank** model (Settings > Model Provider, see Dify's
   [model provider guide](https://docs.dify.ai/en/cloud/use-dify/workspace/model-providers?utm_source=partner&utm_medium=partner_docs&utm_campaign=model_provider_docs_partner_2026q4&utm_content=ogaude_emeans_diversity_integration_v1_dify)): the same
   sidecar URL and key, plus an embedding endpoint (OpenAI-compatible, or Hugging Face TEI).
   Saving checks the sidecar's authenticated `/health` and gives an error that names the failing
   step without echoing a key.

Sidecar details (API, limits, configuration, errors): [emeans-server/README.md](emeans-server/README.md).

## ROCm (AMD GPU)

The default image is CPU only and runs on any host. Both images run the same engine,
`emeans-core`; the `rocm` image target adds its AMD GPU backend. It installs torch with the ROCm
user space (`torch[device-gfx1200]==2.14.0+rocm10.1.0` from AMD's wheel index, never PyPI torch),
`emeans-rocm` through emeans-core's `rocm` extra, and a C compiler for Triton's first-use build.
The image is 9.23 GB and is built locally; no image is published.

```bash
cd emeans-server
getent group video render        # numeric host group ids for /dev/kfd and /dev/dri
export VIDEO_GID=983 RENDER_GID=987 EMEANS_API_KEY="$(openssl rand -hex 24)"
docker compose -f compose.yaml -f compose.rocm.yaml up -d --build
```

The Dockerfile installs the AMD torch pin with uv `--index-strategy unsafe-best-match`, so uv can
find that exact pin on AMD's index while the other dependencies come from PyPI.

- **What runs on the GPU.** With `EMEANS_DEVICE=auto` (set by `compose.rocm.yaml`), a usable GPU
  and at least `EMEANS_GPU_MIN_N` rows (default 20000): exact `/dedup` (emeans-core's
  `dedup(exact=True)`) and `/cluster` with `k < n` (emeans-core's `fit` with the centered BF16
  cast). Hybrid dedup and `/diversify` always run on the CPU.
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

Same result as the CPU, precisely: both paths are emeans-core, and exact dedup rechecks the
similarities near the threshold cut in float64, so only a pair within FP32 rounding of the cut can
be decided differently. In the GPU exact dedup benchmark the GPU kept and dropped the same rows,
with the same representatives, as the CPU in all 18 cells (n = 100 to 200,000, d = 384 and 768).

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

Live check on a local Dify 1.20.0 stack (two documents of 12 chunks each, run before the switch
to emeans-core): the dry run found 8 duplicates (5 identical text, 3 reworded), apply disabled 8
of 8 segments, the segment count stayed at 24 and no `DELETE` request was made. Details, the
similarities and gaps: [docs/e2e/phase4/README.md](docs/e2e/phase4/README.md).

## Benchmarks

e-means through emeans-core (on the CPU, and on an AMD GPU with emeans-rocm) against Lloyd's
(scikit-learn) and Lloyd's (faiss), on seeded synthetic embeddings at d = 768, all engines scored
by one shared scorer. Wall time compares different amounts of work (5 e-means epochs against up
to 25 Lloyd's iterations; the iteration column shows the count), so it is not a cost per
iteration. Measured with emeans-core 0.2.5 and emeans-rocm 0.2.16 on an Intel Core Ultra 5 225
(10 threads) and an AMD Radeon RX 9060 XT; the host was shared with unrelated workloads, and the
CPU grids started at a load average of about 1 and ended at 10 to 12, so timings under about 1 s
are noisy. The Engine source column gives the e-means engine that emeans-core reported for each
run, shortened; a dash means that none was reported (Lloyd's engines report none) or that the cell
did not run to completion.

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

Highlights from these tables:

- At N = 1,000,000 and k = 20,000, e-means on the CPU took 699 s, Lloyd's (scikit-learn) 816 s,
  and Lloyd's (faiss) did not finish within the 1800 s budget (recorded as a timeout). e-means has
  the lowest inertia per point in every cell with N >= 10k where it was compared (at N = 1M,
  k = 20,000 against Lloyd's (scikit-learn), the only baseline that finished).
- From N = 500 up, Lloyd's (scikit-learn) is faster than CPU e-means in every cell except
  N = 1M, k = 20,000 (for example 19.9 s against 27.7 s at N = 1M, k = 100). The CPU case for
  e-means is quality per point, and the corpus-scale cell above.
- On the GPU, e-means took 3.29 s (centered BF16) at N = 1M, k = 20,000; see
  [Where the GPU matters](#where-the-gpu-matters).
- Parity caveat: the engines do different amounts of work and the data is synthetic; read the
  tables as measurements of this setup, not as a ranking of the algorithms.

**Real-data check.** Does the synthetic data mislead? The same engines ran on 10,000 paragraphs of
public-domain books embedded with `BAAI/bge-base-en-v1.5` (768-d), N = 10,000. Verdict, by a
criterion written before the run: **synthetic data misleads (by criterion), in both k regimes.**
At k = 200 the wall-time order of the engines differs (Lloyd's (scikit-learn) < Lloyd's (faiss) <
e-means on real data, against Lloyd's (faiss) < Lloyd's (scikit-learn) < e-means on synthetic) and
the e-means / Lloyd's (faiss) wall-time ratio moves from 3.91 to 1.19. At k = 100 the order is the
same on both, but the ratio moves from 3.64 to 1.64 (a factor of 2.22, above the 2x criterion). In
both regimes e-means has the lowest inertia per point on both datasets. These are timings of a few
hundred milliseconds on a shared host, so part of the gap may be load, not data. Full discussion:
[benchmarks/README.md](benchmarks/README.md); all tables, including the real-data, GPU dedup and
latency ones: [benchmarks/RESULTS.md](benchmarks/RESULTS.md); raw records in
`benchmarks/results/v1.1/*.jsonl`.

To refresh the table above from the committed records:

```bash
cd benchmarks
uv run --frozen python report.py --in results/v1.1/cpu.jsonl results/v1.1/rocm.jsonl --readme ../README.md
```

## Rerank latency

The diversity rerank adds a cost at query time. Measured through the plugin's own code against a
live TEI (`BAAI/bge-small-en-v1.5`) and the CPU sidecar on emeans-core 0.2.5, 20 timed calls
after 3 warm-ups:

- **At 50 candidates the diversity reranker takes 1,083.5 ms (p50, cluster, top_n 3)** on the
  CPU: 1,069.1 ms embedding, 9.4 ms sidecar, and the remaining 5.1 ms is the flow itself. An
  `embed only` baseline took 1,146.5 ms at 50 candidates in the same run, more than the
  reranker's total, so almost all of the time is the embedding call, not the diversification; the
  sidecar step stays between 3.0 and 15.8 ms (p50) over the whole grid (10 to 100 candidates).
  The host was loaded (load average 8.1 at the start, 16.5 at the end), so treat these as an
  upper bound.
- **Through Dify** (Retrieval Testing on a local Dify stack): measured in v1.0 and not re-run in
  v1.1, since it needs the whole Dify stack; method and figures are in
  [benchmarks/RESULTS.md, "v1.0 results (history)"](benchmarks/RESULTS.md#v10-results-history).

Tables and method: [benchmarks/README.md](benchmarks/README.md), "Rerank latency".

## Where the GPU matters

**Per-document and rerank sizes are CPU territory. Only corpus-scale jobs benefit from the GPU.**
Measured on an AMD Radeon RX 9060 XT (gfx1200, 16 GB), torch 2.14.0+rocm10.1.0, emeans-core 0.2.5
and emeans-rocm 0.2.16:

| Job | CPU measured | GPU measured | Verdict |
|---|---|---|---|
| Rerank, `/diversify` at 10 to 100 candidates | sidecar step 3.0 to 15.8 ms (p50) | not on the GPU (runs on CPU) | CPU; embedding dominates (227.1 to 2,119.9 ms total) |
| Per-document `/dedup`, 100 to 2,000 chunks | exact dedup function time 1.29 ms (n = 100) to 14.1 ms (n = 2,000), d = 384 | exact dedup 0.86x at n = 100, 1.75x at n = 1,000, 2.40x at n = 2,000 (d = 384) | CPU; at most 0.0082 s to gain |
| Exact dedup, n = 20,000 | 0.653 s (d = 384), 0.926 s (d = 768) | 0.0867 s, 0.126 s | GPU from about here (first n saving more than 0.1 s) |
| Exact dedup, n = 200,000 | 64.0 s (d = 384), 87.8 s (d = 768) | 4.70 s, 6.74 s (13.6x, 13.0x) | GPU |
| e-means clustering, N = 10,000, k = 200 | 0.513 s | 0.028 s (centered BF16) | GPU, 18.1x |
| e-means clustering, N = 1,000,000, k = 20,000 | 699 s | 3.29 s (centered BF16), 23.8 s (FP32) | GPU, about 212x |

Exact dedup on the GPU gave the same kept list and dropped map as the CPU in all 18 measured
cells. GPU clustering inertia per point stays within 0.005 of CPU e-means in every cell with
N >= 10k. Peak VRAM at N = 1M, k = 20,000 was 4.14 GB (centered BF16). At n = 100 the GPU is not
faster, and a cold process pays extra on its first call (a first `/cluster` of 4,046 ms at
n = 20,000, k = 400 with an empty Triton cache; a sidecar measurement, not a benchmark). The CPU
side of the dedup runs shared the host with other load (load average up to 13.6), so read the
speedups as an upper bound. Per-document HTTP request times for `/dedup` and `/cluster` were
measured in v1.0 and not re-run in v1.1; they are in
[benchmarks/RESULTS.md, "v1.0 results (history)"](benchmarks/RESULTS.md#v10-results-history).

Hybrid dedup (`method: hybrid`, CPU only) is faster than exact dedup on the CPU from about 50,000
rows (2.34 s against 3.92 s at n = 50,000, d = 384), but on low-contrast data its recall falls
with n (0.935 at 21.5k rows, 0.782 at 215k), so `method: auto` stays exact; on the GPU, exact
dedup is faster still. Sources: `benchmarks/results/v1.1/rocm.jsonl`, `gpu_dedup.jsonl`,
`dedup_cpu.jsonl`, `gpu_recall.jsonl`, `latency.jsonl`,
[sidecar-runs.md](benchmarks/results/v1.1/sidecar-runs.md), and the "GPU results" section of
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
  <https://arxiv.org/abs/2611.09501>. Both paths of the sidecar use `emeans-core` as the engine:
  on the CPU it runs `faiss.contrib.e_means` from `faiss-cpu`, on an AMD GPU it runs `emeans-rocm`.
- **emeans-core** and **emeans-rocm** (emeans-core's AMD GPU backend, used by the ROCm image) are
  by the owner of this repository.
- **Dify** is by LangGenius; this project is an independent integration.

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 ogaude.
