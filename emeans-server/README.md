# emeans-server

HTTP sidecar for the e-means Dify plugins. It does the vector math (dedup, clustering and
diversify) so the Dify plugin stays a thin HTTP client. The CPU image contains no torch;
GPU support is an optional extra (`rocm` = `emeans-core[rocm]`, which brings `emeans-rocm>=0.2.12`).

e-means (c) Meta, MIT. This project is MIT.

## Run

Standalone (CPU):

```bash
cd emeans-server
export EMEANS_API_KEY=change-me
docker compose -f compose.yaml up -d --build
```

On Dify's network (no published host port):

```bash
export EMEANS_API_KEY=change-me
export DIFY_NETWORK=docker_default   # see below
docker compose -f compose.yaml -f compose.dify.yaml up -d --build
```

In the Dify plugin credentials use `http://emeans-server:8000` and the same API key.

Find Dify's network name with `docker network ls`; it is `<compose project>_default`
(`docker_default` for the stock `dify/docker` checkout).

For a quick local check, uncomment the `ports` line in `compose.yaml` (it binds 127.0.0.1 only).

## Authentication

A bearer key is required by default: the service refuses to start without `EMEANS_API_KEY`.
Set `EMEANS_AUTH_DISABLED=true` explicitly to run without one (trusted networks only).
`GET /livez` is public (used by the container HEALTHCHECK); `/health` and every other
endpoint need `Authorization: Bearer <key>`.

## Plugin daemon proxy note (NO_PROXY / ssrf_proxy)

The Dify plugin daemon passes `HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY` to plugins only if you
configured them. If you route the daemon through Dify's Squid `ssrf_proxy`, requests to private
addresses such as `emeans-server` get 403 unless you set `NO_PROXY=emeans-server` on the
`plugin_daemon` service (or change `SSRF_PROXY_ALLOW_PRIVATE_IPS`).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `EMEANS_API_KEY` | none | bearer key, required unless auth is disabled |
| `EMEANS_AUTH_DISABLED` | `false` | run without a key |
| `EMEANS_DEVICE` | `cpu` | `cpu` never uses a GPU; `auto` uses a ROCm or CUDA GPU when usable (see Backend selection). Case and surrounding spaces are ignored; any other value stops the sidecar at startup |
| `EMEANS_GPU_MIN_N` | `20000` | minimum rows before a GPU is used; with `EMEANS_DEVICE` not `cpu` it must be at most `EMEANS_MAX_VECTORS` or the sidecar refuses to start |
| `EMEANS_GPU_COOLDOWN_S` | `300` | seconds the GPU stays out of use after a GPU error |
| `EMEANS_GPU_VRAM_FRACTION` | `0.5` | share of free VRAM GPU exact dedup and GPU `/cluster` may plan to use; above it the request runs on CPU |
| `EMEANS_MAX_VECTORS` | `50000` | max rows per request |
| `EMEANS_MAX_DIM` | `4096` | max vector dimension |
| `EMEANS_MAX_BODY_BYTES` | `268435456` | max request body |
| `EMEANS_DEDUP_BLOCK` | `1024` | dedup tile size |
| `EMEANS_DEDUP_HYBRID_MIN_N` | `5000` | deprecated, unused: `method: auto` is always exact; still accepted so existing settings parse |
| `EMEANS_DEDUP_CLUSTER_SIZE` | `50` | target rows per blocking cluster for hybrid dedup |
| `EMEANS_DEDUP_NEIGHBOR_CLUSTERS` | `16` | other clusters probed per row by hybrid dedup |

## API (v1)

Vectors travel as `{"dtype": "float32", "shape": [n, d], "data": "<base64 little-endian float32>"}`.
Errors use `{"error": {"code", "message", "index"?}}`.

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /livez` | public | liveness (container HEALTHCHECK) |
| `GET /health` | key | status, backend, `gpu` block, engine versions, limits, `dedup` block (`auto_hybrid`, always false; blocking cluster size; neighbour clusters) |
| `POST /dedup` | key | leader-rule dedup |
| `POST /cluster` | key | e-means clustering |
| `POST /diversify` | key | diverse top_n by e-means clusters or MMR |

`POST /dedup` body `{"vectors": ..., "threshold": 0.95}` returns kept indices, dropped items with
their kept representative and similarity, groups and stats. Optional fields:

| Field | Default | Meaning |
|---|---|---|
| `method` | `auto` | `auto` (always exact), `exact` or `hybrid` |
| `neighbor_clusters` | `EMEANS_DEDUP_NEIGHBOR_CLUSTERS` | 1 to 64 other clusters probed per row |
| `block_cluster_size` | `EMEANS_DEDUP_CLUSTER_SIZE` | 2 to 10000 target rows per blocking cluster |

`meta.method` is the method actually used and `meta.method_requested` the one asked for. `auto` always resolves to exact, and `meta.auto_reason` says why: `cpu_backend` when `EMEANS_DEVICE=cpu`, `hybrid_not_faster` when `EMEANS_DEVICE` is not `cpu` (whether or not a GPU is usable). `auto_reason` comes from `EMEANS_DEVICE` alone, without a GPU probe. The exact path does use the GPU gate: with `EMEANS_DEVICE` not `cpu`, the first exact request with n >= `EMEANS_GPU_MIN_N` runs the one-time GPU probe (it imports torch, about 0.8 s, so that first large request is slower; later requests reuse the cached answer). A `GET /health` before the first large request runs the probe outside the request path. `/health` `dedup.auto_hybrid` is always false. An explicit `method: hybrid` always runs hybrid. When
hybrid is requested but the probe would cover every cluster, the service runs exact and sets
`meta.fallback_reason` to `probe_covers_all_clusters`. A hybrid run adds `meta.hybrid` (`k`,
`k_nonempty`, `neighbor_clusters`, `block_cluster_size`) and `timings_ms.cluster`.

Exact dedup (and `auto`, which resolves to exact) runs through emeans-core's `dedup(exact=True)`
on the CPU and on the GPU, with the same leader rule: each row is compared with every earlier kept
row and dropped when its best similarity is at least `threshold - tolerance`. Similarities near
that cut are computed again in float64, so at threshold 1.0 every exact copy drops. This changes
v1.0 behaviour: the v1.0 FP32 exact path could keep copies at threshold 1.0 (873 of 1,000 rows kept
on one 384-d test set with 250 distinct rows).

Hybrid dedup clusters the rows with e-means, then compares each row with earlier kept rows in
its own cluster plus the `neighbor_clusters` other clusters whose centroids are most similar to
that row (the neighbours are chosen per point, not per cluster, so a near-duplicate whose
partner sits across a cluster border is still found). Every drop is a similarity to an earlier
kept row of at least `threshold - tolerance` (an FP32 dot product, computed again in float64 when
it lies within FP32 rounding of that value, so exact copies always reach 1), so hybrid never drops
a non-duplicate.
When it misses a pair it may keep a near-duplicate that exact would drop, and that row may then
be the representative that drops a later row exact keeps: the kept set can differ from exact
(a different representative), not only grow. On the recall harness (`tests/test_dedup_recall.py`,
near-duplicates injected on cluster borders, defaults 50 / 16) hybrid finds at least 0.99 of the
dropped rows and duplicate pairs exact search finds (1.00 measured at thresholds 0.90, 0.95, 0.98),
while probing only the own cluster falls to about 0.95. A low-contrast case (a tight cone of vectors like real sentence embeddings of one document, borderline pairs 0.951 to 0.961) is harder: 5 neighbours gave 0.967 to 0.987 and 10 gave 0.98 to 0.993, so the default is 16 (1.00 at cluster size 50 on all seeds tested). Hybrid bounds work growth on large
inputs; it is not a CPU speedup, and `auto` therefore never picks it on any backend. Measured on CPU
with the v1.0 code (d 384, threshold 0.95, cluster size 50, seconds, exact vs hybrid total at 16
neighbours):

| Corpus | n | exact | hybrid |
|---|---|---|---|
| clustered | 5k | 0.14 | 0.51 |
| clustered | 50k | 3.0 | 6.3 |
| clustered | 100k | 10.0 | 15.9 |
| clustered | 200k | 35.2 | 48.3 |
| low-contrast | 5k | 0.12 | 1.37 |
| low-contrast | 50k | 2.9 | 16.9 |
| low-contrast | 100k | 10.1 | 43.1 |

Hybrid was slower at every n tested (even 5 neighbours: 38.8 s vs 35.2 s at 200k), so no
crossover was found up to 200k. The default of 16 neighbours costs 3 to 11 times exact on CPU.
Exact memory, measured with the v1.0 code, is linear in n (peak about 2.2 GB at 200k), never n x n. Recall caveat: on
low-contrast data hybrid recall at 100k was only 0.73, 0.80 and 0.85 for 5, 10 and 16
neighbours. Hybrid also loses on gfx1200 (see "GPU results"), so `auto` is exact there too.
Since v1.1, hybrid clustering and the check run through emeans-core 0.2.5, with the same kept rows
and representatives as the v1.0 code in every parity case, and take about half as long: on another
synthetic 384-d corpus (threshold 0.95, cluster size 50, 16 neighbours, `OMP_NUM_THREADS=4`,
medians of 5 runs) clustering plus hybrid took 0.72 s instead of 1.46 s at 20k rows and 2.61 s
instead of 5.17 s at 50k. Exact dedup also runs through emeans-core since v1.1: on the same data
and conditions (medians of 5 alternating runs) the v1.0 exact code took 0.51 s and 2.35 s and
emeans-core 0.75 s and 4.33 s at 20k and 50k rows; on 10,000 real 768-d rows, 0.34 s against
0.29 s. `auto` stays exact.
Known limitation: hybrid's blocking clustering always runs on CPU (through emeans-core, which
runs `faiss.contrib.e_means.NumpyEmeans`) and `meta.backend` stays `cpu`; there is no GPU
clustering path for dedup yet.

`POST /cluster` body:

| Field | Default | Meaning |
|---|---|---|
| `vectors` | required | wire vectors |
| `k` | none | cluster count, clamped to `[1, n]` |
| `target_cluster_size` | none | alternative to `k`: `k = ceil(n / target)` |
| `seed` | `1234` | e-means seed, `0` to `2**32 - 1`, echoed in `meta` |
| `nepochs` | `5` | 1 to 50 |
| `unused_threshold` | `0.1` | mass-based cluster revival, `0 <= u < 1`; `0` turns revival off; echoed in `meta` |

Exactly one of `k` and `target_cluster_size` must be given. The response has `k`, `k_requested`,
`target_cluster_size`, `labels` (from `assign`), `similarities` (cosine to the assigned centroid),
`sizes`, `centroids` (wire format) and `meta` (backend, engine, `trained`, `spherical: true`, seed,
nepochs, `unused_threshold`, `timings_ms`, versions). When `k` (after clamping) equals n, no
e-means training runs: each row is its own cluster, `meta.trained` is `false` and `meta.engine`
is `"none"`.

`POST /diversify` body:

| Field | Default | Meaning |
|---|---|---|
| `query` | required | wire vectors, shape `[1, d]` |
| `vectors` | required | wire vectors `[n, d]` (`n = 0` returns an empty 200) |
| `scores` | none | relevance per row; when omitted, cosine(query, row) is used |
| `top_n` | none | rows to keep; null or 0 means all |
| `method` | `cluster` | `cluster` (e-means cluster leaders, then relevance fill) or `mmr` (greedy maximal marginal relevance) |
| `k` | `top_n` | cluster count for `cluster` |
| `lambda` | `0.5` | MMR trade-off, 0 to 1. Relevance and redundancy are both min-max rescaled over the candidate set (redundancy uses the off-diagonal min and max of the candidates' similarity matrix), so lambda is relative to the candidate set's spread, not to absolute cosine values |
| `seed` | `1234` | e-means seed |
| `fill` | `relevance` | `cluster` only, and it matters only when there are fewer clusters than `top_n` (for example `k` below `top_n`, or e-means leaving clusters empty). `relevance`: one leader per cluster, then the most relevant leftovers. `round_robin`: one leader per cluster, then each cluster's second-best, then third-best, and so on. Any other value is a 422 |

The response has `selected` (row indices in selection order), `relevance` (raw values aligned to
`selected`), `labels` (only when `method_used` is `cluster`: the e-means cluster of each input
row, in input order) and `meta` (`method_requested`, `method_used`, `k_used`, `k_requested`, `fill_used`, `top_n`, `n`,
`relevance_source` as `provided` or `cosine`, backend, timings, versions). When `n = 1`, `top_n`
is null or 0, or `top_n >= n`, every row is returned by relevance (`method_used: all`). MMR is
capped at 5000 rows. `fill_used` is the fill applied when `method_used` is `cluster`, else `null`
(MMR and the all-rows case).

The selection does not depend on the order of the input rows: e-means seeding and every tie are
resolved in a canonical row order (lexicographic on the normalised vectors), and the result is
mapped back to the input indices. Permuting the rows (with their `scores`) selects the same
content.

### Errors

| Status | Code | When |
|---|---|---|
| 401 | `unauthorized` | missing or wrong key |
| 413 | `body_too_large` | Content-Length or streamed bytes above `max_body_bytes` |
| 413 | `too_many_vectors` | `n` above `max_vectors` |
| 413 | `dim_too_large` | `d` above `max_dim` |
| 413 | `payload_too_large` | `n * d * 4` above `max_body_bytes` |
| 422 | `bad_shape` | `n < 1` or `d < 1` |
| 422 | `bad_base64` | `data` is not strict base64 |
| 422 | `length_mismatch` | `data` length does not match the shape (checked before decoding) |
| 422 | `nan_or_inf` | a row has NaN or inf; `index` is the first bad row |
| 422 | `zero_norm` | a row has zero norm; `index` is the first zero row |
| 422 | `k_or_target` | both or neither of `k` and `target_cluster_size` |
| 422 | `bad_query` | `/diversify` query is not `[1, d]` with the same `d` as the vectors |
| 422 | `bad_scores` | `/diversify` scores length differs from `n` or contain NaN/inf |
| 413 | `too_many_vectors_for_mmr` | `/diversify` with `method: mmr` and `n` above 5000 |
| 422 | `invalid_request` | any other schema violation (message names the field, never the data) |
| 500 | `internal_error` | unexpected server error (message names only the exception type) |

`/health` reports the active limits (`max_vectors`, `max_dim`, `max_body_bytes`) so clients can
chunk before sending.

The body limit applies to the JSON request, where vectors travel as base64 (4 characters per 3
bytes). At the default 256 MiB a request holds at most about `50,331,648 / d` float32 rows, so
above about 1006 dimensions the body limit, not `EMEANS_MAX_VECTORS`, sets the row cap: just under
49,152 rows at 1024-d, 32,768 at 1536-d and 16,384 at 3072-d (the JSON around the data takes the
rest). Such requests get `413
body_too_large`. At 3072-d this is below `EMEANS_GPU_MIN_N` (20000), so the GPU path is never
reached; raise `EMEANS_MAX_BODY_BYTES` (and any proxy limit in front of the sidecar) together with
`EMEANS_MAX_VECTORS` if you need larger requests at high dimension.

### Backend selection

`EMEANS_DEVICE=cpu` (default) never probes a GPU and never imports torch. With another value
(`auto`), the probe runs once per process and asks emeans-core (`backend_info`), without running a
kernel: it needs torch with a visible GPU (otherwise `gpu.reason` is `no GPU available`) and a usable
emeans-rocm version (otherwise `emeans-rocm not usable`), and names the stack: `rocm` when torch is a
ROCm build, `cuda` otherwise. Any probe failure falls back to CPU and `/health` shows `gpu.reason` as
`probe failed: <ExceptionClassName>`. With `EMEANS_DEVICE=auto` the first `/health` starts a GPU
context.

What runs on the GPU, when `EMEANS_DEVICE` is not `cpu`, a GPU is usable and `n >= EMEANS_GPU_MIN_N`
(default `20000`; it must be at most `EMEANS_MAX_VECTORS` or startup fails):

- exact `/dedup` (including `method: auto`, which always resolves to exact): emeans-core's
  `dedup(exact=True)` on the GPU (FP32 candidate pass, float64 recheck near the cut), same leader
  rule as the CPU path;
- `/cluster` with `k < n`: emeans-core's `fit` with `bf16-centered`, which uses
  `emeans_rocm.QuantizedEmeans` with the centered BF16 cast (`meta.quantizer: "bf16_centered"`, or
  the precision emeans-core fell back to; `meta.engine: "emeans_rocm.QuantizedEmeans"`), labels and
  similarities from emeans-core's FP32 assignment. The `k >= n` shortcut (one row per cluster) runs first
  and never reaches the GPU.

Hybrid dedup (blocking clustering and per-row loop) and `/diversify` always run on CPU. The GPU
path is a fast path, never a requirement: any GPU error returns the CPU result with
`meta.backend: "cpu"` and `meta.fallback_reason: "gpu_error"` (only the exception class name is
logged), and puts the GPU in a cooldown of `EMEANS_GPU_COOLDOWN_S` seconds (default `300`)
during which requests run on CPU. When emeans-core's memory estimate for exact dedup or
`/cluster` (for `/cluster`: training, centre fit, labelling) exceeds `EMEANS_GPU_VRAM_FRACTION`
(default `0.5`) of free VRAM, or the GPU runs out of memory anyway (torch `OutOfMemoryError`, for
example because another process holds VRAM), the request runs on CPU with
`fallback_reason: "gpu_vram"` and no cooldown. A GPU exact dedup check that fails once started is
redone by emeans-core on the CPU; the response then reports `meta.backend: "cpu"` with
`fallback_reason: "gpu_vram"` (out of memory) or `"gpu_error"` (any other failure, which also
starts the cooldown).

`/health` `backend` is the stack a large request would use right now (`rocm`, `cuda` or `cpu`),
independent of n; it is `cpu` for `EMEANS_DEVICE=cpu`, an unusable GPU, or during a cooldown
(`gpu.reason: "cooldown after GPU error"`). `meta.backend` on each response is what actually
ran. `meta.versions` lists `emeans_core` (also in `/health` `engines`); when `meta.backend` is
`rocm` or `cuda`, it also lists `torch` and `emeans_rocm`.

## ROCm image (AMD GPU)

The default image is CPU only. The `rocm` build target adds torch with the ROCm user space
(`torch[device-gfx1200]==2.14.0+rocm10.1.0` from AMD's wheel index, never PyPI torch),
`emeans-rocm` (through emeans-core's `rocm` extra), and a C compiler for Triton's first-use launcher build. It is about 9 GB.
Build it locally; it is not published.

```bash
cd emeans-server
getent group video render        # numeric host group ids for /dev/kfd and /dev/dri
export VIDEO_GID=983 RENDER_GID=987 EMEANS_API_KEY=change-me
docker compose -f compose.yaml -f compose.rocm.yaml up -d --build
curl -s -H "Authorization: Bearer $EMEANS_API_KEY" http://127.0.0.1:18000/health   # needs the ports line
```

`compose.rocm.yaml` passes only `/dev/kfd` and `/dev/dri` plus the two numeric groups (the
container user is non-root, uid 10001). No `privileged`, no `seccomp=unconfined`. Run
`rocm-smi --showuse --showmemuse --showpids` first: the sidecar shares the card with anything
else you run, and while it is up (from its first `/health` on) it appears as a KFD process.

On gfx1200 (RX 9060 XT) no `HSA_OVERRIDE_GFX_VERSION` is needed: the wheel extra
`device-gfx1200` carries kernels for that card. Setting the override for a card the wheel does
not target makes ROCm load kernels for another ISA; use it only as an untested last resort for
unsupported cards. `hipErrorNoBinaryForGPU` means the wheel extra does not match the card
(`rocminfo | grep gfx`).

Observed `/health` from the container on the RX 9060 XT:

```json
{"backend": "rocm", "gpu": {"enabled": true, "reason": "GPU available"},
 "engines": {"emeans_rocm": "0.2.11", "torch": "2.14.0+rocm10.1.0", "faiss": "1.16.0"}}
```

With `EMEANS_GPU_MIN_N` (default 20000) rows or more, exact `/dedup` and `/cluster` (k < n)
report `meta.backend: "rocm"`; smaller requests, hybrid dedup and `/diversify` stay on CPU.

What "same result as CPU" means for exact dedup: both paths are emeans-core, with a float64
recheck of similarities near the cut, so only a pair within FP32 rounding of the cut can be
decided differently. Measured against the v1.0 GPU code on an RX 9060 XT (threshold 0.95): equal
kept rows and representatives at 20k synthetic 384-d rows and on a margin-safe clustered 25k set,
and one row at the cut at 50k (float64 similarity 1.24e-7 below it, where emeans-core agrees with
float64). The local `gpu` tests in `tests/test_gpu_live.py` check this; run them with
`python -m pytest -o addopts="" -m gpu tests/test_gpu_live.py` inside an environment that has the
ROCm torch wheel.

## GPU results (gfx1200, 2026-11-30)

Measured on an RX 9060 XT (gfx1200, 16 GB) with torch 2.14.0+rocm10.1.0, Triton 3.8.0,
emeans-rocm 0.2.9, faiss-cpu 1.16.0, numpy 2.5.5, Python 3.14, local venv (no container).

These numbers predate the engine's GPU code: they come from out-of-tree prototypes (see
"Backend selection" for what the engine runs on the GPU now); the re-run of the real
implementation is in "Re-run with emeans-rocm 0.2.11" below. They were taken before the policy change (old
`EMEANS_GPU_MIN_N` default 100000, and `auto` switching to hybrid from 5000 rows on a usable
GPU). The old effect of a GPU was that `auto` picked hybrid from 5000 rows, which is slower: at
n = 10000 (clustered) auto took 0.70 s (hybrid) against 0.21 s for exact, with the same drops.
Since then `auto` is exact on every backend, the auto decision no longer probes the GPU (only
an exact request with n >= `EMEANS_GPU_MIN_N` runs the one-time probe), and `/health`
`dedup.auto_hybrid` is false.

Two observations made here were written up for emeans-rocm in a findings note in the
e-means-rocm project (outside this repo):

- **n == k labels: upstream e-means behaviour, not an emeans-rocm bug.** With as many clusters
  as rows, `NumpyEmeans` does not always return a permutation of the labels: some clusters end up
  empty and some rows share a label. emeans-rocm 0.2.10 traced this to the upstream cluster
  revival rule: on a similar fixture (6 to 12 rows, d 8), faiss-cpu 1.16 fails as often as the
  port (118 of 200 runs each), and with `unused_threshold=0` neither fails (0 of 100). It is
  therefore not fixed in 0.2.10 and nothing in emeans-rocm will change it. Handled here:
  `/cluster` clamps `k` to n, and when `k == n` (including `k > n`) it skips e-means training
  and returns one row per cluster (labels `0..n-1`, centroids = the rows, sizes all 1).
- **Low-contrast GPU blocking recall.** emeans-rocm 0.2.10 adds an opt-in remedy (spherical
  `QuantizedEmeans` with a centered `CastQuantizer`). Re-run here on 2026-12-01 (below): it
  restores CPU-level recall on our low-contrast corpus. (State on 2026-12-01; the `rocm` extra now
  requires emeans-rocm >= 0.2.11 and the engine runs exact `/dedup` and `/cluster` on the GPU,
  see the 0.2.11 re-run below.)

Timing, d 384, threshold 0.95, cluster size 50, 16 neighbours, seconds, median of 3 after an
untimed warm-up (1 run for the slowest 200k cells). "GPU exact" and "hybrid, GPU blocking" are
out-of-tree prototypes, not engine code: GPU exact is the same leader rule with the two FP32
matmuls on the GPU; GPU blocking replaces `NumpyEmeans` with `emeans_rocm.Emeans` (Triton) and
keeps the engine's CPU `dedup_hybrid`. Recall is the share of exact's dropped rows that hybrid
also drops.

| Corpus | n | CPU exact | GPU exact | hybrid (engine, CPU) | hybrid, GPU blocking | hybrid recall CPU / GPU blocking |
|---|---|---|---|---|---|---|
| clustered | 5k | 0.081 | 0.048 | 0.34 | 0.24 | 1.00 / 1.00 |
| clustered | 20k | 0.53 | 0.21 | 1.81 | 1.18 | 1.00 / 1.00 |
| clustered | 50k | 2.18 | 0.62 | 5.78 | 3.92 | 1.00 / 1.00 |
| clustered | 100k | 8.51 | 1.54 | 14.6 | 9.92 | 1.00 / 1.00 |
| clustered | 200k | 30.9 | 4.13 | 42.6 | 25.5 | 1.00 / 1.00 |
| low-contrast | 5k | 0.078 | 0.046 | 0.65 | 0.91 | 0.98 / 0.97 |
| low-contrast | 20k | 0.53 | 0.21 | 2.92 | 5.48 | 0.95 / 0.84 |
| low-contrast | 50k | 2.29 | 0.60 | 10.8 | 18.8 | 0.88 / 0.62 |
| low-contrast | 100k | 8.12 | 1.48 | 24.5 | 41.8 | 0.85 / 0.46 |
| low-contrast | 200k | 30.3 | 4.15 | 63.0 | 69.7 | 0.79 / 0.44 |

GPU exact gave the same drops and representatives as CPU exact in every cell, 1.7x faster at 5k
and 7.5x at 200k. Its VRAM peak (allocated) was 0.11, 0.21, 0.41, 0.74 and 1.4 GB from 5k to
200k. GPU blocking clusters in 0.03 to 0.14 s (0.1 to 17 s on CPU, 0.04 to
0.49 GB VRAM), but hybrid's CPU per-row loop dominates, so hybrid beats CPU exact only on the
clustered corpus at 200k (25.5 vs 30.9 s), above `EMEANS_MAX_VECTORS`. On low-contrast data GPU
blocking loses recall badly (0.44 at 200k); suspected cause, not verified: emeans_rocm assigns
FP32 queries in BF16, too coarse for a tight cone. Every hybrid drop checked was a genuine
duplicate (FP64 similarity at least threshold minus tolerance, against an earlier row).

**Re-run with emeans-rocm 0.2.10 (2026-12-01).** Same GPU and stack, e-means-rocm checkout at
tag `e-means-rocm-v0.2.10`. Corpus: the `make_low_contrast` generator of
`tests/test_dedup_recall.py` (cone 0.87, d 384) scaled to n base rows plus 7.5% borderline pairs
(cosine 0.951 to 0.961). Blocking: cluster size 50, 5 epochs, seed 1234, `unused_threshold`
0.1, labels from each model's own `assign`; then the engine's CPU `dedup_hybrid` with 16
neighbours at threshold 0.95. Recall as above; "agree" is the share of the model's labels equal
to an FP32 argmax over its own centroids. Centered cast: `CastQuantizer(d, torch.bfloat16,
center=True)` with the mean fitted on the first 100k rows. Blocking times are single runs (the
first GPU run includes warm-up), out-of-tree script, not engine code.

| Rows | CPU `NumpyEmeans` | GPU `Emeans`, BF16 default | GPU centered BF16 | GPU `QuantizedEmeans`, FP32 |
|---|---|---|---|---|
| 21.5k | 0.933 (0.33 s) | 0.864, agree 0.681 (0.95 s) | 0.928, agree 1.000 (0.14 s) | 0.915 (0.03 s) |
| 53.75k | 0.878 (1.30 s) | 0.658, agree 0.498 (0.27 s) | 0.875, agree 1.000 (0.04 s) | 0.871 (0.08 s) |
| 107.5k | 0.829 (3.72 s) | 0.519, agree 0.357 (0.17 s) | 0.842, agree 1.000 (0.08 s) | 0.832 (0.22 s) |

This confirms the suspected cause: the BF16 default mislabels most rows on a tight cone, and the
centered cast (or FP32) matches the CPU recall at every size. It does not change hybrid's own
limit: recall still falls with n on this corpus on every backend, so `auto` stays exact. If GPU
blocking is ever built, use the centered cast with emeans-rocm >= 0.2.10.

### Re-run with emeans-rocm 0.2.11 (sidecar engine code, 2026-12-01)

Same GPU (RX 9060 XT, gfx1200), torch 2.14.0+rocm10.1.0 (HIP 7.16.26385), emeans-rocm 0.2.11,
faiss-cpu 1.16.0, numpy 2.5.5, Python 3.12.13, local venv. The host was shared with other
workloads during the dedup run, so its CPU timings carry load noise; the recall run was repeated
on 2026-12-02 on an idle host with per-variant VRAM peaks (recall and agreement unchanged, the
table below is that run). The raw records are in
[`benchmarks/results/gpu_dedup.jsonl`](../benchmarks/results/gpu_dedup.jsonl) and
[`benchmarks/results/gpu_recall.jsonl`](../benchmarks/results/gpu_recall.jsonl); the scripts are
`benchmarks/gpu_dedup.py` and `benchmarks/gpu_recall.py`.

**GPU exact dedup, the engine's own `dedup_exact_gpu` against `dedup_exact`.** Clustered unit
rows with about 10 % near-duplicates at cosine 0.97, threshold 0.95, seconds, median of 3 after an
untimed warm-up (one run at 200k). Kept list and dropped map were identical in all 18 (n, d)
cells.

| n | d 384 CPU | d 384 GPU | speedup | d 768 CPU | d 768 GPU | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.000 | 0.001 | 0.39x | 0.000 | 0.001 | 0.72x |
| 500 | 0.004 | 0.004 | 0.91x | 0.003 | 0.004 | 0.93x |
| 1k | 0.013 | 0.013 | 1.01x | 0.014 | 0.013 | 1.10x |
| 2k | 0.032 | 0.026 | 1.25x | 0.032 | 0.026 | 1.21x |
| 5k | 0.103 | 0.066 | 1.57x | 0.115 | 0.070 | 1.65x |
| 20k | 0.640 | 0.282 | 2.27x | 0.811 | 0.300 | 2.70x |
| 50k | 2.49 | 0.787 | 3.17x | 3.58 | 0.906 | 3.95x |
| 100k | 8.14 | 1.88 | 4.33x | 14.3 | 2.26 | 6.33x |
| 200k | 31.2 | 4.89 | 6.39x | 50.5 | 6.46 | 7.81x |

The GPU first saves more than 0.1 s at n = 20,000 in both dimensions (0.36 s at d 384, 0.51 s at
d 768; at 5k it saves 0.04 s), which supports the `EMEANS_GPU_MIN_N` default of 20000. Below
about 1,000 rows the GPU is not faster. VRAM peak (allocated / reserved) was 1.52 / 2.14 GB at
200k, d 384 and 2.14 / 2.36 GB at 200k, d 768.

**Low-contrast blocking recall.** Corpus: `make_low_contrast` (seed 0, cone 0.87, d 384) with
n base rows plus 7.5 % borderline pairs (cosine 0.951 to 0.961); recipe as in the 0.2.10 re-run
above (cluster size 50, 5 epochs, seed 1234, `unused_threshold` 0.1, labels from each model's
own `assign`, the engine's CPU `dedup_hybrid`, 16 neighbours, threshold 0.95). Recall is against
the engine's CPU exact dedup. Training time is one run after an untimed warm-up on a small
shape; the centered cast's time includes fitting the mean on the first 100k rows. No variant
produced a false drop (every hybrid drop was a genuine duplicate).

| Rows | CPU `NumpyEmeans` | GPU `Emeans`, BF16 default | GPU centered BF16 | GPU `QuantizedEmeans`, FP32 |
|---|---|---|---|---|
| 21.5k | 0.921 (0.35 s) | 0.852, agree 0.647 (0.92 s) | 0.930, agree 1.000 (0.27 s) | 0.942, agree 1.000 (0.53 s) |
| 53.75k | 0.890 (1.31 s) | 0.660, agree 0.499 (0.26 s) | 0.882, agree 1.000 (0.05 s) | 0.874, agree 1.000 (0.07 s) |
| 107.5k | 0.837 (3.25 s) | 0.537, agree 0.373 (0.15 s) | 0.839, agree 1.000 (0.08 s) | 0.834, agree 1.000 (0.19 s) |
| 215k | 0.786 (10.1 s) | 0.399, agree 0.292 (0.13 s) | 0.790, agree 1.000 (0.17 s) | 0.784, agree 1.000 (0.62 s) |

The 21.5k GPU times are the first measured calls at that shape and vary between runs (0.03 to
0.22 s in the first run, 0.27 to 0.92 s in this one); read the larger sizes for speed. Peak VRAM
(allocated, corpus included) at 215k: 0.63 GB BF16 default, 0.86 GB centered BF16, 0.54 GB FP32.

The centered cast and native FP32 reach the CPU recall at every size (within 0.021 of it), and
their labels equal the FP32 argmax
over their own centroids in every row. The BF16 default does not: its recall falls to 0.399 at
215k and 71 % of its labels disagree with the FP32 argmax. The centered cast trains 3.7x faster
than native FP32 at 215k (0.17 s against 0.62 s). Recall of every variant still falls with n,
so hybrid's own limit is unchanged and `auto` stays exact.

What the sidecar runs on the GPU now: exact `/dedup` (emeans-core's exact check, which replaced the
sidecar's v1.0 `dedup_exact_gpu` code) and `/cluster` (centered
BF16 cast for training, FP32 final assignment) when the GPU is available and n is at least
`EMEANS_GPU_MIN_N`. Hybrid dedup (blocking and the per-row loop) and `/diversify` run on the CPU.
`/cluster` with `k >= n` never calls the GPU: the sidecar clamps k to n and returns one row per
cluster (`cluster_gpu` itself raises `ValueError` for `k >= n`; per the e-means-rocm notes, emeans-rocm
0.2.11 also raises one for k > n without `init_centroids`).

Applied:

- `auto` resolves to exact on every backend: done. Hybrid lost to CPU exact at every n up to
  `EMEANS_MAX_VECTORS`, with or without GPU blocking, and loses recall on low-contrast data.
- `EMEANS_GPU_MIN_N` default `20000` and validated against `EMEANS_MAX_VECTORS`: done (about
  2.5x faster at 20k with GPU exact; below that the time saved is under 0.1 s).
- GPU exact dedup (FP32 matmul, same leader rule) is built (`dedup_exact_gpu`) and measured in
  the 0.2.11 re-run above; GPU hybrid is not built.

The timings in this section were measured with the v1.0 code; since v1.1 exact dedup runs through
emeans-core on the CPU and the GPU.

Note for future GPU exact dedup in emeans-dify (ours, not an emeans-rocm bug): the prototype's
per-block similarity matrix changed size every block, so the torch caching allocator reserved up
to about 16 GB and logged recoverable OOM retries. A GPU exact implementation needs a fixed-size
(preallocated, reused) block buffer.

## Develop

```bash
uv sync && uv run pytest -q && uv run ruff check . && uv run ruff format --check .
```
