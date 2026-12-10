# emeans-server

HTTP sidecar for the e-means Dify plugins. It does the vector math (dedup, clustering and
diversify) so the Dify plugin stays a thin HTTP client. emeans-core is the engine on both paths:
on the CPU it runs faiss's e-means (`faiss.contrib.e_means`), and on an AMD GPU it runs
emeans-rocm, its AMD GPU backend. The CPU image contains no torch; GPU support is an optional
extra (`rocm` = `emeans-core[rocm]`, which brings `emeans-rocm>=0.2.12`).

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

`meta.method` is the method actually used and `meta.method_requested` the one asked for. `auto` always resolves to exact, and `meta.auto_reason` says why: `cpu_backend` when `EMEANS_DEVICE=cpu`, `hybrid_not_faster` when `EMEANS_DEVICE` is not `cpu` (whether or not a GPU is usable). `auto_reason` comes from `EMEANS_DEVICE` alone, without a GPU probe. The exact path does use the GPU gate: with `EMEANS_DEVICE` not `cpu`, the first exact request with n >= `EMEANS_GPU_MIN_N` runs the one-time GPU probe (it imports torch and starts a GPU context, so that first large request is slower: on an RX 9060 XT the probe took 1,214 ms in a fresh process, and the first `/health` 902 ms for the sidecar on the host and 3,255 ms in a new `rocm` container; later requests reuse the cached answer). A `GET /health` before the first large request runs the probe outside the request path. `/health` `dedup.auto_hybrid` is always false. An explicit `method: hybrid` always runs hybrid. When
hybrid is requested but the probe would cover every cluster, the service runs exact and sets
`meta.fallback_reason` to `probe_covers_all_clusters`. A hybrid run adds `meta.hybrid` (`k`,
`k_nonempty`, `neighbor_clusters`, `block_cluster_size`) and `timings_ms.cluster`.

Exact dedup (and `auto`, which resolves to exact) runs through emeans-core's `dedup(exact=True)`
on the CPU and on the GPU, with the same leader rule: each row is compared with every earlier kept
row and dropped when its best similarity is at least `threshold - tolerance`. Similarities near
that cut are computed again in float64, so at threshold 1.0 every exact copy drops: on four test
sets of 1,000 rows (250 distinct rows, each present four times; 384-d and 768-d) exact dedup keeps
250 rows on every set, on the CPU and on the GPU. This changes v1.0 behaviour: the v1.0 FP32 exact
path could keep exact copies at threshold 1.0 (see "v1.0 results (history)" in
[`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md#v10-results-history)).

Hybrid dedup clusters the rows with e-means, then compares each row with earlier kept rows in
its own cluster plus the `neighbor_clusters` other clusters whose centroids are most similar to
that row (the neighbours are chosen per point, not per cluster, so a near-duplicate whose
partner sits across a cluster border is still found). Every drop is a similarity to an earlier
kept row of at least `threshold - tolerance` (an FP32 dot product, computed again in float64 when
it lies within FP32 rounding of that value, so an exact copy reaches the cut with a similarity
within 2e-6 of 1), so hybrid never drops
a non-duplicate.
When it misses a pair it may keep a near-duplicate that exact would drop, and that row may then
be the representative that drops a later row exact keeps: the kept set can differ from exact
(a different representative), not only grow. On the recall harness (`tests/test_dedup_recall.py`,
near-duplicates injected on cluster borders, defaults 50 / 16) hybrid finds at least 0.99 of the
dropped rows and duplicate pairs exact search finds (1.00 measured at thresholds 0.90, 0.95, 0.98),
while probing only the own cluster falls to about 0.95 (0.951). A low-contrast case (a tight cone
of vectors like real sentence embeddings of one document, borderline pairs 0.951 to 0.961) is
harder: at cluster size 50, 5 neighbours gave 0.960 to 0.987 and 10 gave 0.980 to 0.993, so the
default is 16 (1.00 on all three seeds tested). These recall figures were measured on emeans-core
0.2.5, CPU only.

Measured on CPU with emeans-core 0.2.5 (threshold 0.95, cluster size 50, 16 neighbours, seconds;
hybrid time includes the blocking clustering). Clustered corpus (d 384, about 10 % near-duplicates
at cosine 0.97; median of 3, one run for exact at 200k and hybrid from 100k):

| n | exact | hybrid | hybrid recall |
|---:|---:|---:|---:|
| 5k | 0.058 | 0.158 | 1.00 |
| 20k | 0.653 | 0.776 | 1.00 |
| 50k | 3.92 | 2.34 | 1.00 |
| 100k | 15.9 | 7.28 | 1.00 |
| 200k | 64.0 | 24.7 | 1.00 |

Low-contrast corpus (`make_low_contrast`, cone 0.87, d 384, n base rows plus 7.5 % borderline
pairs; one run):

| n | exact | blocking | hybrid check | hybrid recall |
|---:|---:|---:|---:|---:|
| 21.5k | 0.76 | 0.58 | 0.27 | 0.935 |
| 53.75k | 4.46 | 1.95 | 0.98 | 0.887 |
| 107.5k | 17.8 | 6.39 | 2.51 | 0.832 |
| 215k | 73.5 | 22.1 | 6.60 | 0.782 |

The host was shared with other load during these runs, so read the CPU times as upper bounds; the
raw records are in [`benchmarks/results/v1.1/`](../benchmarks/results/v1.1/) (`dedup_cpu.jsonl`,
`gpu_recall.jsonl`). On CPU, hybrid is slower than exact up to 20k rows and faster from about 50k
rows up. Its recall does not hold, though: on low-contrast data it falls with n (0.935 at 21.5k,
0.782 at 215k), so hybrid keeps near-duplicates that exact drops, while exact is exact by
construction. `auto` therefore stays exact on every backend; on the GPU, exact dedup is also faster
than hybrid with GPU blocking (see "GPU results"). Hybrid never produced a false drop in these runs.
Since v1.1, hybrid clustering and the check run through emeans-core 0.2.5, with the same kept rows
and representatives as the v1.0 code in every parity case.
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
is `"none"`. Otherwise `meta.engine` is emeans-core's own label for the engine that ran the fit,
for example `"faiss-cpu <version> NumpyEmeans"` on the CPU, where it is always set. On the GPU it
is emeans-core's label, or `null` when emeans-core does not report one.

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
- `/cluster` with `k < n`: emeans-core's `fit` with `bf16-centered`, which trains with the
  centered BF16 cast (`meta.quantizer: "bf16_centered"`, or the precision emeans-core fell back
  to), labels and similarities from emeans-core's FP32 assignment. `meta.engine` is
  emeans-core's own label for the engine that ran the fit (`null` when emeans-core reports none),
  for example
  `"emeans-rocm <version>"` when emeans-rocm ran it, else `"faiss.contrib.e_means (faiss
  <version>)"` for emeans-core's stock GPU e-means. The `k >= n` shortcut (one row per cluster)
  runs first and never reaches the GPU.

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
`rocm` or `cuda`, it also lists `torch` and `emeans_rocm`. `/health` `api_version` (1) versions
the request and response shape; label values such as `meta.engine` are free text and can change
without a bump.

## ROCm image (AMD GPU)

The default image is CPU only. The `rocm` build target adds torch with the ROCm user space
(`torch[device-gfx1200]==2.14.0+rocm10.1.0` from AMD's wheel index, never PyPI torch),
`emeans-rocm` (through emeans-core's `rocm` extra), and a C compiler for Triton's first-use launcher build. The image is 9.23 GB.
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

Observed `/health` from a `rocm` container on the RX 9060 XT (the first `/health` in a new
container took 3,255 ms; abridged to the `backend`, `gpu` and `engines` keys, values as returned):

```json
{"backend": "rocm", "gpu": {"enabled": true, "reason": "GPU available"},
 "engines": {"emeans_core": "0.2.5", "faiss": "1.16.0", "numpy": "2.5.5", "python": "3.12.16", "emeans_rocm": "0.2.16", "torch": "2.14.0+rocm10.1.0"}}
```

With `EMEANS_GPU_MIN_N` (default 20000) rows or more, exact `/dedup` and `/cluster` (k < n)
report `meta.backend: "rocm"`; smaller requests, hybrid dedup and `/diversify` stay on CPU.

What "same result as CPU" means for exact dedup: both paths are emeans-core, with a float64
recheck of similarities near the cut, so only a pair within FP32 rounding of the cut can be
decided differently. In the GPU exact dedup benchmark below the GPU kept and dropped the same rows,
with the same representatives, as the CPU in all 18 cells (n 100 to 200,000, d 384 and 768). Against
the v1.0 GPU code on the same card (threshold 0.95), emeans-core gave equal kept rows and
representatives at 20k synthetic 384-d rows and on a clustered 25k set, and one row differed at
50k: its float64 similarity is 1.24e-7 below the cut, and emeans-core agrees with float64. The local
`gpu` tests in `tests/test_gpu_live.py` check this; run them with
`python -m pytest -o addopts="" -m gpu tests/test_gpu_live.py` inside an environment that has the
ROCm torch wheel.

## GPU results (gfx1200, emeans-core 0.2.5, emeans-rocm 0.2.16)

Measured on an AMD Radeon RX 9060 XT (gfx1200) with emeans-core 0.2.5, emeans-rocm 0.2.16, torch
2.14.0+rocm10.1.0 (HIP 7.16.26385), faiss-cpu 1.16.0, numpy 2.5.5, Python 3.12.13, local venv (no
container). The raw records are in
[`benchmarks/results/v1.1/gpu_dedup.jsonl`](../benchmarks/results/v1.1/gpu_dedup.jsonl) and
[`benchmarks/results/v1.1/gpu_recall.jsonl`](../benchmarks/results/v1.1/gpu_recall.jsonl); the
scripts are `benchmarks/gpu_dedup.py` and `benchmarks/gpu_recall.py`. The v1.0 measurements (the
out-of-tree prototypes and the re-runs with earlier emeans-rocm versions) are in "v1.0 results
(history)" in [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md#v10-results-history).

**GPU exact dedup, emeans-core `dedup(exact=True)` on the GPU against the CPU.** Clustered unit
rows with about 10 % near-duplicates at cosine 0.97, threshold 0.95, seconds, median of 3 after an
untimed call (one run at 200k). Kept list and dropped map were identical in all 18 (n, d) cells.

| n | d 384 CPU | d 384 GPU | speedup | d 768 CPU | d 768 GPU | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.0013 | 0.0015 | 0.86x | 0.0004 | 0.0015 | 0.27x |
| 500 | 0.0022 | 0.0020 | 1.11x | 0.0021 | 0.0024 | 0.86x |
| 1k | 0.0050 | 0.0028 | 1.75x | 0.0061 | 0.0037 | 1.67x |
| 2k | 0.0141 | 0.0059 | 2.40x | 0.0157 | 0.0074 | 2.11x |
| 5k | 0.0581 | 0.0132 | 4.39x | 0.0730 | 0.0196 | 3.72x |
| 20k | 0.653 | 0.0867 | 7.53x | 0.926 | 0.126 | 7.33x |
| 50k | 3.92 | 0.385 | 10.20x | 5.74 | 0.546 | 10.50x |
| 100k | 15.9 | 1.29 | 12.34x | 22.2 | 1.84 | 12.08x |
| 200k | 64.0 | 4.70 | 13.64x | 87.8 | 6.74 | 13.03x |

The GPU first saves more than 0.1 s at n = 20,000 in both dimensions (0.566 s at d 384, 0.800 s at
d 768; at 5k it saves 0.0449 s and 0.0534 s), which supports the `EMEANS_GPU_MIN_N` default of
20000. At n = 100 the GPU is not faster (and at 500 rows, d 768). VRAM peak (allocated / reserved)
was 0.85 / 0.97 GB at 200k, d 384 and 1.17 / 1.32 GB at 200k, d 768. The CPU side shared the host
with other load (load average up to 13.6), so read the speedups as an upper bound.

**Low-contrast blocking recall.** Corpus: `make_low_contrast` (seed 0, cone 0.87, d 384) with
n base rows plus 7.5 % borderline pairs (cosine 0.951 to 0.961). Blocking: cluster size 50,
5 epochs, seed 1234, `unused_threshold` 0.1, through emeans-core on the CPU or on the GPU (BF16
default, centered BF16, FP32); then the CPU hybrid check with 16 neighbours at threshold 0.95.
Recall is the share of exact's dropped rows that hybrid also drops; training time in brackets,
one run each (the 21.5k BF16 default fit is the first GPU fit of the process). No variant produced
a false drop.

| Rows | CPU | GPU, BF16 default | GPU, centered BF16 | GPU, FP32 |
|---|---|---|---|---|
| 21.5k | 0.935 (0.549 s) | 0.879 (0.456 s) | 0.924 (0.049 s) | 0.937 (0.034 s) |
| 53.75k | 0.887 (1.755 s) | 0.766 (0.057 s) | 0.880 (0.051 s) | 0.879 (0.071 s) |
| 107.5k | 0.832 (5.483 s) | 0.648 (0.168 s) | 0.835 (0.077 s) | 0.833 (0.195 s) |
| 215k | 0.782 (18.953 s) | 0.539 (0.132 s) | 0.788 (0.169 s) | 0.786 (0.628 s) |

The centered cast and FP32 stay within 0.011 of the CPU recall at every size; the BF16 default falls
to 0.539 at 215k. Its labels still agree with an FP32 argmax over its own centroids in at least
0.9997 of the rows, so the loss is not in the labelling step. Peak VRAM (allocated, corpus included)
at 215k: 0.46 GB BF16 default, 0.71 GB centered BF16, 0.45 GB FP32. Recall of every variant falls
with n, and the CPU hybrid check after GPU blocking still takes 0.40 to 6.64 s, more than GPU
exact dedup at comparable sizes on the clustered corpus (0.385 s at 50k, 4.70 s at 200k above),
so `auto` stays exact.

**First GPU requests** (RX 9060 XT, sidecar on the host unless noted): the GPU probe behind
`/health` took 1,214 ms in a fresh process; the first `GET /health` took 902 ms on the host and
3,255 ms in a new `rocm` container. The first `POST /cluster` (20,000 x 384, k 400) took 4,046 ms
with an empty Triton cache and 1,357 ms with a warm one; the following request took 151 to 178 ms.
The process then holds about 388 MiB of VRAM until it exits. These sidecar measurements are listed
in [`benchmarks/results/v1.1/sidecar-runs.md`](../benchmarks/results/v1.1/sidecar-runs.md).

What the sidecar runs on the GPU now: exact `/dedup` (emeans-core's `dedup(exact=True)`) and
`/cluster` (centered BF16 cast for training, FP32 final assignment) when the GPU is available and n
is at least `EMEANS_GPU_MIN_N`. Hybrid dedup (blocking and the per-row loop) and `/diversify` run
on the CPU.

`/cluster` with `k >= n` never calls the GPU: with as many clusters as rows, e-means does not always
return one row per cluster (the upstream cluster revival rule can leave some clusters empty and make
rows share a label; this is upstream e-means behaviour, not an emeans-rocm bug). The sidecar
therefore clamps k to n and, when `k == n`, skips e-means training and returns one row per cluster
(labels `0..n-1`, centroids = the rows, sizes all 1); `cluster_gpu` itself raises `ValueError` for
`k >= n`.

## Develop

```bash
uv sync && uv run pytest -q && uv run ruff check . && uv run ruff format --check .
```
