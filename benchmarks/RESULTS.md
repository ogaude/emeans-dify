# Benchmark results

## v1.1 results (emeans-core)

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

### Real embeddings

**Cluster count k = ceil(N / 50)**

| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---|---:|---:|---:|---|
| 10000 | 200 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 0.446 | 0.21584 | ok |
| 10000 | 200 | Lloyd's (scikit-learn) | - | 25 | 0.195 | 0.21817 | ok |
| 10000 | 200 | Lloyd's (faiss) | - | 25 | 0.375 | 0.21879 | ok |

**Cluster count k = 100**

| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---|---:|---:|---:|---|
| 10000 | 100 | e-means (emeans-core, CPU) | faiss-cpu 1.16.0 | 5 | 0.418 | 0.22654 | ok |
| 10000 | 100 | Lloyd's (scikit-learn) | - | 25 | 0.126 | 0.22783 | ok |
| 10000 | 100 | Lloyd's (faiss) | - | 25 | 0.255 | 0.22798 | ok |

### GPU exact dedup against CPU exact dedup

Clustered unit rows with about 10 % near-duplicates at cosine 0.97 (seeded), threshold 0.95. Median of 3 runs after an untimed warm-up, one run at n = 200000. `dedup_exact_gpu_report` and `dedup_exact` are the sidecar's own functions; both run on emeans-core (GPU and CPU paths). The CPU side ran in a separate CPU-only process on the same cached data.

| d | n | CPU exact s | GPU exact s | Speedup | Drops (CPU / GPU) | Identical result | GPU peak GB (allocated / reserved) |
|---:|---:|---:|---:|---:|---|---|---:|
| 384 | 100 | 0.001 | 0.001 | 0.86x | 10 / 10 | yes | 0.08 / 0.09 |
| 384 | 500 | 0.002 | 0.002 | 1.11x | 50 / 50 | yes | 0.09 / 0.11 |
| 384 | 1000 | 0.005 | 0.003 | 1.75x | 100 / 100 | yes | 0.10 / 0.11 |
| 384 | 2000 | 0.014 | 0.006 | 2.40x | 200 / 200 | yes | 0.15 / 0.18 |
| 384 | 5000 | 0.058 | 0.013 | 4.39x | 500 / 500 | yes | 0.32 / 0.36 |
| 384 | 20000 | 0.653 | 0.087 | 7.53x | 2000 / 2000 | yes | 0.57 / 0.69 |
| 384 | 50000 | 3.923 | 0.385 | 10.20x | 5000 / 5000 | yes | 0.62 / 0.74 |
| 384 | 100000 | 15.936 | 1.291 | 12.34x | 10000 / 10000 | yes | 0.69 / 0.82 |
| 384 | 200000 | 64.040 | 4.696 | 13.64x | 20000 / 20000 | yes | 0.85 / 0.97 |
| 768 | 100 | 0.000 | 0.001 | 0.27x | 10 / 10 | yes | 0.08 / 0.09 |
| 768 | 500 | 0.002 | 0.002 | 0.86x | 50 / 50 | yes | 0.09 / 0.11 |
| 768 | 1000 | 0.006 | 0.004 | 1.67x | 100 / 100 | yes | 0.11 / 0.13 |
| 768 | 2000 | 0.016 | 0.007 | 2.11x | 200 / 200 | yes | 0.16 / 0.18 |
| 768 | 5000 | 0.073 | 0.020 | 3.72x | 500 / 500 | yes | 0.34 / 0.38 |
| 768 | 20000 | 0.926 | 0.126 | 7.33x | 2000 / 2000 | yes | 0.62 / 0.76 |
| 768 | 50000 | 5.736 | 0.546 | 10.50x | 5000 / 5000 | yes | 0.71 / 0.86 |
| 768 | 100000 | 22.177 | 1.836 | 12.08x | 10000 / 10000 | yes | 0.87 / 1.01 |
| 768 | 200000 | 87.838 | 6.739 | 13.03x | 20000 / 20000 | yes | 1.17 / 1.32 |

### CPU exact and hybrid dedup

Same data as the GPU dedup table, threshold 0.95, the sidecar's CPU functions on emeans-core. Hybrid s covers the blocking fit (cluster size 50) plus hybrid dedup with 16 neighbour clusters; hybrid recall is the share of exact drops it also finds.

| d | n | Exact s | Drops | Hybrid s | Hybrid recall | False drops |
|---:|---:|---:|---:|---:|---:|---:|
| 384 | 100 | 0.001 | 10 | - | - | - |
| 384 | 500 | 0.002 | 50 | - | - | - |
| 384 | 1000 | 0.005 | 100 | - | - | - |
| 384 | 2000 | 0.014 | 200 | - | - | - |
| 384 | 5000 | 0.058 | 500 | 0.158 | 1.000 | 0 |
| 384 | 20000 | 0.653 | 2000 | 0.776 | 1.000 | 0 |
| 384 | 50000 | 3.923 | 5000 | 2.341 | 1.000 | 0 |
| 384 | 100000 | 15.936 | 10000 | 7.282 | 1.000 | 0 |
| 384 | 200000 | 64.040 | 20000 | 24.683 | 1.000 | 0 |
| 768 | 100 | 0.000 | 10 | - | - | - |
| 768 | 500 | 0.002 | 50 | - | - | - |
| 768 | 1000 | 0.006 | 100 | - | - | - |
| 768 | 2000 | 0.016 | 200 | - | - | - |
| 768 | 5000 | 0.073 | 500 | 0.326 | 1.000 | 0 |
| 768 | 20000 | 0.926 | 2000 | 1.354 | 1.000 | 0 |
| 768 | 50000 | 5.736 | 5000 | 4.421 | 1.000 | 0 |
| 768 | 100000 | 22.177 | 10000 | 13.206 | 1.000 | 0 |
| 768 | 200000 | 87.838 | 20000 | 44.501 | 1.000 | 0 |

### Hybrid dedup recall on the low-contrast corpus

Low-contrast corpus (a tight cone with near-duplicate pairs placed across cluster borders), threshold 0.95, cluster size 50, 16 neighbour clusters. Recall is the share of exact drops that hybrid dedup also finds; agree is the share of blocking labels equal to an FP32 argmax over the blocking's own centroids. Train s is the blocking fit, hybrid s the hybrid dedup, exact s the CPU exact dedup.

| Rows | k | Blocking | Recall | Agree | False drops | Train s | Hybrid s | Exact s | Peak GB |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 21500 | 430 | e-means (emeans-core, CPU) | 0.935 | 1.000 | 0 | 0.549 | 0.269 | 0.761 | - |
| 21500 | 430 | e-means (emeans-core, GPU, BF16) | 0.879 | 1.000 | 0 | 0.456 | 0.396 | 0.761 | 0.08 |
| 21500 | 430 | e-means (emeans-core, GPU, centered BF16) | 0.924 | 1.000 | 0 | 0.049 | 0.758 | 0.761 | 0.16 |
| 21500 | 430 | e-means (emeans-core, GPU, FP32) | 0.937 | 1.000 | 0 | 0.034 | 0.634 | 0.761 | 0.08 |
| 53750 | 1075 | e-means (emeans-core, CPU) | 0.887 | 1.000 | 0 | 1.755 | 0.983 | 4.462 | - |
| 53750 | 1075 | e-means (emeans-core, GPU, BF16) | 0.766 | 1.000 | 0 | 0.057 | 1.051 | 4.462 | 0.14 |
| 53750 | 1075 | e-means (emeans-core, GPU, centered BF16) | 0.880 | 1.000 | 0 | 0.051 | 0.967 | 4.462 | 0.32 |
| 53750 | 1075 | e-means (emeans-core, GPU, FP32) | 0.879 | 1.000 | 0 | 0.071 | 0.919 | 4.462 | 0.14 |
| 107500 | 2150 | e-means (emeans-core, CPU) | 0.832 | 1.000 | 0 | 5.483 | 2.511 | 17.762 | - |
| 107500 | 2150 | e-means (emeans-core, GPU, BF16) | 0.648 | 1.000 | 0 | 0.168 | 2.480 | 17.762 | 0.25 |
| 107500 | 2150 | e-means (emeans-core, GPU, centered BF16) | 0.835 | 1.000 | 0 | 0.077 | 2.463 | 17.762 | 0.54 |
| 107500 | 2150 | e-means (emeans-core, GPU, FP32) | 0.833 | 1.000 | 0 | 0.195 | 2.300 | 17.762 | 0.24 |
| 215000 | 4300 | e-means (emeans-core, CPU) | 0.782 | 1.000 | 0 | 18.953 | 6.603 | 73.457 | - |
| 215000 | 4300 | e-means (emeans-core, GPU, BF16) | 0.539 | 1.000 | 0 | 0.132 | 6.636 | 73.457 | 0.46 |
| 215000 | 4300 | e-means (emeans-core, GPU, centered BF16) | 0.788 | 1.000 | 0 | 0.169 | 5.114 | 73.457 | 0.71 |
| 215000 | 4300 | e-means (emeans-core, GPU, FP32) | 0.786 | 1.000 | 0 | 0.628 | 6.085 | 73.457 | 0.45 |

### Diversity rerank latency (layer 1, plugin flow against live TEI and sidecar)

Embedding model BAAI/bge-small-en-v1.5 on TEI CPU; sidecar on CPU; Intel(R) Core(TM) Ultra 5 225 (10 threads). p50 and p95 over 20 runs after 3 warm-ups (nearest rank), milliseconds. `embed only` is the embedding call alone for the query and the candidates, the cost a plain retrieval would not pay.

| Candidates | top_n | Method | Embed p50 | Diversify p50 | Total p50 | Total p95 |
|---:|---:|---|---:|---:|---:|---:|
| 10 | 3 | cluster | 236.6 | 6.3 | 246.6 | 299.1 |
| 10 | 3 | mmr | 239.7 | 3.2 | 245.0 | 314.4 |
| 10 | 5 | cluster | 218.1 | 6.4 | 227.1 | 290.6 |
| 10 | 5 | mmr | 237.2 | 3.0 | 240.7 | 314.1 |
| 25 | 3 | cluster | 507.0 | 7.8 | 516.2 | 637.6 |
| 25 | 3 | mmr | 445.6 | 3.6 | 451.5 | 561.1 |
| 25 | 5 | cluster | 425.9 | 8.3 | 436.7 | 515.6 |
| 25 | 5 | mmr | 469.1 | 3.8 | 473.6 | 545.9 |
| 50 | 3 | cluster | 1069.1 | 9.4 | 1083.5 | 1218.3 |
| 50 | 3 | mmr | 1076.0 | 15.8 | 1095.4 | 1369.6 |
| 50 | 5 | cluster | 1042.6 | 9.3 | 1055.0 | 1230.3 |
| 50 | 5 | mmr | 1077.1 | 15.4 | 1096.4 | 1326.9 |
| 100 | 3 | cluster | 1998.9 | 12.9 | 2017.2 | 2227.2 |
| 100 | 3 | mmr | 2046.3 | 12.8 | 2069.4 | 2379.2 |
| 100 | 5 | cluster | 2100.8 | 11.3 | 2119.9 | 2291.5 |
| 100 | 5 | mmr | 2068.4 | 13.7 | 2090.0 | 2679.5 |
| 10 | - | embed only | 302.1 | - | 302.1 | 357.1 |
| 25 | - | embed only | 492.4 | - | 492.4 | 594.8 |
| 50 | - | embed only | 1146.5 | - | 1146.5 | 1478.7 |
| 100 | - | embed only | 2125.6 | - | 2125.6 | 2375.9 |

### Sidecar measurements (v1.1)

Measurements taken on the sidecar itself rather than by the benchmark scripts, so they are not in
the `.jsonl` records above. All of them ran on emeans-core 0.2.5 (emeans-rocm 0.2.16 on the GPU).
Sources: the phase 5 run records (not in the repo) for the CPU rows and the image size, and the
phase 6 run records and container log (not in the repo) for the GPU rows.

**CPU dedup in the sidecar** (phase 5 run records). Synthetic 384-d rows, threshold
0.95, `OMP_NUM_THREADS=4` as in the image, median of 5 alternating runs after one warm-up each.

| Path | Rows | Median |
|---|---:|---:|
| Hybrid: clustering plus the hybrid check (cluster size 50, 16 neighbours) | 20,000 | 723 ms |
| Hybrid: clustering plus the hybrid check (cluster size 50, 16 neighbours) | 50,000 | 2,605 ms |
| Exact | 20,000 | 752 ms |
| Exact | 50,000 | 4,328 ms |
| Exact, real 768-d rows (`BAAI/bge-base-en-v1.5`) | 10,000 | 292 ms |

**CPU image** (phase 5 run records): `docker build --target cpu` gives a 424 MB image
with neither torch nor emeans-rocm installed; its `/health` reports backend `cpu` and
`emeans_core` 0.2.5.

**Threshold 1.0** (phase 5 and phase 6 run records): on four test sets
of 1,000 rows each (250 distinct rows, each present four times; 384-d and 768-d), exact dedup on
emeans-core keeps 250 rows on every set, on the CPU and on the GPU.

**First GPU requests** (phase 6 run records; AMD Radeon RX 9060 XT, torch
2.14.0+rocm10.1.0):

- The GPU probe behind `/health`, in a fresh process: 1,214 ms. It imports torch and starts HIP; it
  does not import emeans-rocm.
- First `GET /health`: 902 ms for the sidecar on the host (uvicorn, one worker) and 3,255 ms in a
  new `rocm` container.
- First `POST /cluster` (20,000 x 384, k 400) on the host: 4,046 ms with an empty Triton cache and
  1,357 ms with a warm one; the following request took 151 to 178 ms. The process then holds about
  388 MiB of VRAM until it exits.

**ROCm image** (phase 6 run records and container log): `docker build
--target rocm` gives a 9.23 GB image. `/health` `engines` from a container on the RX 9060 XT:

```json
{"emeans_core": "0.2.5", "faiss": "1.16.0", "numpy": "2.5.5", "python": "3.12.16", "emeans_rocm": "0.2.16", "torch": "2.14.0+rocm10.1.0"}
```

**GPU exact dedup through `/dedup`** (phase 6 run records, live GPU tests): at threshold
1.0 the route keeps 250 rows on each of the four sets above, every dropped row's similarity to its
representative is within 2e-6 of 1, and the reserved VRAM returns to its warm baseline after every
exact request.

### Run details

- Versions: emeans-core 0.2.5, emeans-rocm 0.2.16, faiss-cpu 1.16.0, numpy 2.5.5, scikit-learn 1.9.1, torch 2.14.0+rocm10.1.0, torch_hip 7.16.26385
- GPU: AMD Radeon RX 9060 XT, HIP 7.16.26385
- Machine: Intel(R) Core(TM) Ultra 5 225 (10 threads), git ed0df62; Intel(R) Core(TM) Ultra 5 225 (10 threads), git 07882fa; Intel(R) Core(TM) Ultra 5 225 (10 threads), git a3cf755; Intel(R) Core(TM) Ultra 5 225 (10 threads), git d4bad0f
- Seed: 1234; dimension d = 768
- Generator: {"generator": "mix-v1", "components": 256, "a": 0.6, "b": 0.7, "weights": "dirichlet(1)"}
- unused_threshold: 0.1
- e-means epochs: 5; Lloyd's iterations: 25
- Wall budget per cell: 1800 s

Inertia per point is `1 - max cosine` to the unit-normalised centroids, measured by one shared scorer for every engine. Wall time covers training only and compares different amounts of work per engine; the iteration column shows that.

## v1.0 results (history)

These rows were measured with the v1.0 code: faiss `NumpyEmeans` on the CPU and emeans-rocm 0.2.11 called directly on the GPU. The sidecar no longer runs that code; the rows are kept as history and are not comparable cell for cell with the v1.1 rows. GPU peak memory in particular measures different work: the v1.0 peak covers the upload and the training, the v1.1 peak the whole emeans-core fit, which adds an FP32 labelling pass over every row.

### Latency on synthetic data

**Cluster count k = ceil(N / 50)**

| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---|---:|---:|---:|---|
| 50 | 1 | Lloyd's (scikit-learn) | - | 2 | 0.005 | 0.33292 | ok |
| 50 | 1 | Lloyd's (faiss) | - | 25 | 0.000 | 0.33292 | ok |
| 50 | 1 | e-means (CPU) | - | 5 | 0.004 | 0.33292 | ok |
| 50 | 1 | e-means ROCm (centered BF16) | - | 5 | 0.029 | 0.33292 | ok |
| 50 | 1 | e-means ROCm (FP32) | - | 5 | 0.022 | 0.33292 | ok |
| 500 | 10 | Lloyd's (scikit-learn) | - | 13 | 0.008 | 0.32104 | ok |
| 500 | 10 | Lloyd's (faiss) | - | 25 | 0.001 | 0.32534 | ok |
| 500 | 10 | e-means (CPU) | - | 5 | 0.030 | 0.31808 | ok |
| 500 | 10 | e-means ROCm (centered BF16) | - | 5 | 0.042 | 0.31743 | ok |
| 500 | 10 | e-means ROCm (FP32) | - | 5 | 0.033 | 0.31733 | ok |
| 10000 | 200 | Lloyd's (scikit-learn) | - | 22 | 0.148 | 0.18953 | ok |
| 10000 | 200 | Lloyd's (faiss) | - | 25 | 0.137 | 0.19263 | ok |
| 10000 | 200 | e-means (CPU) | - | 5 | 0.374 | 0.18044 | ok |
| 10000 | 200 | e-means ROCm (centered BF16) | - | 5 | 0.027 | 0.17593 | ok |
| 10000 | 200 | e-means ROCm (FP32) | - | 5 | 0.024 | 0.17636 | ok |
| 100000 | 2000 | Lloyd's (scikit-learn) | - | 15 | 5.841 | 0.15876 | ok |
| 100000 | 2000 | Lloyd's (faiss) | - | 25 | 10.095 | 0.15885 | ok |
| 100000 | 2000 | e-means (CPU) | - | 5 | 7.731 | 0.15819 | ok |
| 100000 | 2000 | e-means ROCm (centered BF16) | - | 5 | 0.567 | 0.15846 | ok |
| 100000 | 2000 | e-means ROCm (FP32) | - | 5 | 0.566 | 0.15848 | ok |
| 1000000 | 20000 | Lloyd's (scikit-learn) | - | 20 | 896.485 | 0.15761 | ok |
| 1000000 | 20000 | Lloyd's (faiss) | - | - | - | - | timeout > 1800 s |
| 1000000 | 20000 | e-means (CPU) | - | 5 | 644.958 | 0.15687 | ok |
| 1000000 | 20000 | e-means ROCm (centered BF16) | - | 5 | 3.278 | 0.15713 | ok |
| 1000000 | 20000 | e-means ROCm (FP32) | - | 5 | 23.760 | 0.15713 | ok |

**Cluster count k = 100**

| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---|---:|---:|---:|---|
| 50 | 100 | Lloyd's (scikit-learn) | - | - | - | - | skipped (k >= N) |
| 50 | 100 | Lloyd's (faiss) | - | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means (CPU) | - | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means ROCm (centered BF16) | - | - | - | - | skipped (k >= N) |
| 50 | 100 | e-means ROCm (FP32) | - | - | - | - | skipped (k >= N) |
| 500 | 100 | Lloyd's (scikit-learn) | - | 8 | 0.008 | 0.19526 | ok |
| 500 | 100 | Lloyd's (faiss) | - | 25 | 0.006 | 0.20029 | ok |
| 500 | 100 | e-means (CPU) | - | 5 | 0.021 | 0.19725 | ok |
| 500 | 100 | e-means ROCm (centered BF16) | - | 5 | 0.021 | 0.19745 | ok |
| 500 | 100 | e-means ROCm (FP32) | - | 5 | 0.017 | 0.19626 | ok |
| 10000 | 100 | Lloyd's (scikit-learn) | - | 25 | 0.103 | 0.22503 | ok |
| 10000 | 100 | Lloyd's (faiss) | - | 25 | 0.168 | 0.23031 | ok |
| 10000 | 100 | e-means (CPU) | - | 5 | 0.340 | 0.21802 | ok |
| 10000 | 100 | e-means ROCm (centered BF16) | - | 5 | 0.027 | 0.21971 | ok |
| 10000 | 100 | e-means ROCm (FP32) | - | 5 | 0.023 | 0.21913 | ok |
| 100000 | 100 | Lloyd's (scikit-learn) | - | 25 | 1.154 | 0.22744 | ok |
| 100000 | 100 | Lloyd's (faiss) | - | 25 | 2.223 | 0.23018 | ok |
| 100000 | 100 | e-means (CPU) | - | 5 | 2.439 | 0.22184 | ok |
| 100000 | 100 | e-means ROCm (centered BF16) | - | 5 | 0.366 | 0.22316 | ok |
| 100000 | 100 | e-means ROCm (FP32) | - | 5 | 0.295 | 0.22260 | ok |
| 1000000 | 100 | Lloyd's (scikit-learn) | - | 25 | 17.228 | 0.22984 | ok |
| 1000000 | 100 | Lloyd's (faiss) | - | 25 | 26.507 | 0.22693 | ok |
| 1000000 | 100 | e-means (CPU) | - | 5 | 26.483 | 0.22081 | ok |
| 1000000 | 100 | e-means ROCm (centered BF16) | - | 5 | 0.850 | 0.22067 | ok |
| 1000000 | 100 | e-means ROCm (FP32) | - | 5 | 0.618 | 0.22052 | ok |

### Real embeddings

**Cluster count k = ceil(N / 50)**

| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---|---:|---:|---:|---|
| 10000 | 200 | Lloyd's (scikit-learn) | - | 25 | 0.183 | 0.21817 | ok |
| 10000 | 200 | Lloyd's (faiss) | - | 25 | 0.365 | 0.21879 | ok |
| 10000 | 200 | e-means (CPU) | - | 5 | 0.351 | 0.21584 | ok |

**Cluster count k = 100**

| N | k | Engine | Engine source | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---|---:|---:|---:|---|
| 10000 | 100 | Lloyd's (scikit-learn) | - | 25 | 0.101 | 0.22786 | ok |
| 10000 | 100 | Lloyd's (faiss) | - | 25 | 0.271 | 0.22798 | ok |
| 10000 | 100 | e-means (CPU) | - | 5 | 0.340 | 0.22654 | ok |

### GPU exact dedup against CPU exact dedup

Clustered unit rows with about 10 % near-duplicates at cosine 0.97 (seeded), threshold 0.95. Median of 3 runs after an untimed warm-up, one run at n = 200000. `dedup_exact_gpu` and `dedup_exact` are the sidecar's own functions.

| d | n | CPU exact s | GPU exact s | Speedup | Drops (CPU / GPU) | Identical result | GPU peak GB (allocated / reserved) |
|---:|---:|---:|---:|---:|---|---|---:|
| 384 | 100 | 0.000 | 0.001 | 0.39x | 10 / 10 | yes | 0.08 / 0.09 |
| 384 | 500 | 0.004 | 0.004 | 0.91x | 50 / 50 | yes | 0.09 / 0.09 |
| 384 | 1000 | 0.013 | 0.013 | 1.01x | 100 / 100 | yes | 0.10 / 0.11 |
| 384 | 2000 | 0.032 | 0.026 | 1.25x | 200 / 200 | yes | 0.10 / 0.11 |
| 384 | 5000 | 0.103 | 0.066 | 1.57x | 500 / 500 | yes | 0.13 / 0.15 |
| 384 | 20000 | 0.640 | 0.282 | 2.27x | 2000 / 2000 | yes | 0.23 / 0.31 |
| 384 | 50000 | 2.491 | 0.787 | 3.17x | 5000 / 5000 | yes | 0.45 / 0.58 |
| 384 | 100000 | 8.135 | 1.878 | 4.33x | 10000 / 10000 | yes | 0.81 / 1.11 |
| 384 | 200000 | 31.234 | 4.888 | 6.39x | 20000 / 20000 | yes | 1.52 / 2.14 |
| 768 | 100 | 0.000 | 0.001 | 0.72x | 10 / 10 | yes | 0.08 / 0.09 |
| 768 | 500 | 0.003 | 0.004 | 0.93x | 50 / 50 | yes | 0.09 / 0.11 |
| 768 | 1000 | 0.014 | 0.013 | 1.10x | 100 / 100 | yes | 0.10 / 0.11 |
| 768 | 2000 | 0.032 | 0.026 | 1.21x | 200 / 200 | yes | 0.11 / 0.13 |
| 768 | 5000 | 0.115 | 0.070 | 1.65x | 500 / 500 | yes | 0.14 / 0.15 |
| 768 | 20000 | 0.811 | 0.300 | 2.70x | 2000 / 2000 | yes | 0.30 / 0.34 |
| 768 | 50000 | 3.575 | 0.906 | 3.95x | 5000 / 5000 | yes | 0.60 / 0.67 |
| 768 | 100000 | 14.306 | 2.261 | 6.33x | 10000 / 10000 | yes | 1.12 / 1.24 |
| 768 | 200000 | 50.458 | 6.464 | 7.81x | 20000 / 20000 | yes | 2.14 / 2.36 |

### Hybrid dedup recall on the low-contrast corpus

Low-contrast corpus (a tight cone with near-duplicate pairs placed across cluster borders), threshold 0.95, cluster size 50, 16 neighbour clusters. Recall is the share of exact drops that hybrid dedup also finds; agree is the share of blocking labels equal to an FP32 argmax over the blocking's own centroids. Train s is the blocking fit, hybrid s the hybrid dedup, exact s the CPU exact dedup.

| Rows | k | Blocking | Recall | Agree | False drops | Train s | Hybrid s | Exact s | Peak GB |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 21500 | 430 | e-means (faiss NumpyEmeans, CPU) | 0.921 | 1.000 | 0 | 0.353 | 3.467 | 0.617 | - |
| 21500 | 430 | e-means ROCm (BF16) | 0.852 | 0.647 | 0 | 0.919 | 5.763 | 0.617 | 0.16 |
| 21500 | 430 | e-means ROCm (centered BF16) | 0.930 | 1.000 | 0 | 0.268 | 2.694 | 0.617 | 0.24 |
| 21500 | 430 | e-means ROCm (FP32) | 0.942 | 1.000 | 0 | 0.526 | 3.149 | 0.617 | 0.16 |
| 53750 | 1075 | e-means (faiss NumpyEmeans, CPU) | 0.890 | 1.000 | 0 | 1.314 | 9.590 | 2.650 | - |
| 53750 | 1075 | e-means ROCm (BF16) | 0.660 | 0.499 | 0 | 0.256 | 18.548 | 2.650 | 0.25 |
| 53750 | 1075 | e-means ROCm (centered BF16) | 0.882 | 1.000 | 0 | 0.047 | 8.712 | 2.650 | 0.40 |
| 53750 | 1075 | e-means ROCm (FP32) | 0.874 | 1.000 | 0 | 0.071 | 7.804 | 2.650 | 0.22 |
| 107500 | 2150 | e-means (faiss NumpyEmeans, CPU) | 0.837 | 1.000 | 0 | 3.253 | 23.797 | 9.304 | - |
| 107500 | 2150 | e-means ROCm (BF16) | 0.537 | 0.373 | 0 | 0.145 | 37.502 | 9.304 | 0.37 |
| 107500 | 2150 | e-means ROCm (centered BF16) | 0.839 | 1.000 | 0 | 0.076 | 20.071 | 9.304 | 0.63 |
| 107500 | 2150 | e-means ROCm (FP32) | 0.834 | 1.000 | 0 | 0.189 | 19.737 | 9.304 | 0.33 |
| 215000 | 4300 | e-means (faiss NumpyEmeans, CPU) | 0.786 | 1.000 | 0 | 10.068 | 48.481 | 34.889 | - |
| 215000 | 4300 | e-means ROCm (BF16) | 0.399 | 0.292 | 0 | 0.128 | 92.159 | 34.889 | 0.63 |
| 215000 | 4300 | e-means ROCm (centered BF16) | 0.790 | 1.000 | 0 | 0.169 | 44.685 | 34.889 | 0.86 |
| 215000 | 4300 | e-means ROCm (FP32) | 0.784 | 1.000 | 0 | 0.622 | 48.136 | 34.889 | 0.54 |

### Diversity rerank latency (layer 1, plugin flow against live TEI and sidecar)

Embedding model BAAI/bge-small-en-v1.5 on TEI CPU; sidecar on CPU; Intel(R) Core(TM) Ultra 5 225 (10 threads). p50 and p95 over 20 runs after 3 warm-ups (nearest rank), milliseconds. `embed only` is the embedding call alone for the query and the candidates, the cost a plain retrieval would not pay.

| Candidates | top_n | Method | Embed p50 | Diversify p50 | Total p50 | Total p95 |
|---:|---:|---|---:|---:|---:|---:|
| 10 | 3 | cluster | 167.8 | 11.3 | 183.6 | 241.4 |
| 10 | 3 | mmr | 186.4 | 2.6 | 189.5 | 248.8 |
| 10 | 5 | cluster | 210.5 | 11.7 | 223.3 | 349.7 |
| 10 | 5 | mmr | 194.5 | 3.1 | 198.2 | 256.7 |
| 25 | 3 | cluster | 357.9 | 17.1 | 379.3 | 511.5 |
| 25 | 3 | mmr | 370.9 | 2.9 | 374.8 | 561.4 |
| 25 | 5 | cluster | 415.3 | 17.7 | 438.7 | 563.8 |
| 25 | 5 | mmr | 424.4 | 3.1 | 428.4 | 549.9 |
| 50 | 3 | cluster | 840.1 | 20.1 | 874.4 | 1039.5 |
| 50 | 3 | mmr | 877.8 | 8.5 | 889.2 | 1061.5 |
| 50 | 5 | cluster | 835.3 | 20.0 | 857.9 | 1289.9 |
| 50 | 5 | mmr | 942.8 | 11.7 | 962.0 | 1162.5 |
| 100 | 3 | cluster | 1633.9 | 20.1 | 1658.3 | 1923.1 |
| 100 | 3 | mmr | 1687.4 | 10.5 | 1705.9 | 1853.1 |
| 100 | 5 | cluster | 1590.0 | 20.6 | 1615.8 | 1896.7 |
| 100 | 5 | mmr | 1688.9 | 10.0 | 1707.7 | 1884.0 |
| 10 | - | embed only | 199.5 | - | 199.5 | 259.5 |
| 25 | - | embed only | 385.8 | - | 385.8 | 483.1 |
| 50 | - | embed only | 831.2 | - | 831.2 | 962.3 |
| 100 | - | embed only | 1590.4 | - | 1590.4 | 1817.9 |

### Per-document pipeline sizes (CPU sidecar)

Sidecar on CPU (Intel(R) Core(TM) Ultra 5 225, 10 threads), 384-d embeddings. `/dedup` exact at threshold 0.95, `/cluster` with target_cluster_size 50. Request time through HTTP including base64 transfer; p50 and p95 over 20 runs after 3 warm-ups, milliseconds.

| n | /dedup p50 | /dedup p95 | /cluster p50 | /cluster p95 |
|---:|---:|---:|---:|---:|
| 100 | 3.1 | 3.2 | 8.1 | 8.3 |
| 500 | 11.8 | 12.6 | 15.7 | 19.9 |
| 1000 | 24.2 | 24.8 | 25.8 | 26.6 |
| 2000 | 49.4 | 50.5 | 46.3 | 48.8 |

### v1.0 text from the READMEs

The prose and hand-written tables below left the READMEs in v1.1 and are kept here as they were. Their numbers are v1.0 measurements; the v1.1 numbers are in "v1.1 results (emeans-core)" above.

### From benchmarks/README.md (v1.0)

Measured with the v1.0 code: e-means through faiss `NumpyEmeans` on the CPU, emeans-rocm 0.2.x called directly on the GPU, the sidecar's own exact dedup. The sidecar no longer runs this code.

*v1.0, copied unchanged from `benchmarks/README.md` as it stood before v1.1 (headings moved down a level, links pointed at the repository root).*

#### Real-data check (v1.0)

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

#### Results (v1.0)

Full tables are in [RESULTS.md](/benchmarks/RESULTS.md); raw records are in `results/cpu.jsonl` (30 cells:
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

#### Rerank latency (v1.0)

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
numbers as an upper bound on a quiet machine. Full table: [RESULTS.md](/benchmarks/RESULTS.md) (section
"Diversity rerank latency"); raw records with model, CPU, thread count and git SHA are in
`results/latency.jsonl`. Layer 2, the same call through Dify, is in "Through Dify (Retrieval Testing)" below.

#### Through Dify (Retrieval Testing, v1.0)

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

#### Where the GPU matters (v1.0)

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

### From emeans-server/README.md (v1.0)

Measured with the v1.0 code: e-means through faiss `NumpyEmeans` on the CPU, emeans-rocm 0.2.x called directly on the GPU, the sidecar's own exact dedup. The sidecar no longer runs this code.

*v1.0, copied unchanged from `emeans-server/README.md` as it stood before v1.1 (headings moved down a level, links pointed at the repository root).*

#### Exact dedup at threshold 1.0 (v1.0)

Exact dedup (and `auto`, which resolves to exact) runs through emeans-core's `dedup(exact=True)`
on the CPU and on the GPU, with the same leader rule: each row is compared with every earlier kept
row and dropped when its best similarity is at least `threshold - tolerance`. Similarities near
that cut are computed again in float64, so at threshold 1.0 every exact copy drops. This changes
v1.0 behaviour: the v1.0 FP32 exact path could keep copies at threshold 1.0 (873 of 1,000 rows kept
on one 384-d test set with 250 distinct rows).

#### Hybrid dedup: exact against hybrid on CPU, recall harness (v1.0)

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

#### Observed `/health` from the v1.0 ROCm container

Observed `/health` from the container on the RX 9060 XT:

```json
{"backend": "rocm", "gpu": {"enabled": true, "reason": "GPU available"},
 "engines": {"emeans_rocm": "0.2.11", "torch": "2.14.0+rocm10.1.0", "faiss": "1.16.0"}}
```

#### GPU results (gfx1200, 2026-11-30, v1.0)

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

##### Re-run with emeans-rocm 0.2.11 (sidecar engine code, 2026-12-01)

Same GPU (RX 9060 XT, gfx1200), torch 2.14.0+rocm10.1.0 (HIP 7.16.26385), emeans-rocm 0.2.11,
faiss-cpu 1.16.0, numpy 2.5.5, Python 3.12.13, local venv. The host was shared with other
workloads during the dedup run, so its CPU timings carry load noise; the recall run was repeated
on 2026-12-02 on an idle host with per-variant VRAM peaks (recall and agreement unchanged, the
table below is that run). The raw records are in
[`benchmarks/results/gpu_dedup.jsonl`](/benchmarks/results/gpu_dedup.jsonl) and
[`benchmarks/results/gpu_recall.jsonl`](/benchmarks/results/gpu_recall.jsonl); the scripts are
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

### From README.md (v1.0)

Measured with the v1.0 code: e-means through faiss `NumpyEmeans` on the CPU, emeans-rocm 0.2.x called directly on the GPU, the sidecar's own exact dedup. The sidecar no longer runs this code.

*v1.0, copied unchanged from `README.md` as it stood before v1.1 (headings moved down a level, links pointed at the repository root).* The same text in French was in `README.fr.md`; only the English copy is kept.

#### Benchmarks (v1.0)

e-means (CPU, and ROCm on an AMD GPU) against Lloyd's (scikit-learn) and Lloyd's (faiss), on
seeded synthetic embeddings at d = 768, all engines scored by one shared scorer. Wall time
compares different amounts of work (5 e-means epochs against up to 25 Lloyd's iterations; the
iteration column shows the count), so it is not a cost per iteration. Measured on an Intel Core
Ultra 5 225 (10 threads) and an AMD Radeon RX 9060 XT; the host was shared with about 25 unrelated
containers (load average 3 to 10), so timings under about 1 s are noisy.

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
[benchmarks/README.md](/benchmarks/README.md); all tables, including the real-data, GPU dedup and
latency ones: [benchmarks/RESULTS.md](/benchmarks/RESULTS.md); raw records in
`benchmarks/results/*.jsonl`.

#### Rerank latency (v1.0)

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

#### Where the GPU matters (v1.0)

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
emeans-core on the CPU and the GPU (see [emeans-server/README.md](/emeans-server/README.md)).

Exact dedup on the GPU gave the same kept list and dropped map as the CPU in all 18 measured
cells (margin-safe data; boundary pairs may differ, see above). GPU clustering inertia per point
stays within 0.005 of CPU e-means in every cell with N >= 10k. Peak VRAM at N = 1M, k = 20,000 was
4.34 GB (centered BF16). Below about 1,000 rows the GPU is not faster, and a cold process pays
extra on its first call (a first `/cluster` of 3,191 ms at n = 25,000 included the Triton kernel
build; that is a smoke-test figure, not a benchmark). Sources: `benchmarks/results/rocm.jsonl`,
`gpu_dedup.jsonl`, `latency.jsonl`, `pipeline_sizes.jsonl`, and the "GPU results" section of
[emeans-server/README.md](/emeans-server/README.md).

### Run details

- Versions: emeans-rocm 0.2.11, faiss-cpu 1.16.0, numpy 2.5.5, scikit-learn 1.9.1, torch 2.14.0+rocm10.1.0, torch_hip 7.16.26385
- GPU: AMD Radeon RX 9060 XT, HIP 7.16.26385
- Machine: Intel(R) Core(TM) Ultra 5 225 (10 threads), git 18dfef8; Intel(R) Core(TM) Ultra 5 225 (10 threads), git fce5903; Intel(R) Core(TM) Ultra 5 225 (10 threads), git d37c670; Intel(R) Core(TM) Ultra 5 225 (10 threads), git 21ab0de
- Seed: 1234; dimension d = 768
- Generator: {"generator": "mix-v1", "components": 256, "a": 0.6, "b": 0.7, "weights": "dirichlet(1)"}
- unused_threshold: 0.1
- e-means epochs: 5; Lloyd's iterations: 25
- Wall budget per cell: 1800 s

Inertia per point is `1 - max cosine` to the unit-normalised centroids, measured by one shared scorer for every engine. Wall time covers training only and compares different amounts of work per engine; the iteration column shows that.
