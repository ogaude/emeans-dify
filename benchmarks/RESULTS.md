# Benchmark results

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

### Real embeddings

**Cluster count k = ceil(N / 50)**

| N | k | Engine | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---:|---:|---:|---|
| 10000 | 200 | e-means (CPU) | 5 | 0.351 | 0.21584 | ok |
| 10000 | 200 | Lloyd's (scikit-learn) | 25 | 0.183 | 0.21817 | ok |
| 10000 | 200 | Lloyd's (faiss) | 25 | 0.365 | 0.21879 | ok |

**Cluster count k = 100**

| N | k | Engine | Iterations | Wall s (median) | Inertia per point | Status |
|---:|---:|---|---:|---:|---:|---|
| 10000 | 100 | e-means (CPU) | 5 | 0.340 | 0.22654 | ok |
| 10000 | 100 | Lloyd's (scikit-learn) | 25 | 0.101 | 0.22786 | ok |
| 10000 | 100 | Lloyd's (faiss) | 25 | 0.271 | 0.22798 | ok |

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

## Run details

- Versions: emeans-rocm 0.2.11, faiss-cpu 1.16.0, numpy 2.5.5, scikit-learn 1.9.1, torch 2.14.0+rocm10.1.0, torch_hip 7.16.26385
- Machine: Intel(R) Core(TM) Ultra 5 225 (10 threads), git 18dfef8; Intel(R) Core(TM) Ultra 5 225 (10 threads), git fce5903; Intel(R) Core(TM) Ultra 5 225 (10 threads), git d37c670
- GPU: AMD Radeon RX 9060 XT, HIP 7.16.26385
- Seed: 1234; dimension d = 768
- Generator: {"generator": "mix-v1", "components": 256, "a": 0.6, "b": 0.7, "weights": "dirichlet(1)"}
- unused_threshold: 0.1
- e-means epochs: 5; Lloyd's iterations: 25
- Wall budget per cell: 1800 s

Inertia per point is `1 - max cosine` to the unit-normalised centroids, measured by one shared scorer for every engine. Wall time covers training only and compares different amounts of work per engine; the iteration column shows that.
