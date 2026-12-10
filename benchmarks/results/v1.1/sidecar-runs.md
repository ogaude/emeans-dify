### Sidecar measurements (v1.1)

Measurements taken on the sidecar itself rather than by the benchmark scripts, so they are not in
the `.jsonl` records above. All of them ran on emeans-core 0.2.5 (emeans-rocm 0.2.16 on the GPU).
Sources: the phase 5 run records (05-RESULTS) for the CPU rows and the image size, and the phase 6
run records (06-RESULTS, logs/06-04-container.log) for the GPU rows.

**CPU dedup in the sidecar** (phase 5 run records, 05-RESULTS). Synthetic 384-d rows, threshold
0.95, `OMP_NUM_THREADS=4` as in the image, median of 5 alternating runs after one warm-up each.

| Path | Rows | Median |
|---|---:|---:|
| Hybrid: clustering plus the hybrid check (cluster size 50, 16 neighbours) | 20,000 | 723 ms |
| Hybrid: clustering plus the hybrid check (cluster size 50, 16 neighbours) | 50,000 | 2,605 ms |
| Exact | 20,000 | 752 ms |
| Exact | 50,000 | 4,328 ms |
| Exact, real 768-d rows (`BAAI/bge-base-en-v1.5`) | 10,000 | 292 ms |

**CPU image** (phase 5 run records, 05-RESULTS): `docker build --target cpu` gives a 424 MB image
with neither torch nor emeans-rocm installed; its `/health` reports backend `cpu` and
`emeans_core` 0.2.5.

**Threshold 1.0** (phase 5 and phase 6 run records, 05-RESULTS and 06-RESULTS): on four test sets
of 1,000 rows each (250 distinct rows, each present four times; 384-d and 768-d), exact dedup on
emeans-core keeps 250 rows on every set, on the CPU and on the GPU.

**First GPU requests** (phase 6 run records, 06-RESULTS; AMD Radeon RX 9060 XT, torch
2.14.0+rocm10.1.0):

- The GPU probe behind `/health`, in a fresh process: 1,214 ms. It imports torch and starts HIP; it
  does not import emeans-rocm.
- First `GET /health`: 902 ms for the sidecar on the host (uvicorn, one worker) and 3,255 ms in a
  new `rocm` container.
- First `POST /cluster` (20,000 x 384, k 400) on the host: 4,046 ms with an empty Triton cache and
  1,357 ms with a warm one; the following request took 151 to 178 ms. The process then holds about
  388 MiB of VRAM until it exits.

**ROCm image** (phase 6 run records, 06-RESULTS and logs/06-04-container.log): `docker build
--target rocm` gives a 9.23 GB image. `/health` `engines` from a container on the RX 9060 XT:

```json
{"emeans_core": "0.2.5", "faiss": "1.16.0", "numpy": "2.5.5", "python": "3.12.16", "emeans_rocm": "0.2.16", "torch": "2.14.0+rocm10.1.0"}
```

**GPU exact dedup through `/dedup`** (phase 6 run records, 06-RESULTS, live GPU tests): at threshold
1.0 the route keeps 250 rows on each of the four sets above, every dropped row's similarity to its
representative is within 2e-6 of 1, and the reserved VRAM returns to its warm baseline after every
exact request.
