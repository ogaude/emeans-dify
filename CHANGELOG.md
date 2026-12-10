# Changelog

## v1.1 (unreleased)

- The sidecar runs e-means through emeans-core on CPU and GPU: faiss-cpu `NumpyEmeans` on the
  CPU, emeans-rocm through emeans-core on the GPU, or emeans-core's stock GPU e-means.
- Sidecar version 0.2.0.
- `meta.engine` (from `/cluster`) is now emeans-core's own engine label on CPU and GPU.
  Clients matching the old strings must update. Old -> new:
  - `"faiss.contrib.e_means.NumpyEmeans"` -> `"faiss-cpu <version> NumpyEmeans"`
  - `"emeans_rocm.QuantizedEmeans"` -> `"emeans-rocm <version>"`
  - new: `"faiss.contrib.e_means (faiss <version>)"` when emeans-core's stock GPU e-means runs
  - `"none"` is unchanged when no training runs (k equals n)
- `meta.versions` and the `/health` `engines` field add `emeans_core`.
- Benchmarks: the results tables gain an "Engine source" column.
- The published Dify plugins are unchanged: e-means Tools 0.1.6 and e-means Diversity 0.1.2.
  Neither reads `meta.engine`.
