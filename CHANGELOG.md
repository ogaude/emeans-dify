# Changelog

## v1.1.1 (2026-12-11)

- The sidecar locks emeans-core 0.2.6 (was 0.2.5).
- Sidecar version 0.2.1.

## v1.1 (2026-12-10)

- The sidecar runs e-means through emeans-core on CPU and GPU: faiss-cpu `NumpyEmeans` on the
  CPU, emeans-rocm through emeans-core on the GPU, or emeans-core's stock GPU e-means.
- Sidecar version 0.2.0.
- Exact `/dedup` at threshold 1.0 now drops every exact copy, on CPU and GPU; v1.0 could keep some.
- `meta.engine` (from `/cluster`) is now emeans-core's own engine label on CPU and GPU.
  Clients matching the old strings must update. Old -> new:
  - `"faiss.contrib.e_means.NumpyEmeans"` -> `"faiss-cpu <version> NumpyEmeans"`
  - `"emeans_rocm.QuantizedEmeans"` -> `"emeans-rocm <version>"` (or
    `"emeans-rocm (source checkout)"` without dist metadata)
  - new: `"faiss.contrib.e_means (faiss <version>)"` when emeans-core's stock GPU e-means runs
  - `"none"` is unchanged when no training runs (k equals n)
- `/health` `api_version` stays 1: it covers the request/response shape, not label values such
  as `meta.engine`, which are free text.
- `meta.versions` and the `/health` `engines` field add `emeans_core`.
- Benchmarks: the results tables gain an "Engine source" column.
- The published Dify plugins are unchanged: e-means Tools 0.1.6 and e-means Diversity 0.1.2.
  Neither reads `meta.engine`.
