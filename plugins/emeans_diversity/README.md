# e-means Diversity Rerank

A rerank model for Dify that keeps retrieval results covering different subtopics instead of
repeating one. It embeds the query and the retrieved chunks with your own embedding endpoint,
scores them by cosine similarity, and asks your own e-means sidecar to pick a diverse subset.
Nothing leaves your infrastructure. e-means is Meta's spherical clustering method.

### What's new in 0.1.2

- The manifest now lists a support contact.
- The `dify_plugin` requirement is written as `>=0.11.1,<0.12` and `httpx` as `>=0.28.1,<1`, so the Marketplace validator can read the version range. No behaviour change.

### What's new in 0.1.1

- The README and PRIVACY.md now state that the optional upstream rerank endpoint also receives the query and chunk text, and that its API key is stored like the other two keys.
- The manifest names the source repository, and a Simplified Chinese README (`readme/README_zh_Hans.md`) is included.

## Setup

1. Run the sidecar from the `emeans-server/` directory of the source repository and attach it to
   Dify's Docker network, for example `http://emeans-server:8000`. Set `EMEANS_API_KEY`.
2. Run an embedding endpoint reachable from the plugin daemon: an OpenAI-compatible server or
   Text Embeddings Inference (TEI).
3. Install **e-means Diversity Rerank** from its
   [Dify Marketplace listing](https://marketplace.dify.ai/plugin/ogaude/emeans_diversity?utm_source=partner&utm_medium=partner_docs&utm_campaign=model_provider_docs_partner_2026q4&utm_content=ogaude_emeans_diversity_integration_v1_marketplace).
4. In Dify open Settings > Model Provider > **e-means Diversity Rerank**, add a model and fill in
   the fields below (Dify's [model provider guide](https://docs.dify.ai/en/cloud/use-dify/workspace/model-providers?utm_source=partner&utm_medium=partner_docs&utm_campaign=model_provider_docs_partner_2026q4&utm_content=ogaude_emeans_diversity_integration_v1_dify) shows where these settings live):
   - **Sidecar URL** and **Sidecar API key** (the value of `EMEANS_API_KEY`).
   - **Embedding protocol**: OpenAI-compatible (base URL including `/v1`; the plugin appends
     `/embeddings`, and an embedding model name is required) or TEI (bare server URL; the plugin
     appends `/embed`).
   - Optional: embedding API key, query prefix and document prefix (for example `query: ` and
     `passage: ` for e5 models; prefixes only affect what is embedded, never the returned text),
     method (cluster or MMR), lambda, cluster count, fill strategy, timeout, max candidates.
5. Saving the model checks the sidecar `/health` and embeds one test text. The error names the
   failing step (`configuration:`, `sidecar:`, `embedding endpoint:` or, when an upstream reranker
   is configured, `upstream rerank endpoint:`) and never echoes a key.

## Required credentials

- **Sidecar URL** and **Sidecar API key**: your e-means sidecar and the value of `EMEANS_API_KEY`.
- **Embedding endpoint**: an OpenAI-compatible or TEI server URL, with an API key if it needs one.
- Optional: an upstream rerank endpoint and its key.

## Connection requirements

- Dify 1.9.0 or later.
- The sidecar, the embedding endpoint and the optional upstream rerank endpoint must all be
  reachable from the plugin daemon. If Dify's SSRF proxy is active, add their hosts to
  `NO_PROXY` on `plugin_daemon` (see Troubleshooting).

## When it diversifies

The model returns a subset only when Dify asks for fewer results than it passes in.

- With hybrid search plus a rerank model, and Knowledge Retrieval with two or more knowledge bases,
  call the model with `top_n` smaller than the candidates. The sidecar picks the diverse subset.
- Semantic-only search and single-knowledge-base retrieval do not call a rerank step with a
  smaller `top_n`; when `top_n` is empty, 0 or at least the number of candidates, the model only
  orders the chunks by relevance and does not call the sidecar.

## Chaining an upstream reranker

Optionally keep your cross-encoder and add diversity on top. Set **Upstream reranker** to one of:

- **Cohere/Jina-style**: the URL is the base including the API version, for example
  `https://api.jina.ai/v1`; the plugin appends `/rerank` and sends `model`, `query`, `documents`.
  An upstream model name is required; the API key is optional.
- **TEI**: the URL is the bare server, for example `http://tei-rerank:80`; the plugin appends
  `/rerank`.

The upstream reranker scores all chunks of the request. Its scores become the relevance used for
diversifying and the scores Dify receives, so the plugin returns the upstream scores unchanged. If
the upstream call fails or does not score every chunk, the plugin logs a warning and continues with
cosine relevance for that request. Saving the model sends one small test rerank to the upstream.

## Scores

Scores are the raw cosine similarity between the query and each chunk, or the upstream reranker
score when one is chained. They are never rescaled, so a score threshold tuned for a different
model must be retuned. Dify keeps only results with a score at or above the score threshold (0.0 by
default), then re-sorts by score and truncates to `top_n`. Before diversifying, the plugin drops
candidates below the threshold itself, so the `top_n` slots go to chunks Dify would keep.

## When something fails

Retrieval never fails because of this plugin. If the embedding endpoint, the sidecar or the overall
time budget fails:

- With an upstream reranker that already answered, the plugin returns the upstream order with the
  upstream scores, cut to `top_n`.
- Otherwise it returns the chunks in their input order with placeholder scores 1.0, 0.9999,
  0.9998, ... cut to `top_n`. These numbers only carry the order; they are not relevance. A score
  threshold above about 0.99 drops these fallback results.

Every fallback writes a WARNING line naming the failing step and the error class.

## Limits

- **Timeout** applies to each HTTP call (1 to 60 s, default 10). An overall budget of
  min(6 x timeout, 90 s) covers all calls of one request; once spent, later calls are skipped and
  the fallback above is returned. The budget is approximate, not a hard wall-clock limit: each
  call's timeouts are capped by the time left, but they bound each connect and each socket read,
  not the whole call, and DNS lookups are not bounded. A call that starts near the end of the
  budget can overrun it by a few seconds (more if a server sends its reply very slowly).
- **Max candidates** (1 to 1000, default 100): only the first N chunks (in upstream order when
  chained) are embedded and diversified; later chunks are not returned.
- Blank chunks are never embedded and never selected as diverse picks; when everything is
  returned they follow the scored chunks with score 0.0.
- Embeddings are requested in batches of 32.

## Logs

The plugin writes to stderr, which the plugin daemon logs:

```bash
docker logs <plugin_daemon container> 2>&1 | grep "plugin stderr"
```

Look for lines starting `INFO emeans_diversity:` (one summary per call with the number of
chunks, `top_n`, candidates, mode and relevance source, plus the dropped `(index, score)` pairs)
and `WARNING emeans_diversity:` (fallbacks and upstream failures). Logs contain indices, scores,
counts and error class names only, never chunk text, the query or keys.

## Troubleshooting

- If Dify's SSRF proxy is configured for the plugin daemon, requests to private hosts get 403.
  Add the sidecar, embedding and upstream hosts to `NO_PROXY` on the `plugin_daemon` service.
- `sidecar: API key rejected`: use the exact `EMEANS_API_KEY` of the sidecar.
- `embedding endpoint: HTTP 404`: check the protocol and whether the URL needs `/v1` (OpenAI) or
  must be the bare server (TEI).
- `upstream rerank endpoint: ...`: check the protocol, URL convention and key of the upstream.
- Results look like the input order with scores 1.0, 0.9999, ...: a fallback happened; read the
  WARNING line.

## Privacy

Query and chunk text go only to the embedding endpoint you configure, and to the optional upstream
rerank endpoint if you configure one. The sidecar receives only
float32 vectors and scores. No data is sent to the plugin author or any third party. See
`PRIVACY.md`.

## Source and attribution

Source: https://github.com/ogaude/emeans-dify. e-means (c) Meta, MIT.
