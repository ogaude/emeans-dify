# e-means Tools

Five tools for Dify, backed by your own e-means sidecar and the workspace models you already
use. Nothing leaves your infrastructure.

- **e-means Dedup** and **e-means Dedup (parent-child)**: drop duplicate chunks in a knowledge
  pipeline.
- **e-means Cluster** and **e-means Cluster (parent-child)**: group chunks by topic, reorder or
  keep representatives.
- **e-means Diversify**: keep retrieval results that cover different topics in a chatflow.

### What's new in 0.1.6

- The manifest now lists a support contact.
- The `dify_plugin` requirement is written as `>=0.11.1,<0.12` and `httpx` as `>=0.28.1,<1`, so the Marketplace validator can read the version range. No behaviour change.

### What's new in 0.1.5

- Every tool and the credential check now close their sidecar connection when they finish, instead of leaving it to garbage collection.
- e-means Diversify checks the indices the sidecar returns (in range, no duplicates, one score each) and fails with "Sidecar error: /diversify returned an invalid selection" instead of a generic error.
- The manifest names the source repository, and a Simplified Chinese README (`readme/README_zh_Hans.md`) is included.

### What's new in 0.1.4

- Both cluster tools gain an optional `unused_threshold` (cluster revival threshold, 0 to below 1, default 0.1). 0 turns e-means cluster revival off. The value is sent to the sidecar and echoed in the cluster report; it requires a sidecar that supports `unused_threshold`.
- The cluster report now includes `trained` (boolean). It is false when k is at least the number of unique chunks: the sidecar skips e-means and puts each chunk in its own cluster (engine "none"), and the summary then ends with "k >= distinct chunk count (N): one per cluster, no clustering" ("parent" for the parent-child tool). N counts distinct chunks: exact duplicates are not sent to the sidecar and share their original's cluster, so this can happen with k below the total chunk count. Older sidecars omit the field and the report shows true. It is also false for `full_doc` input and when there are fewer than two distinct non-blank chunks, since nothing is sent to the sidecar.

### What's new in 0.1.3

- The dedup report now includes `auto_reason` (for example `cpu_backend`) when the sidecar resolved `method: auto` to exact, so the report explains why `method` differs from `method_requested`. It needs a sidecar that sends the field; older sidecars simply omit it.

### What's new in 0.1.2

- The no-space chunk warning no longer fires on Chinese or Japanese text, long URLs, base64
  strings or hex hashes; it now targets run-together ASCII words only.

### What's new in 0.1.1

- Dedup warns (report `warnings` and the summary) when chunks have no whitespace or many distinct
  texts share an identical embedding, a symptom of the Dify General Chunker removing spaces.

### What's new in 0.1.0

- New tools: e-means Cluster, e-means Cluster (parent-child) and e-means Diversify.
- Dedup gains a `method` parameter (auto, exact, hybrid) and reports the method that ran.
- The plugin requests the workspace rerank permission, used only by the optional rerank step of
  e-means Diversify.

## Setup

1. Run the sidecar from the `emeans-server/` directory of the source repository (see its
   README). On the same Docker host as Dify, attach it to Dify's network so it is reachable at
   `http://emeans-server:8000`. Set `EMEANS_API_KEY` to a secret of your choice.
2. In Dify, open Plugins, install this plugin, then open its credentials and set:
   - **Sidecar URL**: for example `http://emeans-server:8000`
   - **API key**: the value of `EMEANS_API_KEY`
3. Saving the credentials calls the sidecar's authenticated `/health` endpoint. A wrong key or an
   unreachable sidecar is reported without echoing the key.

## Troubleshooting credentials

Saving the credentials shows one of these messages. The first words tell you the category.

| Message starts with | Meaning and fix |
|---|---|
| `Invalid sidecar URL` | Use `http://` or `https://`, a host, and no `user:password@`, `?query` or `#fragment`. |
| `DNS failure` | The host name does not resolve from the plugin daemon. Use the Docker service name of the sidecar (for example `http://emeans-server:8000`) and attach the sidecar to Dify's Docker network. |
| `Connection failed` | The host resolves but nothing answers: check the sidecar is running, the port, and the shared Docker network. |
| `API key rejected` | The key differs from `EMEANS_API_KEY` on the sidecar. |
| `Proxy blocked` | Dify's SSRF proxy answered 403. Set `NO_PROXY=emeans-server` on `plugin_daemon`, or allow private IPs in the SSRF proxy. See the proxy note in `emeans-server/README.md` of the source repository. |
| `Timeout` | Connect timeout is 5 s, response timeout 60 s. A connect timeout points at a wrong address or a firewall; a response timeout at an overloaded sidecar. |
| `Redirect refused` | Redirects are never followed. Enter the final URL of the sidecar. |
| `Sidecar error` | The sidecar (or something at that URL) returned an HTTP error, or the host is not an e-means sidecar (`did not answer like an e-means sidecar`). |

The sidecar URL is set by the workspace admin and may point at private addresses by design.

## Usage

Add one of the two tools after a chunker in a knowledge pipeline and pick your embedding model.
Each tool returns the same structure it received, so it sits between the chunker and the
Knowledge Base node.

| Tool | Input (wire the chunker `result` here) | Output `result` type |
|---|---|---|
| **e-means Dedup** | `chunks`: General Chunker output (list of strings) | General Structure |
| **e-means Dedup (parent-child)** | `parent_child_chunks`: Parent-child Chunker output | Parent-Child Structure |

Dify's Knowledge Base node only offers variables that declare one of these structures, which is
why there are two tools instead of one.

### Parameters

| Parameter | Tools | Default | Meaning |
|---|---|---|---|
| Embedding model | both | none | Workspace text-embedding model; chunks are embedded as documents. |
| Similarity threshold | both | 0.95 | Cosine similarity at or above which a chunk is a duplicate. Depends on the embedding model. |
| Maximum chunks | both | 2000 (1 to 5000) | A document with more chunks fails before any embedding. |
| Method | both | auto | `auto` always uses exact search, on CPU and GPU sidecars alike. Choose `hybrid` to force e-means blocking. `exact` always compares exactly. `hybrid` uses blocking unless the input is small enough that the probe covers every cluster (about 850 distinct chunks or fewer at the sidecar defaults); then the sidecar runs exact and the report gives `fallback_reason: probe_covers_all_clusters`. Blocking only pays off on large inputs, may keep a near-duplicate that exact would drop (and then keep a different representative), but every dropped chunk is a verified duplicate of a kept chunk. |
| Dedup level | parent-child | parent | `parent` drops duplicate parents with their children. `child` compares children across all parents and drops a parent left without children. |

### Behaviour

- Exact duplicates (ignoring case, Unicode form and whitespace) are removed first, without
  embedding.
- Blank or whitespace-only chunks are kept untouched, not embedded and not counted as duplicates.
- Kept chunk text is returned unchanged. Dedup runs per document (one tool run, one chunk list);
  duplicates across documents are not detected.
- Errors fail the run (embedding failures, unreachable sidecar, oversized documents); nothing is
  silently skipped.
- Very long parents are compared on what the embedding model sees (for example the first 512
  tokens with TEI); use the child level for long parents.
- With `full_doc` parent mode there is a single parent; use the child level.
- Embedding calls are batched by size so they stay well below the plugin daemon's message limit,
  and a document that would take longer than the plugin time limit fails early with an estimate.

### Outputs

`result` (deduplicated structure), `report` and a one-line summary such as
`dropped 7 of 120 chunks at 0.95 (3 exact, 4 semantic); 2 blank chunks kept untouched; method exact`.

`report` fields: `threshold`, `level`, `n_input`, `n_kept`, `n_dropped`, `n_exact`, `n_semantic`,
`n_blank`, `method` (the method the sidecar actually used, `none` when no sidecar call was needed), `method_requested`, `fallback_reason` (only when the sidecar fell back), `auto_reason` (only when `method` was `auto` and the sidecar chose exact for a stated reason; `cpu_backend` means the sidecar runs with EMEANS_DEVICE=cpu; `hybrid_not_faster` means the sidecar runs with EMEANS_DEVICE=auto (GPU allowed, whether or not one is present), where auto is exact too because hybrid is not faster; request `hybrid` explicitly to force hybrid), `dropped` (each: `index`, `kept_index`, `similarity`, `reason` exact or semantic, an
80-character `preview`, and `parent_index` at child level), `dropped_parents` (parent-child only,
reason `duplicate_parent` or `no_children_left`) and `truncated`. `dropped` is capped at 200
entries; `truncated` counts the entries left out, the summary counts are always complete.

### Data-quality warnings

Both dedup tools add a `warnings` list to `report` (absent when there is nothing to warn about)
and append `; warning: ...` to the summary. Warnings are advisory: they never change which
chunks are dropped.

Each warning has `code`, `count`, `share` (0 to 1) and `message`. A warning fires when at least
3 chunks are affected and either they are at least 10% of the relevant chunks or there are at
least 20 of them.

| Code | What is counted | Share of |
|---|---|---|
| `spaceless_chunks` | chunks longer than 100 characters with no whitespace, at least 95% ASCII letters and no `://` (CJK prose, URLs, base64 and hex hashes are not counted) | non-blank chunks |
| `identical_embeddings` | distinct texts (after the exact pre-pass) whose embedding is byte-identical to an earlier text's | embedded texts |

Likely cause: the Dify General Chunker (`langgenius/general_chunker`, still present in 0.0.16)
re-splits a paragraph longer than the max chunk length on spaces and joins the pieces back with
an empty separator, which produces chunks without spaces. BERT-style tokenisers turn any word
over 100 characters into an unknown token, so many such chunks get the same embedding and
dedup then drops them as duplicates. Workaround: keep paragraphs at or below the max chunk
length, or choose a delimiter and max length so that the re-split never happens. A
`identical_embeddings` warning without `spaceless_chunks` points at some other input the
embedding model cannot tell apart.

The embedding model must suit the language of the knowledge base. An English-only model such as
bge-small-en collapses Chinese or Japanese text into near-identical vectors, and dedup then drops
those chunks as duplicates. Use a multilingual embedding model for non-English knowledge bases.

## Cluster

Two more tools group one document's chunks by topic with e-means clustering, using your
workspace embedding model and your sidecar. Like the dedup tools they sit between the chunker and
the Knowledge Base node and return the same structure they received.

| Tool | Input | Output `result` type |
|---|---|---|
| **e-means Cluster** | `chunks`: General Chunker output | General Structure |
| **e-means Cluster (parent-child)** | `parent_child_chunks`: Parent-child Chunker output | Parent-Child Structure |

### Cluster parameters

| Parameter | Default | Meaning |
|---|---|---|
| Embedding model | none | Workspace text-embedding model; chunks are embedded as documents. |
| Mode | reorder | `reorder` keeps every chunk and returns them cluster by cluster. `representatives` keeps only each cluster's representative chunk(s). |
| Representative choice | closest | `closest` keeps the one chunk nearest the cluster centre; `top_r` keeps the `r` nearest. Only used in representatives mode. |
| Representatives per cluster (r) | 3 (1 to 50) | Used by `top_r`; clusters smaller than `r` keep all members. |
| Target cluster size | 10 (2 to 500) | Average chunks per cluster; the number of clusters is the distinct non-blank chunk count divided by this, rounded up (at least 1, at most the chunk count). |
| Number of clusters (k) | empty | Optional; fixes the number of clusters and overrides the target cluster size (exactly one of the two is sent to the sidecar). |
| Cluster revival threshold | 0.1 (0 to 0.99) | e-means `unused_threshold`: e-means revives clusters that end up nearly empty; `0` turns revival off. |
| Maximum chunks | 2000 (1 to 5000) | A document with more chunks fails before any embedding. |

### Cluster behaviour

- Reorder: clusters are numbered by first appearance in the document, chunks inside a cluster
  keep their original order. Representatives: the surviving chunks stay in document order.
- Blank or whitespace-only chunks are not embedded or clustered. They get label `-1`; reorder
  places them after all clusters, representatives always keeps them.
- Exact duplicates (ignoring case, Unicode form and whitespace) are embedded once and share a
  label.
- Clustering runs per document (one tool run, one chunk list). Labels are extra outputs and are
  never written into chunk text or metadata.
- The parent-child tool clusters at parent level (on `parent_content`) and moves or drops whole
  parent-child entries; children are untouched. Very long parents are compared on what the
  embedding model sees. With `full_doc` parent mode there is one parent and nothing to cluster.

### Cluster outputs

`result`, `labels` (cluster label per output chunk, aligned to the output order), `cluster_sizes`
(input chunks per cluster), `clusters` and a one-line summary such as
`120 chunks -> 12 clusters (reorder)`.

`clusters` fields: `mode`, `order` (`cluster` or `document`), `k_requested`,
`target_cluster_size`, `unused_threshold`, `trained` (false when no e-means clustering ran: k >= unique chunks, `full_doc`, or fewer than two distinct chunks), `k_used` (non-empty clusters), `n_input`, `n_output`, `n_blank`,
`clusters` (each: `label`, `size`, `members` as original indices capped at 50 with
`members_truncated`, `representative_index`, an 80-character `preview`, plus
`representative_indices` for `top_r`), `clusters_truncated`, `dropped` (representatives mode;
each: `index`, `cluster`, `representative_index`, `preview`) and `truncated`. Cluster entries and
`dropped` are capped at 200 each; the flat `labels` and `cluster_sizes` outputs are always
complete.

### Troubleshooting credential errors in the UI

When saving credentials fails, Dify shows the whole error with a Python traceback. The readable
sentence (for example `API key rejected by the e-means sidecar (401)`) is the last line of that
message.

## Diversify

**e-means Diversify** goes in a chatflow: Knowledge Retrieval -> e-means Diversify -> LLM context.
It keeps up to `top_n` results that cover different topics and returns them in the Knowledge
Retrieval result shape (every key of each item is preserved), sorted by relevance, highest first.
Dify's rerank slot re-sorting does not apply to this tool; its output order is final.

| Parameter | Default | Meaning |
|---|---|---|
| Retrieval results | none | The `result` output of Knowledge Retrieval. |
| Query | none | The user query, for example `sys.query`. Embedded as a query. |
| Embedding model | none | Workspace text-embedding model. |
| Rerank model (optional) | none | Workspace rerank model; when set, it reranks first. |
| Top N | 5 (0 to 100) | Results to keep. 0 returns all, sorted by relevance. |
| Method | cluster | `cluster` keeps the most relevant result of each e-means cluster; `mmr` is greedy maximal marginal relevance. |
| MMR lambda | 0.5 | MMR only: relevance versus redundancy on normalised relevance. |
| Clusters | top N | Cluster count for the cluster method. |

Score rules: with a rerank model, its scores are the relevance. Without one, the incoming
retrieval scores are used when every document has one; otherwise cosine(query, document) is
used for all of them (the report then has `partial_scores: true` if only some had a score).
`metadata.score` of each output item is the relevance actually used, the previous score is kept
as `metadata.original_score` when it differs, and the report's `score_source` is `rerank`,
`retrieval` or `cosine`. Scores from different sources are never mixed.

Empty input returns an empty list without any embedding or sidecar call. Embedding, rerank and
sidecar errors fail the node; use Dify's per-node error handling if you want a fallback. Items
without `content` or `summary` text are skipped and listed in the report. At most 2000
retrieval results per run.

## Required credentials

A reachable e-means sidecar URL and its API key. The plugin needs permission to invoke
text-embedding models in your workspace, and rerank models for the optional Diversify rerank
step.

## Connection requirements

- Dify 1.9.0 or later.
- The sidecar must be reachable from the plugin daemon (same Docker network, or a URL the daemon
  can resolve). If Dify's SSRF proxy is active, add the sidecar host to `NO_PROXY` on
  `plugin_daemon`.
- The sidecar URL uses `http://` or `https://`; redirects are never followed.

## Privacy

The plugin collects no data. Chunk text goes only to the embedding model you select in your own
Dify workspace; the sidecar you run receives only float32 vectors (plus relevance scores for Diversify). Nothing is sent to the plugin
author. See `PRIVACY.md`.

## Source

https://github.com/ogaude/emeans-dify

e-means (c) Meta, MIT.
