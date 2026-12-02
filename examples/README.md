# Examples

## dedup_knowledge_base.py

Finds duplicate chunks across a whole Dify knowledge base and, after you review the result,
disables them. The pipeline tools of the plugins only see one document at a time; this script
compares every chunk of every document against all the others.

It never deletes anything. The default run is a dry run that only writes a report. Applying is a
second, explicit command that takes that reviewed report as its only input and disables the listed
chunks, which you can enable again at any time.

### Requirements

- A Dify **Dataset API key** for the knowledge base (Knowledge > API access) and the API base
  URL ending in `/v1`.
- An embedding endpoint serving **the knowledge base's own embedding model**, either an
  OpenAI-compatible `/embeddings` endpoint or a Hugging Face TEI `/embed` endpoint. Use the same
  model the knowledge base was indexed with. A different embedder produces different vectors and
  therefore wrong similarities, so duplicates will be missed or wrongly flagged.
- A running emeans-dify sidecar (`emeans-server/`) and its API key if it requires one.
- [uv](https://docs.astral.sh/uv/). The script carries its own dependency list (PEP 723), so there
  is nothing to install: `uv run examples/dedup_knowledge_base.py ...`.

### Dry run

```bash
export DIFY_API_URL=https://dify.example.com/v1
export DIFY_DATASET_API_KEY=dataset-xxxxxxxx
export EMBED_PROTOCOL=openai
export EMBED_URL=http://embedder.internal:8080/v1
export EMBED_MODEL=text-embedding-3-small
export EMBED_API_KEY=sk-xxxxxxxx
export EMEANS_URL=http://localhost:8000
export EMEANS_API_KEY=xxxxxxxx

uv run examples/dedup_knowledge_base.py --dataset-id 11111111-2222-3333-4444-555555555555
```

The script prints a summary and writes `dedup-report-<dataset_id>.json`. Nothing in Dify changes.

### Reading the report

`dropped` lists the chunks that would be disabled, each with the document and chunk that is kept,
the similarity, a `reason` and an 80 character preview of both texts.

- The **oldest copy is kept**. Documents are ordered by creation time and chunks by position, so
  later uploads are the ones reported.
- `reason: "identical_text"` means the text is the same after collapsing whitespace (similarity 1.0,
  no embedding call needed for the later copy). `reason: "cosine"` comes from the sidecar.
- `counts` shows documents seen, chunks compared and chunks skipped. Chunks that are already
  disabled, chunks or documents whose indexing is not completed, archived or disabled documents,
  and chunks with no text (`skipped_empty`) are skipped and counted, never compared.
- `method` is the requested `--method`; `sidecar.method_used` is the method the sidecar ran and
  `sidecar.fallback_reason` says why they differ (for example `hybrid` on a small knowledge base
  runs `exact` with `probe_covers_all_clusters`).
- Parent-child knowledge bases: only the listed parent chunks are compared. Child chunks are never
  touched. The document forms seen are recorded in `doc_forms`.

Edit the file if you disagree with an entry: remove it from `dropped`.

### Apply

```bash
uv run examples/dedup_knowledge_base.py --dataset-id 11111111-2222-3333-4444-555555555555 \
  --apply --from-report dedup-report-11111111-2222-3333-4444-555555555555.json
```

Apply never recomputes. It disables exactly the chunks in the report by posting
`{"segment": {"enabled": false}}` to
`/datasets/{dataset}/documents/{document}/segments/{segment}`, and prints
`disabled N of M segments`. It refuses (exit code 4, before any request) a report for another
dataset, a report with a version other than 1, ids that are not UUIDs, a chunk listed twice, an
entry whose `kept_segment_id` or `kept_document_id` is missing or not a UUID, an entry whose
`kept_segment_id` is the same as its `segment_id`, or an entry whose `kept_segment_id` is a chunk
the same report disables (a kept copy must survive). Before the first disable it then reads the
knowledge base and refuses, also with exit code 4 and nothing disabled, when a kept chunk is gone,
disabled or not completed, or its document is gone, disabled, archived or not indexed. This covers
the usual clean-up between the dry run and the apply (deleting the older document, which holds
the kept copies); run a new dry run after such a change. The
dry run collects a document or chunk once even if the Dataset API returns it again on the next
page while the knowledge base changes. It never writes chains: when a chunk is an identical copy
of a chunk that is itself a near duplicate, its entry names the final kept chunk and lists the
intermediate chunk in `via_segment_ids`.

To undo, send the same request with `{"segment": {"enabled": true}}`, or enable the chunk in the
Dify console. The script disables, never deletes.

### Flags and environment variables

| Flag | Environment variable | Default | Meaning |
|---|---|---|---|
| `--dify-api-url` | `DIFY_API_URL` | | Dify API base, ending in `/v1` |
| `--dataset-id` | | required | UUID of the knowledge base |
| `--dataset-api-key-file` | `DIFY_DATASET_API_KEY` | | path of a file holding the key, or the key in the variable (the file wins) |
| `--embed-protocol` | `EMBED_PROTOCOL` | | `openai` or `tei` (dry run) |
| `--embed-url` | `EMBED_URL` | | embedding endpoint base URL |
| `--embed-model` | `EMBED_MODEL` | | model name, required for `openai` |
| | `EMBED_API_KEY` | none | bearer key for the embedding endpoint |
| `--sidecar-url` | `EMEANS_URL` | | emeans sidecar base URL |
| | `EMEANS_API_KEY` | none | bearer key for the sidecar |
| `--threshold` | | `0.95` | cosine similarity at or above which a chunk is a duplicate |
| `--method` | | `exact` | `exact` or `hybrid` (sidecar dedup method) |
| `--report` | | `dedup-report-<dataset_id>.json` | report path |
| `--overwrite` | | off | replace an existing report; without it the dry run refuses (exit 2) so review edits are never lost |
| `--timeout` | | `60` | per request timeout in seconds |
| `--apply` | | off | disable the chunks of `--from-report` |
| `--from-report` | | | reviewed report, required with `--apply` |
| `--sleep` | | `1.0` | retry backoff base in seconds for every Dify, embedding and sidecar call (429 and 5xx, 3 retries) |

URLs must be `http://` or `https://` without credentials. Keys are only read from the environment
or a key file and are never written to the report, stdout or error messages; errors name the
origin of the failing service only.

### Limits and exit codes

The script reads the sidecar's `/health` limits before embedding. When the knowledge base has more
comparable chunks than the sidecar accepts it stops without a partial run:

```text
error: knowledge base has 120000 comparable segments, sidecar EMEANS_MAX_VECTORS is 50000; raise it on the sidecar or split the job yourself
```

The dimension (`max_dim`) and the request size (`max_body_bytes`, base64 vectors plus the JSON
envelope) are checked after the first embedding batch of 32 chunks, before the rest of the
knowledge base is embedded.

| Code | Meaning |
|---|---|
| 0 | ok |
| 2 | usage, configuration or HTTP error |
| 3 | above the sidecar limits (`max_vectors`, `max_dim`, `max_body_bytes`) |
| 4 | report refused (apply) |

### Tests

```bash
cd examples && uv sync && uv run pytest -q
```

The tests mock the Dataset API, the embedding endpoints and the sidecar with `httpx.MockTransport`.
