# Phase 1 end-to-end evidence

Run on 2026-11-30 against a local Dify, the packaged `emeans_tools` plugin and the CPU sidecar. The
owner approved starting the stack ("start-now") after checking memory (30 GB total, 14 GB available,
no other Dify stack running). Everything below was observed on the running stack. The API key and the
admin password live only in the gitignored `.e2e/secrets.env` and are never printed here.

## Setup

| Item | Value |
|---|---|
| Dify | `langgenius/dify-api:1.20.0`, `langgenius/dify-web:1.20.0`, compose project `emeans-e2e` |
| Plugin daemon | `langgenius/dify-plugin-daemon:0.6.15-local` (DAEMON_VERSION) |
| Embedding | TEI `ghcr.io/huggingface/text-embeddings-inference:cpu-1.10`, model `BAAI/bge-small-en-v1.5` (384 dimensions) |
| Sidecar | image `emeans-server:cpu`, `EMEANS_DEVICE=cpu`, API key required |
| Package | `dist/emeans_tools-0.0.2.difypkg`, 125,236 bytes, sha256 `e49699b02be88d17f184387dda6f95c6c5483d8211d42393a6188eb3925e1ec2` |
| Plugin identifier | `ogaude/emeans_tools:0.0.2@f26c71b4e48cf6a3fd096ed7d1f7f0f97cce054bb38e25dce0c1658b0c10228d` |
| Host ports | nginx 18580, ssl 18543, plugin debug 15004 |
| Install path | local `.difypkg` upload (not remote debugging), via `scripts/e2e/console.py upload-install` |

### Local-testing settings

`FORCE_VERIFYING_SIGNATURE=false` is set in the e2e Dify `docker/.env` for local testing only, so an
unsigned `.difypkg` installs. Production installs should keep signature verification on (self-signing
is a V2 item). The same applies to the other settings in `scripts/e2e/dify_up.sh`: `FILES_URL` and
`INTERNAL_FILES_URL` are needed because Dify 1.20.0 plugins fetch uploads through them.

### Reproduce

```bash
E2E_OWNER_APPROVED=yes bash scripts/e2e/run_phase1.sh   # bash, not zsh
python3 scripts/e2e/run_pipeline.py run <pipeline_id> scripts/e2e/fixtures/general_dups.md
bash scripts/e2e/dify_down.sh
```

The 0.0.1 DSL exports in `scripts/e2e/pipelines/` were re-pointed with `scripts/e2e/repoint_pipeline.py`
(new plugin identifier, `max_chunks` 2000, and `dedup_level` on the parent-child node). Form parameters
(`max_chunks`, `dedup_level`) are written to `tool_configurations`, where Dify keeps form values; the
plan text said `tool_parameters`, which holds only LLM-form inputs such as `chunks`.

## Install

`console.py uninstall ogaude/emeans_tools:` removed the 0.0.1 package left by the spike, then
`upload-install dist/emeans_tools-0.0.2.difypkg` printed `install success`. `list-plugins` shows
`ogaude/emeans_tools:0.0.2@f26c...228d`. The three pipelines imported with status `completed` and no
pending dependency prompt (general, parent-child at child level, parent-child at parent level).

## Success criterion 1

CPU sidecar on Dify's network, no torch, auth on everything except liveness. Commands run from the
Dify `api` container (same network as the plugin daemon) by `scripts/e2e/sidecar_evidence.sh`:

```
GET /livez (no key):    HTTP 200 {"status":"alive"}
GET /health (no key):   HTTP 401 {"error":{"code":"unauthorized","message":"Missing or invalid API key"}}
GET /health (key):      HTTP 200 {"status":"ok","service":"emeans-server","version":"0.1.0","api_version":1,
  "backend":"cpu","gpu":{"enabled":false,"reason":"EMEANS_DEVICE=cpu"},
  "engines":{"faiss":"1.16.0","numpy":"2.5.5","python":"3.12.16","emeans_rocm":null,"torch":null},
  "limits":{"max_vectors":50000,"max_dim":4096,"max_body_bytes":268435456},"auth":{"required":true}}
POST /dedup (no key):   HTTP 401 unauthorized
POST /cluster (no key): HTTP 401 unauthorized
docker exec <sidecar> python -c "import importlib.util as u; print(u.find_spec('torch'))"   ->  None
```

Result: met. `backend` is `cpu`, versions and limits are reported, every endpoint except `/livez`
returns 401 without the key (T-01-37).

## Success criterion 2

Valid and malformed requests to `/dedup` and `/cluster` (6 vectors of dimension 8, base64 float32):

```
POST /dedup NaN row:                HTTP 422 {"error":{"code":"nan_or_inf","message":"row 2 contains NaN or inf","index":2}}
POST /dedup zero row:               HTTP 422 {"error":{"code":"zero_norm","message":"row 2 has zero norm","index":2}}
POST /dedup oversize Content-Length: HTTP 413 {"error":{"code":"body_too_large","message":"request body exceeds max_body_bytes=268435456"}}
POST /dedup valid:                  HTTP 200 kept [0,2,3,4,5], dropped [{"index":1,"kept_index":0,"similarity":1.0}], groups, stats n=6 n_kept=5
POST /cluster valid (k=2):          HTTP 200 k=2, labels [1,1,0,0,0,0], similarities, sizes [4,2], centroids, meta
```

Result: met. The oversize request claimed a 300 MB `Content-Length` and was refused before the body
was read.

## Success criterion 3

The packaged 0.0.2 plugin installed from a local `.difypkg` (`01-plugin-installed.png` shows "e-means Tools
0.0.2, LOCAL PLUGIN"; `02-installed-tools-detail.png` shows both tools). The credential form (URL + API key)
calls the sidecar's `/health` and returns distinct messages. Each case was run through the console API
(`console.py set-tool-credentials`, which prints the tail of Dify's error blob where our sentence sits) and,
where noted, through the browser form. The API key is masked in the form and never appears in any
screenshot; error cases in the browser used a throwaway key text because DNS, timeout and proxy failures
happen before the key is checked.

| Case | URL | Message observed | Screenshot |
|---|---|---|---|
| DNS failure | `http://emeans-dns-missing:8000` | `DNS failure: cannot resolve host 'emeans-dns-missing'. Use the Docker service name of the sidecar (for example http://emeans-server:8000) and attach it to Dify's Docker network.` | `03-cred-dns-failure.png` |
| Wrong key (401) | `http://emeans-server:8000` | `API key rejected by the e-means sidecar (401). Check the API key matches EMEANS_API_KEY.` | `03-cred-wrong-key.png` |
| Proxy 403 | `http://emeans-server:8000` with `proxy_toggle.sh on` | `Proxy blocked the request (403 from the SSRF proxy). Set NO_PROXY=emeans-server for the plugin daemon, or allow private IPs in the SSRF proxy (SSRF_PROXY_ALLOW_PRIVATE_IPS).` | `03-cred-proxy-403.png` |
| Timeout | `http://emeans-e2e-blackhole:8000` (a throwaway container on the network that accepts the connection and never answers) | `Timeout: http://emeans-e2e-blackhole:8000 gave no response within 60 s.` after 60 s | console API only in the 0.0.2 run; browser toast captured on 0.0.3: `fixes/02-timeout-toast.png` |
| Unroutable address | `http://10.255.255.1:8000` | `Connection failed: cannot reach http://10.255.255.1:8000. Check the sidecar is running, the port is right and it is on Dify's Docker network.` (fails immediately, so it is not a timeout case on this network) | none |
| Correct URL + key | `http://emeans-server:8000` | saved (HTTP 200) | `04-cred-saved.png` |

Proxy sequence: `scripts/e2e/proxy_toggle.sh on` recreated only `plugin_daemon` with
`HTTP_PROXY`/`HTTPS_PROXY=http://ssrf_proxy:3128` (override file `.e2e/proxy.override.yaml`), the check
returned the 403 message above, then `proxy_toggle.sh off` removed the override and recreated
`plugin_daemon` (`docker exec ... env | grep PROXY` printed nothing). After that the correct URL + key saved
with HTTP 200 (authorization `saved-after-proxy-off`, and again through the browser form for
`04-cred-saved.png`, which lists 3 authorizations).

Result: met. All four required messages are distinct and name the fix. Browser rendering: Dify shows the whole
`PluginInvokeError` traceback in the toast and our sentence is its last lines, as the spike found. The toast is
tall (the screenshots were taken with an enlarged viewport so the sentence is visible).

## Success criterion 4

All runs used the published pipeline API (`scripts/e2e/run_pipeline.py run`), `e-means Dedup` node with the
TEI embedding model, threshold 0.95, `max_chunks` 2000. Segment counts come from the dataset documents API
and were checked in the dataset UI (screenshots).

| Run | Fixture and settings | e-means output | Indexed segments |
|---|---|---|---|
| General pipeline | `general_dups.md`, delimiter `\n\n`, max length 400 | `dropped 6 of 29 chunks at 0.95 (3 exact, 3 semantic)`, `n_kept` 23 | 23 (`05-general-segments.png`) |
| Parent-child, parent level | `parent_child_dups.md`, paragraph parents, child delimiter `\n`, child length 256 | `dropped 20 of 36 parents at 0.95 (10 exact, 10 semantic)`, `parent_mode` kept | 16 (`08-parent-child-parent-level.png`) |
| Parent-child, child level | same fixture | `dropped 97 of 113 children at 0.95 (10 exact, 87 semantic); 20 parents removed (no children left)` | 16 (`07-parent-child-child-level.png`) |
| General pipeline, large document | `large_doc.md` (417,383 bytes of chunk text, 1216 chunks), same settings | `dropped 910 of 1216 chunks at 0.95 (15 exact, 895 semantic)`, `n_kept` 306 | 306 (`06-large-doc-segments.png`) |

> **Correction (2026-11-30, after investigation).** The 910 drops in the large-document row are not a
> meaningful dedup result. This run sent a real `"\n\n"` delimiter, and Dify's General Chunker (0.0.7 as
> installed, and the same code in 0.0.16) re-splits every paragraph longer than the max length on spaces and
> re-joins the pieces with an empty string, so the 1216 chunks came out spaceless (3 spaces in total). The
> BERT tokenizer of `bge-small-en-v1.5` maps words longer than 100 characters to `[UNK]`: 810 chunks tokenise
> to exactly `[CLS][UNK][SEP]` and 88 to `[CLS][UNK].[SEP]`, leaving only 316 distinct embeddings, hence 306
> kept and 910 dropped. The tool behaved correctly given identical embeddings. Not chunk overlap (0 in both
> runs). The original observation above is kept as recorded. Upstream: issue
> langgenius/dify-official-plugins#4381 and fix PR #4382 (open).

Each report entry has `index`, `kept_index`, `similarity`, `reason` (`exact` or `semantic`) and a preview; the
child-level entries also carry `parent_index`. Example (general run): index 9 dropped as `exact` of kept
index 1 (similarity 1.0); index 17 `exact` (differs only by case, similarity 1.0); index 6 `semantic` of kept
index 3 (similarity 0.988). Result: met; the output keeps the input structure (a list of strings for the
general tool, `parent_mode` plus `parent_child_chunks` for the parent-child tool) and the Knowledge Base node
indexed exactly `n_kept` segments in every run, including the document above 200 KB. The two parent-child
levels end at the same 16 parents on this fixture because every duplicated parent consists only of
duplicated children.

The pipeline-editor panel (`09-pipeline-general.png`) shows the general pipeline with the e-means node. The
editor's "Test Run" button was not exercised; runs went through the published-run API.

## Success criterion 5

Test suites (run on the host, CPU only):

```
plugins/emeans_tools:  uv run pytest -q   104 passed, 3 deselected (marker live: need a running sidecar)
emeans-server:         uv run pytest -q    63 passed
```

Embedding batches: `emeans_tools_lib/batching.py` sizes each batch as
`min(32, floor(1_500_000 / (dim * 23)))` using a conservative 23 bytes per float, and the tool refuses
documents above `max_chunks` before embedding anything. Largest batch observed on the real invoke path
(EMBED_INVOKE_BYTES, measured in the spike with the same TEI model): 32 texts, dimension 384,
163,653 JSON bytes (13.3 bytes per float). The estimate for that batch is 32 x 384 x 23 = 282,624 bytes.
Against the daemon's 5,242,880 byte message cap that is 3.1 % measured and 5.4 % by estimate. At the
maximum supported dimension (4096) the formula gives 15 texts per batch, an estimate of 1.41 MB, still
under the cap. Result: met.

## Review fixes (0.0.3), 2026-11-30

Re-run on the same local stack after the Phase 1 code-review fixes WR-01 to WR-06
(recorded in the private planning notes): sidecar image `emeans-server:cpu` rebuilt,
`ogaude/emeans_tools` 0.0.2 uninstalled and `dist/emeans_tools-0.0.3.difypkg` (sha256 `1042c6cd...4737`)
installed through `console.py`, identifier `ogaude/emeans_tools:0.0.3@8b44...a6b0`. Screenshots are headless
Chromium over CDP; the API key is masked by the form (password field) or absent in every one.

| Screenshot | What it shows |
|---|---|
| `fixes/01-installed-0.0.3.png` | Tool Plugin list and the plugin detail panel: e-means Tools `0.0.3`, author `ogaude / emeans_tools`, "2 ACTIONS INCLUDED" (e-means Dedup, e-means Dedup (parent-child)). |
| `fixes/02-timeout-toast.png` | Credential form with URL `http://emeans-e2e-blackhole:8000` (throwaway container that accepts the connection and never answers; removed afterwards). After the 60 s wait the red toast ends with `Timeout: http://emeans-e2e-blackhole:8000 gave no response within 60 s.`; the traceback paths in it show `emeans_tools-0.0.3`. |
| `fixes/03-key-trailing-space-ok.png` | WR-04: the real key pasted with two trailing spaces (masked in the form) was accepted; the Authorizations list went from 3 to 4 and shows the new `trailing-space-ok` entry, no error toast. |
| `fixes/04-key-non-ascii-rejected.png` | WR-04: a throwaway key containing a non-ASCII character is rejected with `API key is invalid: it must be printable ASCII. Use the exact value of EMEANS_API_KEY on the sidecar.`; no part of the key is echoed (the field is masked). |

`05-pipeline-run-0.0.3.png` (optional) was not captured: the three imported pipelines reference the 0.0.2
plugin identifier and would need re-pointing first.

`bash scripts/e2e/sidecar_evidence.sh`, live against the rebuilt sidecar (WR-05: key passed over stdin into
a mode-600 header file; the output contained zero occurrences of the key):

```
GET /livez (no key):    HTTP 200
GET /health (no key):   HTTP 401 unauthorized
GET /health (key):      HTTP 200 backend "cpu", torch null
POST /dedup, /cluster (no key): HTTP 401
torch spec in the sidecar image: None
POST /dedup NaN row:    HTTP 422 nan_or_inf (row 2)
POST /dedup zero row:   HTTP 422 zero_norm (row 2)
POST /dedup oversize Content-Length: HTTP 413 body_too_large
POST /dedup valid:      HTTP 200 (row 1 dropped as duplicate of row 0)
POST /cluster valid k=2: HTTP 200 (labels [1,1,0,0,0,0])
```

The credential list on the stack also holds the leftover entries `saved-after-proxy-off` and `final-ui` from
the earlier run; the `trailing-space-ok` entry was created by this run.

## Gaps

- ~~The Timeout toast could not be screenshotted~~ Closed on 2026-11-30: the toast was captured in the
  browser on 0.0.3, see `fixes/02-timeout-toast.png` in the "Review fixes (0.0.3)" section.
- Dify renders credential errors as a full traceback toast (also found in the spike). The readable sentence
  is at its end. The plugin's messages are unchanged; the README troubleshooting should point to it.
- Not exercised: the editor's "Test Run" button, and a proxy 403 caused by a real SSRF proxy deployment other
  than the temporary daemon routing used here.

## Sign-off

Owner review of the Phase 1 end-to-end evidence: approved, 2026-11-30. No new issues reported.
