#!/usr/bin/env bash
# Repeatable Phase 3 E2E driver for the diversity rerank model: start the stack with the CPU
# sidecar, install emeans_diversity (and emeans_tools for the indexing pipelines), register rerank
# model variants, index two knowledge bases, and build a two-knowledge-base chatflow whose
# Knowledge Retrieval reranks with the diversity model. CPU only, local testing only.
#
# Owner-gated: refuses unless E2E_OWNER_APPROVED=yes, E2E_DEDUP_EVIDENCE is link|recapture and
# E2E_RERANK is yes|no (starts the TEI reranker for the chain variant when yes).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"

if [ "${E2E_OWNER_APPROVED:-}" != "yes" ]; then
  echo "refusing to run: set E2E_OWNER_APPROVED=yes after the owner approved the stack" >&2
  exit 2
fi
case "${E2E_DEDUP_EVIDENCE:-}" in
  link | recapture) ;;
  *) echo "refusing to run: set E2E_DEDUP_EVIDENCE=link|recapture" >&2; exit 2 ;;
esac
case "${E2E_RERANK:-}" in
  yes | no) ;;
  *) echo "refusing to run: set E2E_RERANK=yes|no" >&2; exit 2 ;;
esac

# An array, so a checkout path with spaces survives expansion.
CONSOLE=(python3 "$HERE/console.py")
# Output of a console command, empty when it fails. Matching on captured text instead of piping into
# `grep -q` avoids a SIGPIPE false negative under pipefail when grep exits early.
console_out() { "${CONSOLE[@]}" "$@" || true; }
PIPES="$HERE/pipelines"
FIX="$HERE/fixtures"
PROVIDER="ogaude/emeans_diversity/emeans_diversity"
SIDECAR_URL="http://emeans-server:8000"
# E2E_P3_TAG (e.g. " rerun") is appended to the names of everything the driver creates and the ids go to
# phase3${TAG}.env, so a re-run against a live stack leaves earlier evidence knowledge bases and apps alone.
TAG="${E2E_P3_TAG:-}"
STATE_FILE="$E2E_STATE/phase3$(printf '%s' "$TAG" | tr -d ' ').env"

version_of() { sed -n 's/^version:[[:space:]]*//p' "$E2E_ROOT/plugins/$1/manifest.yaml" | head -n1 | tr -d "\"' "; }
DIV_PKG="$E2E_ROOT/dist/emeans_diversity-$(version_of emeans_diversity).difypkg"
TOOLS_PKG="$E2E_ROOT/dist/emeans_tools-$(version_of emeans_tools).difypkg"

bash "$E2E_ROOT/scripts/package_plugin.sh" emeans_diversity
bash "$E2E_ROOT/scripts/package_plugin.sh" emeans_tools
sha256sum "$DIV_PKG" "$TOOLS_PKG"

bash "$HERE/dify_up.sh"
if [ "$E2E_RERANK" = "yes" ]; then
  docker compose -p emeans-e2e-tei --profile rerank -f "$HERE/compose.tei.yaml" up -d tei-rerank
fi

grep -q finished <<<"$(console_out status)" || "${CONSOLE[@]}" setup
"${CONSOLE[@]}" login

if [ "$E2E_RERANK" = "yes" ]; then
  # The reranker needs a while to load; the chain variant validates against it.
  for _ in $(seq 1 60); do
    docker exec emeans-e2e-api-1 python3 -c \
      "import urllib.request as u; u.urlopen('http://tei-rerank:80/health', timeout=3)" \
      >/dev/null 2>&1 && break
    sleep 5
  done
fi

# emeans_tools is needed by the indexing pipelines only.
if ! grep -q '^ogaude/emeans_tools ' <<<"$(console_out list-plugins)"; then
  "${CONSOLE[@]}" upload-install "$TOOLS_PKG"
fi
"${CONSOLE[@]}" set-tool-credentials ogaude/emeans_tools/emeans --url "$SIDECAR_URL" --name e2e || true

# Install the fresh build. An already installed emeans_diversity of the same version is kept
# (uninstalling it would drop the registered model variants); E2E_REINSTALL=yes forces a replacement.
DIV_VER="$(version_of emeans_diversity)"
if [ "${E2E_REINSTALL:-}" = "yes" ] || ! grep -q "^ogaude/emeans_diversity ogaude/emeans_diversity:$DIV_VER@" <<<"$(console_out list-plugins)"; then
  "${CONSOLE[@]}" uninstall ogaude/emeans_diversity: || true
  "${CONSOLE[@]}" upload-install "$DIV_PKG"
else
  echo "emeans_diversity $DIV_VER already installed, keeping it"
fi
grep '^ogaude/emeans_diversity ' <<<"$(console_out list-plugins)" \
  || { echo "emeans_diversity not installed" >&2; exit 1; }

# Rerank model variants. The sidecar key is read from EMEANS_API_KEY (env.sh), never from argv.
TEI_EMB='"embedding_protocol":"tei","embedding_url":"http://tei:80"'
reg() { # model creds-json
  echo "== $1"
  "${CONSOLE[@]}" set-model-credentials "$PROVIDER" --model "$1" --type rerank --name "$1" --creds-json "$2"
}
reg div-cluster-tei "{\"sidecar_url\":\"$SIDECAR_URL\",$TEI_EMB,\"method\":\"cluster\"}"
reg div-mmr-tei "{\"sidecar_url\":\"$SIDECAR_URL\",$TEI_EMB,\"method\":\"mmr\",\"lambda\":\"0.5\"}"
reg div-cluster-oai "{\"sidecar_url\":\"$SIDECAR_URL\",\"embedding_protocol\":\"openai\",\"embedding_url\":\"http://tei:80/v1\",\"embedding_model\":\"$TEI_MODEL\",\"method\":\"cluster\"}"
reg div-rr-tei "{\"sidecar_url\":\"$SIDECAR_URL\",$TEI_EMB,\"method\":\"cluster\",\"cluster_count\":\"2\",\"fill\":\"round_robin\"}"
if [ "$E2E_RERANK" = "yes" ]; then
  reg div-chain-tei "{\"sidecar_url\":\"$SIDECAR_URL\",$TEI_EMB,\"method\":\"cluster\",\"upstream_protocol\":\"tei\",\"upstream_url\":\"http://tei-rerank:80\"}"
fi

# Two knowledge bases from the split fixtures (every chunk kept by the cluster pipeline).
import_pipeline() { # name -> prints "pipeline_id dataset_id"
  python3 "$HERE/run_pipeline.py" import "$PIPES/general_cluster.yml" "$1" | python3 -c '
import json, sys
rows = [json.loads(l) for l in sys.stdin if l.lstrip().startswith("{")]
body = rows[-1]
print(body.get("pipeline_id", ""), body.get("dataset_id", ""))'
}
read -r PIPE_A DS_A < <(import_pipeline "p3 kb a$TAG")
read -r PIPE_B DS_B < <(import_pipeline "p3 kb b$TAG")
[ -n "$PIPE_A" ] && [ -n "$DS_A" ] && [ -n "$PIPE_B" ] && [ -n "$DS_B" ] \
  || { echo "pipeline import did not return ids" >&2; exit 1; }
# The pipeline's user-input variables are required at run time (one paragraph per chunk).
RUN_INPUTS='{"Dilmiter":"\\n\\n","Maximum_Chunk_Length":200,"Chunk_Overlap_Length":0,"clean_1":true}'
python3 "$HERE/run_pipeline.py" run "$PIPE_A" "$FIX/diversity_topics_a.md" "$RUN_INPUTS"
python3 "$HERE/run_pipeline.py" run "$PIPE_B" "$FIX/diversity_topics_b.md" "$RUN_INPUTS"

if [ "$E2E_DEDUP_EVIDENCE" = "recapture" ]; then
  # PROOF-01 dedup half re-captured on this stack.
  read -r PIPE_D _DS_D < <(python3 "$HERE/run_pipeline.py" import "$PIPES/general_dedup.yml" "p3 dedup$TAG" | python3 -c '
import json, sys
rows = [json.loads(l) for l in sys.stdin if l.lstrip().startswith("{")]
print(rows[-1].get("pipeline_id", ""), rows[-1].get("dataset_id", ""))')
  python3 "$HERE/run_pipeline.py" run "$PIPE_D" "$FIX/general_dups.md" \
    '{"Dilmiter":"\\n\\n","Maximum_Chunk_Length":400,"Chunk_Overlap_Length":0,"clean_1":true}' 
fi

# The knowledge base's own retrieval top_k wins on single-dataset paths; raise it to 10.
for ds in "$DS_A" "$DS_B"; do
  python3 -c '
import sys
sys.path.insert(0, sys.argv[1])
import console as c
c.call("PATCH", f"/datasets/{sys.argv[2]}", {"retrieval_model": {
    "search_method": "semantic_search", "reranking_enable": False, "top_k": 10,
    "score_threshold_enabled": False, "score_threshold": None}})
print("top_k 10 set on", sys.argv[2])' "$HERE" "$ds" || echo "warning: could not raise top_k on $ds" >&2
done

APP_OUT="$("${CONSOLE[@]}" import-app "$HERE/apps/diversity_chatflow.yml" "p3 diversity chatflow$TAG")"
echo "$APP_OUT"
APP_ID="$(echo "$APP_OUT" | sed -n 's/.*app_id \([0-9a-f-]\{36\}\).*/\1/p' | tail -n1)"
[ -n "$APP_ID" ] || { echo "chatflow import did not return an app id" >&2; exit 1; }
"${CONSOLE[@]}" patch-kr-node "$APP_ID" --datasets "$DS_A,$DS_B" --rerank-provider "$PROVIDER" \
  --rerank-model div-cluster-tei --top-k 3 --publish

umask 077
{
  echo "APP_ID=$APP_ID"
  echo "DS_A=$DS_A"
  echo "DS_B=$DS_B"
  echo "PIPE_A=$PIPE_A"
  echo "PIPE_B=$PIPE_B"
} > "$STATE_FILE"

cat <<EOF

ids written to $STATE_FILE
next:
  Q="how is espresso extracted"
  for m in hybrid_search semantic_search; do
    python3 $HERE/console.py hit-test $DS_A --query "\$Q" --top-k 3 --method \$m \\
      --rerank-provider $PROVIDER --rerank-model div-cluster-tei
  done
  (variants: div-mmr-tei div-cluster-oai div-rr-tei$([ "$E2E_RERANK" = "yes" ] && echo " div-chain-tei"))
  python3 $HERE/run_chatflow.py $APP_ID "\$Q"
failure case (rerank must fall back, retrieval must not error):
  docker compose -p emeans-e2e-sidecar -f emeans-server/compose.yaml -f emeans-server/compose.dify.yaml stop emeans-server
  python3 $HERE/run_chatflow.py $APP_ID "\$Q"
  docker compose -p emeans-e2e-sidecar -f emeans-server/compose.yaml -f emeans-server/compose.dify.yaml start emeans-server
plugin log lines:
  docker logs <plugin_daemon container> 2>&1 | grep "plugin stderr"
EOF
