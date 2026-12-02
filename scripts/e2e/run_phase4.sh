#!/usr/bin/env bash
# Repeatable Phase 4 E2E driver: bring up the stack (Dify, TEI embedder and reranker, CPU sidecar),
# install emeans_diversity, register the diversity rerank variants, optionally add the Marketplace
# TEI provider with a plain bge reranker, and create the knowledge base for the KB dedup script
# with two documents. The KB script run itself and the latency run are separate commands printed at
# the end. CPU only, local testing only.
#
# Owner-gated: refuses unless .e2e/phase4-choice.env holds E2E_OWNER_APPROVED=yes.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"
CHOICE="$E2E_STATE/phase4-choice.env"
if [ -f "$CHOICE" ]; then
  # shellcheck disable=SC1090
  . "$CHOICE"
fi
if [ "${E2E_OWNER_APPROVED:-}" != "yes" ]; then
  echo "refusing to run: $CHOICE must hold E2E_OWNER_APPROVED=yes after the owner approved the stack" >&2
  exit 2
fi
export E2E_OWNER_APPROVED
BGE_PLAIN="${E2E_BGE_PLAIN:-skip}"

CONSOLE=(python3 "$HERE/console.py")
console_out() { "${CONSOLE[@]}" "$@" || true; }
FIX="$HERE/fixtures"
PROVIDER="ogaude/emeans_diversity/emeans_diversity"
SIDECAR_URL="http://emeans-server:8000"
export P4_SIDECAR_PORT="${P4_SIDECAR_PORT:-18101}" P4_TEI_PORT="${P4_TEI_PORT:-18102}"
STATE_FILE="$E2E_STATE/phase4.env"
KEY_FILE="$E2E_STATE/phase4-dataset-key.env"

version_of() { sed -n 's/^version:[[:space:]]*//p' "$E2E_ROOT/plugins/$1/manifest.yaml" | head -n1 | tr -d "\"' "; }
DIV_VER="$(version_of emeans_diversity)"
DIV_PKG="$E2E_ROOT/dist/emeans_diversity-$DIV_VER.difypkg"

bash "$E2E_ROOT/scripts/package_plugin.sh" emeans_diversity
sha256sum "$DIV_PKG"

bash "$HERE/dify_up.sh"
# Publish the sidecar and the embedder on loopback (host-side script runs against them) and start
# the reranker. Re-running `up -d` with the overrides recreates only the changed containers.
(cd "$E2E_ROOT" && EMEANS_API_KEY="$EMEANS_API_KEY" DIFY_NETWORK="$DIFY_NETWORK" \
  docker compose -p emeans-e2e-sidecar -f emeans-server/compose.yaml -f emeans-server/compose.dify.yaml \
  -f "$HERE/compose.phase4-sidecar-ports.yaml" up -d)
docker compose -p emeans-e2e-tei --profile rerank -f "$HERE/compose.tei.yaml" \
  -f "$HERE/compose.phase4-tei-ports.yaml" up -d tei tei-rerank

grep -q finished <<<"$(console_out status)" || "${CONSOLE[@]}" setup
"${CONSOLE[@]}" login

for _ in $(seq 1 60); do
  docker exec emeans-e2e-api-1 python3 -c \
    "import urllib.request as u; u.urlopen('http://tei-rerank:80/health', timeout=3); u.urlopen('http://tei:80/health', timeout=3)" \
    >/dev/null 2>&1 && break
  sleep 5
done

if ! grep -q "^ogaude/emeans_diversity ogaude/emeans_diversity:$DIV_VER@" <<<"$(console_out list-plugins)"; then
  "${CONSOLE[@]}" uninstall ogaude/emeans_diversity: || true
  "${CONSOLE[@]}" upload-install "$DIV_PKG"
else
  echo "emeans_diversity $DIV_VER already installed, keeping it"
fi

# The TEI model provider (embeddings and the plain reranker) comes from the Marketplace.
if ! grep -q '^langgenius/huggingface_tei ' <<<"$(console_out list-plugins)"; then
  if [ "$BGE_PLAIN" = "marketplace" ]; then
    "${CONSOLE[@]}" install-marketplace langgenius/huggingface_tei || echo "marketplace install failed" >&2
  fi
fi

TEI_EMB='"embedding_protocol":"tei","embedding_url":"http://tei:80"'
reg() { "${CONSOLE[@]}" set-model-credentials "$PROVIDER" --model "$1" --type rerank --name "$1" --creds-json "$2"; }
reg div-cluster-tei "{\"sidecar_url\":\"$SIDECAR_URL\",$TEI_EMB,\"method\":\"cluster\"}"
reg div-chain-tei "{\"sidecar_url\":\"$SIDECAR_URL\",$TEI_EMB,\"method\":\"cluster\",\"upstream_protocol\":\"tei\",\"upstream_url\":\"http://tei-rerank:80\"}"

# The knowledge base for the KB dedup script: older document first, newer second (created_at differs).
DS_OUT="$("${CONSOLE[@]}" create-dataset phase4-kb-dedup)"
echo "$DS_OUT"
DS_ID="$(grep -Eo '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' <<<"$DS_OUT" | head -n1)"
[ -n "$DS_ID" ] || { echo "no dataset id" >&2; exit 1; }
# The key is scoped to one dataset: reuse it only when it was made for this DS_ID (a recreated
# dataset gets a new id and a new key). The old key is not revoked and stays valid in the local
# Dify (scoped to its dataset, which no longer exists after a re-create); remove stale keys in the
# Dify console or with DELETE /console/api/datasets/api-keys/<key id>.
if ! grep -qx "PHASE4_KEY_DATASET_ID=$DS_ID" "$KEY_FILE" 2>/dev/null; then
  "${CONSOLE[@]}" dataset-api-key "$DS_ID" "$KEY_FILE"
  echo "PHASE4_KEY_DATASET_ID=$DS_ID" >> "$KEY_FILE"
fi
# shellcheck disable=SC1090
. "$KEY_FILE"
export DIFY_DATASET_API_KEY
# Upload each fixture that is missing (a run interrupted after the first upload adds the second).
KB_STATE="$("${CONSOLE[@]}" kb-state "$DS_ID")"
has_doc() { grep -q "^  $1: " <<<"$KB_STATE"; }
if ! has_doc kb_dedup_older.md; then
  if has_doc kb_dedup_newer.md; then
    echo "kb_dedup_newer.md exists without kb_dedup_older.md, so the age order would be wrong;" \
      "delete the phase4-kb-dedup knowledge base and re-run" >&2
    exit 1
  fi
  "${CONSOLE[@]}" kb-upload "$DS_ID" "$FIX/kb_dedup_older.md" --name kb_dedup_older.md
  sleep 3
fi
if ! has_doc kb_dedup_newer.md; then
  "${CONSOLE[@]}" kb-upload "$DS_ID" "$FIX/kb_dedup_newer.md" --name kb_dedup_newer.md
fi

umask 077
{
  echo "DS_ID=$DS_ID"
  echo "DIFY_API_URL=$E2E_CONSOLE_URL/v1"
  echo "EMBED_URL=http://127.0.0.1:$P4_TEI_PORT"
  echo "EMEANS_URL=http://127.0.0.1:$P4_SIDECAR_PORT"
} > "$STATE_FILE"

cat <<EOF2

ids written to $STATE_FILE (keys: $KEY_FILE and $E2E_STATE/secrets.env, both gitignored)
next (KB script, dry run then apply):
  set -a; . $STATE_FILE; . $KEY_FILE; . $E2E_STATE/secrets.env; set +a
  uv run examples/dedup_knowledge_base.py --dataset-id \$DS_ID --embed-protocol tei \\
    --report $E2E_STATE/phase4-report.json
  uv run examples/dedup_knowledge_base.py --dataset-id \$DS_ID --apply --from-report $E2E_STATE/phase4-report.json
(the dry run refuses to replace an existing report, which may hold review edits: on a re-run remove
 $E2E_STATE/phase4-report.json first or add --overwrite to the dry run)
EOF2
