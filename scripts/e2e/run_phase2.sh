#!/usr/bin/env bash
# Repeatable Phase 2 E2E driver: start the stack with the rebuilt sidecar, install the packaged
# emeans_tools, generate and import the cluster and hybrid-dedup pipelines, probe the sidecar.
# Owner-gated (refuses without E2E_OWNER_APPROVED=yes). Set E2E_RERANK=yes to also start the TEI
# reranker. Local testing only.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"

if [ "${E2E_OWNER_APPROVED:-}" != "yes" ]; then
  echo "refusing to run: set E2E_OWNER_APPROVED=yes after the owner approved the stack" >&2
  exit 2
fi

CONSOLE="python3 $HERE/console.py"
VERSION="$(sed -n 's/^version:[[:space:]]*//p' "$E2E_ROOT/plugins/emeans_tools/manifest.yaml" | head -n1 | tr -d '"\'' ')"
PKG="$E2E_ROOT/dist/emeans_tools-$VERSION.difypkg"
PIPES="$HERE/pipelines"
RUNS="$E2E_STATE/runs"
mkdir -p "$RUNS"

bash "$E2E_ROOT/scripts/package_plugin.sh"
sha256sum "$PKG"

bash "$HERE/dify_up.sh"
if [ "${E2E_RERANK:-}" = "yes" ]; then
  docker compose -p emeans-e2e-tei --profile rerank -f "$HERE/compose.tei.yaml" up -d tei-rerank
fi

$CONSOLE status | grep -q finished || $CONSOLE setup
$CONSOLE login

# Replace any earlier emeans_tools, install $VERSION, read its identifier.
$CONSOLE uninstall ogaude/emeans_tools: || true
$CONSOLE upload-install "$PKG"
UID_=$($CONSOLE list-plugins | awk '/^ogaude\/emeans_tools /{print $2}')
# awk exits 0 on no match: fail here, before any committed DSL is rewritten with an empty id.
case "$UID_" in
  ogaude/emeans_tools:?*) ;;
  *) echo "emeans_tools not installed or identifier unreadable (got '$UID_'); aborting" >&2; exit 1 ;;
esac
echo "installed: $UID_"

# The TEI provider and the workspace default embedding model are kept in the Dify volumes.
$CONSOLE set-tool-credentials ogaude/emeans_tools/emeans --url http://emeans-server:8000 --name e2e || true

run() { uv run --project "$E2E_ROOT/plugins/emeans_tools" python "$HERE/repoint_pipeline.py" "$@"; }
# Committed cluster DSLs (reorder and parent-child), then run-time variants.
run "$PIPES/general_dedup.yml" "$PIPES/general_cluster.yml" --uid "$UID_" \
  --tool emeans_cluster --set mode=reorder
run "$PIPES/parent_child_dedup.yml" "$PIPES/parent_child_cluster.yml" --uid "$UID_" \
  --tool emeans_cluster_parent_child --set mode=reorder
run "$PIPES/general_dedup.yml" "$RUNS/general_cluster_rep.yml" --uid "$UID_" \
  --tool emeans_cluster --set mode=representatives --set representative=closest
run "$PIPES/general_dedup.yml" "$RUNS/general_dedup_exact.yml" --uid "$UID_" --set method=exact
run "$PIPES/general_dedup.yml" "$RUNS/general_dedup_hybrid.yml" --uid "$UID_" --set method=hybrid
# the Phase 1 dedup DSLs keep the repo copy pointing at the same identifier
run "$PIPES/general_dedup.yml" "$PIPES/general_dedup.yml" --uid "$UID_"
run "$PIPES/parent_child_dedup.yml" "$PIPES/parent_child_dedup.yml" --uid "$UID_" --level child

python3 "$HERE/run_pipeline.py" import "$PIPES/general_cluster.yml" "p2 cluster reorder"
python3 "$HERE/run_pipeline.py" import "$RUNS/general_cluster_rep.yml" "p2 cluster representatives"
python3 "$HERE/run_pipeline.py" import "$PIPES/parent_child_cluster.yml" "p2 cluster parent-child"
python3 "$HERE/run_pipeline.py" import "$RUNS/general_dedup_exact.yml" "p2 dedup exact"
python3 "$HERE/run_pipeline.py" import "$RUNS/general_dedup_hybrid.yml" "p2 dedup hybrid"

bash "$HERE/sidecar_evidence.sh"
bash "$HERE/sidecar_evidence_p2.sh"
echo "next: python3 $HERE/run_pipeline.py run <pipeline_id> $HERE/fixtures/<file>"
