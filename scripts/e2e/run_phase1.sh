#!/usr/bin/env bash
# Repeatable Phase 1 E2E driver: start the stack, install the packaged plugin, import the pipelines,
# probe the sidecar. Owner-gated (dify_up.sh refuses without E2E_OWNER_APPROVED=yes). Local testing only.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"

if [ "${E2E_OWNER_APPROVED:-}" != "yes" ]; then
  echo "refusing to run: set E2E_OWNER_APPROVED=yes after the owner approved the stack" >&2
  exit 2
fi

CONSOLE="python3 $HERE/console.py"
PKG="$E2E_ROOT/dist/emeans_tools-0.0.3.difypkg"
PIPES="$HERE/pipelines"
RUNS="$E2E_STATE/runs"
mkdir -p "$RUNS"

bash "$E2E_ROOT/scripts/package_plugin.sh"
sha256sum "$PKG"

bash "$HERE/dify_up.sh"

$CONSOLE status | grep -q finished || $CONSOLE setup
$CONSOLE login

# Replace any earlier emeans_tools, install the 0.0.3 package, read its identifier.
$CONSOLE uninstall ogaude/emeans_tools: || true
$CONSOLE upload-install "$PKG"
UID_=$($CONSOLE list-plugins | awk '/^ogaude\/emeans_tools /{print $2}')
echo "installed: $UID_"

# The TEI provider and the workspace default embedding model are set once (kept in the Dify volumes);
# see 01-E2E-SPIKE.md for the values (server_url http://tei:80, model $TEI_MODEL).
$CONSOLE set-tool-credentials ogaude/emeans_tools/emeans --url http://emeans-server:8000 --name e2e || true

run() { uv run --project "$E2E_ROOT/plugins/emeans_tools" python "$HERE/repoint_pipeline.py" "$@"; }
run "$PIPES/general_dedup.yml" "$RUNS/general.yml" --uid "$UID_"
run "$PIPES/parent_child_dedup.yml" "$RUNS/pc_child.yml" --uid "$UID_" --level child
run "$PIPES/parent_child_dedup.yml" "$RUNS/pc_parent.yml" --uid "$UID_" --level parent

python3 "$HERE/run_pipeline.py" import "$RUNS/general.yml" "p1 general"
python3 "$HERE/run_pipeline.py" import "$RUNS/pc_child.yml" "p1 parent-child child-level"
python3 "$HERE/run_pipeline.py" import "$RUNS/pc_parent.yml" "p1 parent-child parent-level"

bash "$HERE/sidecar_evidence.sh"
echo "next: python3 $HERE/run_pipeline.py run <pipeline_id> $HERE/fixtures/<file>"
