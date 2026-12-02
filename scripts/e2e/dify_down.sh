#!/usr/bin/env bash
# Bring the three e2e compose projects down (reverse order). Volumes are kept unless --purge.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"
flag=""
[ "${1:-}" = "--purge" ] && flag="-v"

(cd "$E2E_ROOT" && EMEANS_API_KEY="$EMEANS_API_KEY" DIFY_NETWORK="$DIFY_NETWORK" \
  docker compose -p emeans-e2e-sidecar -f emeans-server/compose.yaml -f emeans-server/compose.dify.yaml down $flag)
docker compose -p emeans-e2e-tei --profile rerank -f "$HERE/compose.tei.yaml" down $flag
if [ -d "$E2E_DIR/docker" ]; then
  (cd "$E2E_DIR/docker" && docker compose -p emeans-e2e down $flag)
fi
