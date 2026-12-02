#!/usr/bin/env bash
# Start local Dify 1.20.0 + TEI + the e-means sidecar on one network. Owner-gated.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"

if [ "${E2E_OWNER_APPROVED:-}" != "yes" ]; then
  echo "refusing to start: set E2E_OWNER_APPROVED=yes after the owner approved the stack" >&2
  exit 2
fi

echo "== free memory =="
free -g
echo "== starting: Dify $DIFY_VERSION (project emeans-e2e), TEI ($TEI_IMAGE, 2g cap), e-means sidecar =="
echo "host ports: nginx=$NGINX_PORT ssl=$NGINX_SSL_PORT plugin_debug=$PLUGIN_DEBUG_PORT"

if [ ! -d "$E2E_DIR/docker" ]; then
  mkdir -p "$E2E_STATE"
  git clone --depth 1 --branch "$DIFY_VERSION" https://github.com/langgenius/dify "$E2E_DIR"
fi

DOCKER_DIR="$E2E_DIR/docker"
if [ ! -f "$DOCKER_DIR/.env" ]; then
  cp "$DOCKER_DIR/.env.example" "$DOCKER_DIR/.env"
fi
set_env() { # key value: replace or append in docker/.env
  if grep -q "^$1=" "$DOCKER_DIR/.env"; then
    sed -i "s|^$1=.*|$1=$2|" "$DOCKER_DIR/.env"
  else
    echo "$1=$2" >> "$DOCKER_DIR/.env"
  fi
}
set_env COMPOSE_PROJECT_NAME emeans-e2e
set_env EXPOSE_NGINX_PORT "$NGINX_PORT"
set_env EXPOSE_NGINX_SSL_PORT "$NGINX_SSL_PORT"
set_env EXPOSE_PLUGIN_DEBUGGING_PORT "$PLUGIN_DEBUG_PORT"
# local testing only, D-16: FORCE_VERIFYING_SIGNATURE=false so an unsigned local .difypkg installs
set_env FORCE_VERIFYING_SIGNATURE false
# plugins fetch uploaded files through these URLs; unset, the Dify Extractor fails with a relative URL
set_env FILES_URL "http://nginx"
set_env INTERNAL_FILES_URL "http://api:5001"
if ! grep -q "^DIFY_AGENT_LOCAL_SANDBOX_AUTH_TOKEN=.\+" "$DOCKER_DIR/.env"; then
  set_env DIFY_AGENT_LOCAL_SANDBOX_AUTH_TOKEN "$(openssl rand -hex 32)"
fi

(cd "$DOCKER_DIR" && docker compose -p emeans-e2e up -d)

echo "waiting for the console API ..."
for _ in $(seq 1 120); do
  if curl -fsS -o /dev/null "$E2E_CONSOLE_URL/console/api/setup" 2>/dev/null; then ready=1; break; fi
  sleep 5
done
[ "${ready:-0}" = 1 ] || { echo "console did not answer in time" >&2; exit 1; }

docker compose -p emeans-e2e-tei -f "$HERE/compose.tei.yaml" up -d
(cd "$E2E_ROOT" && EMEANS_API_KEY="$EMEANS_API_KEY" DIFY_NETWORK="$DIFY_NETWORK" \
  docker compose -p emeans-e2e-sidecar -f emeans-server/compose.yaml -f emeans-server/compose.dify.yaml up -d --build)

echo "console:  $E2E_CONSOLE_URL"
echo "sidecar:  http://emeans-server:8000 (key in .e2e/secrets.env)"
echo "tei:      http://tei:80"
