#!/usr/bin/env bash
# Route the e2e plugin_daemon through Dify's ssrf_proxy (on) or restore the normal setup (off).
# With `on`, the sidecar's private address is blocked by the proxy and the credential check sees the 403.
# Local testing only. Touches only the emeans-e2e project; never edits files under .refs/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"

OVERRIDE="$E2E_STATE/proxy.override.yaml"
DOCKER_DIR="$E2E_DIR/docker"

recreate() { # extra compose -f args
  (cd "$DOCKER_DIR" && docker compose -p emeans-e2e -f docker-compose.yaml "$@" up -d --no-deps --force-recreate plugin_daemon)
}

case "${1:-}" in
  on)
    cat > "$OVERRIDE" <<'YAML'
services:
  plugin_daemon:
    environment:
      HTTP_PROXY: http://ssrf_proxy:3128
      HTTPS_PROXY: http://ssrf_proxy:3128
YAML
    recreate -f "$OVERRIDE"
    ;;
  off)
    rm -f "$OVERRIDE"
    recreate
    ;;
  *)
    echo "usage: $0 on|off" >&2
    exit 2
    ;;
esac

echo "plugin_daemon proxy env:"
sleep 3
docker exec emeans-e2e-plugin_daemon-1 env | grep -E '^(HTTP|HTTPS|NO)_PROXY=' || echo "(none set)"
