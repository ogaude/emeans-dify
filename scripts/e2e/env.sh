# Sourced by the other e2e scripts. Local testing only.
E2E_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export E2E_ROOT
export DIFY_VERSION=1.20.0
export E2E_DIR="$E2E_ROOT/.e2e/dify"
export E2E_STATE="$E2E_ROOT/.e2e"
export COMPOSE_PROJECT_NAME=emeans-e2e
export DIFY_NETWORK=emeans-e2e_default
export TEI_MODEL=BAAI/bge-small-en-v1.5
export TEI_IMAGE=ghcr.io/huggingface/text-embeddings-inference:cpu-1.10

# First free TCP port at or above $1 (host ports 80 and 8080 and others are taken on this machine).
pick_port() {
  local p=$1
  while ss -ltnH | awk '{print $4}' | grep -Eq "[:.]${p}\$"; do p=$((p + 1)); done
  echo "$p"
}

mkdir -p "$E2E_STATE"
PORTS_FILE="$E2E_STATE/ports.env"
if [ ! -f "$PORTS_FILE" ]; then
  _n=$(pick_port 18580)
  _s=$(pick_port 18543)
  _d=$(pick_port 15003)
  printf 'NGINX_PORT=%s\nNGINX_SSL_PORT=%s\nPLUGIN_DEBUG_PORT=%s\n' "$_n" "$_s" "$_d" > "$PORTS_FILE"
fi
# shellcheck disable=SC1090
. "$PORTS_FILE"
export NGINX_PORT NGINX_SSL_PORT PLUGIN_DEBUG_PORT

# Secrets live only in the gitignored .e2e directory.
SECRETS_FILE="$E2E_STATE/secrets.env"
if [ ! -f "$SECRETS_FILE" ]; then
  umask 077
  printf 'EMEANS_API_KEY=%s\nE2E_ADMIN_PASSWORD=%s\n' "$(openssl rand -hex 24)" "E2e-$(openssl rand -hex 12)A1" > "$SECRETS_FILE"
fi
# shellcheck disable=SC1090
. "$SECRETS_FILE"
export EMEANS_API_KEY E2E_ADMIN_PASSWORD
export E2E_CONSOLE_URL="http://127.0.0.1:${NGINX_PORT}"
