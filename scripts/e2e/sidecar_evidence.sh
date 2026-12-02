#!/usr/bin/env bash
# Probe the running sidecar from a container on the Dify network (the plugin's point of view).
# Prints status codes and error codes only; the API key is read from .e2e/secrets.env and never printed.
# The key never goes on a command line (host or container): it is streamed over stdin into a
# mode-600 curl header file inside the probe container, used with `curl -H @file`, and removed on exit.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"

PROBE=emeans-e2e-api-1       # any container on emeans-e2e_default that has curl
URL=http://emeans-server:8000
SIDECAR=emeans-e2e-sidecar-emeans-server-1

wire() { # n d mode -> JSON body on stdout (mode: ok|nan|zero)
  python3 - "$@" <<'PY'
import array, base64, json, math, sys
n, d, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rows = []
for i in range(n):
    rows.append([math.sin(i * 7 + j) + 1.5 for j in range(d)])
# make rows 0 and 1 near duplicates so /dedup has something to drop
rows[1] = [x + 1e-4 for x in rows[0]]
if mode == "nan":
    rows[2][0] = float("nan")
if mode == "zero":
    rows[2] = [0.0] * d
buf = array.array("f", [x for r in rows for x in r])
print(json.dumps({"vectors": {"dtype": "float32", "shape": [n, d],
      "data": base64.b64encode(buf.tobytes()).decode()}, "threshold": 0.99, "k": 2}))
PY
}

# Write "Authorization: Bearer <key>" to a private file in the probe container. The key travels
# on stdin (printf is a bash builtin, so it is not in any argv either).
AUTH_HDR=$(printf 'Authorization: Bearer %s\n' "$EMEANS_API_KEY" \
  | docker exec -i "$PROBE" sh -c 'umask 077; f=$(mktemp); cat > "$f"; echo "$f"') || {
  echo "could not create the auth header file in $PROBE" >&2
  exit 1
}
trap 'docker exec "$PROBE" rm -f "$AUTH_HDR" >/dev/null 2>&1 || true' EXIT

redact() { # stdin -> stdout with the key masked (pure bash: the key is not passed to sed)
  local text
  text=$(cat)
  printf '%s' "${text//"$EMEANS_API_KEY"/***}"
}

req() { # label method path [body-file]   (prints "label: HTTP <code> <body-prefix>")
  local label=$1 method=$2 path=$3 body=${4:-} auth=${5:-yes} out
  local args=(-s -m 20 -o /dev/stderr -w '%{http_code}' -X "$method" "$URL$path")
  [ "$auth" = yes ] && args+=(-H "@$AUTH_HDR")
  if [ -n "$body" ]; then
    args+=(-H 'Content-Type: application/json' --data-binary @-)
    out=$(docker exec -i "$PROBE" curl "${args[@]}" < "$body" 2>"$E2E_STATE/runs/last.body")
  else
    out=$(docker exec -i "$PROBE" curl "${args[@]}" 2>"$E2E_STATE/runs/last.body")
  fi
  echo "$label: HTTP $out $(head -c 260 "$E2E_STATE/runs/last.body" | redact)"
}

mkdir -p "$E2E_STATE/runs"
wire 6 8 ok > "$E2E_STATE/runs/ok.json"
wire 6 8 nan > "$E2E_STATE/runs/nan.json"
wire 6 8 zero > "$E2E_STATE/runs/zero.json"

echo "## SC-1: network and auth"
req "GET /livez (no key)" GET /livez "" no
req "GET /health (no key)" GET /health "" no
req "GET /health (key)" GET /health
req "POST /dedup (no key)" POST /dedup "$E2E_STATE/runs/ok.json" no
req "POST /cluster (no key)" POST /cluster "$E2E_STATE/runs/ok.json" no
echo "torch spec in the sidecar image:"
docker exec "$SIDECAR" python -c "import importlib.util as u; print(u.find_spec('torch'))"

echo "## SC-2: validation and valid requests"
req "POST /dedup NaN row" POST /dedup "$E2E_STATE/runs/nan.json"
req "POST /dedup zero row" POST /dedup "$E2E_STATE/runs/zero.json"
# oversize: claim a Content-Length above max_body_bytes (268435456) without sending that much
oversize=$(docker exec "$PROBE" curl -s -m 20 -o /dev/stderr -w '%{http_code}' -X POST "$URL/dedup" \
  -H "@$AUTH_HDR" -H 'Content-Type: application/json' \
  -H 'Content-Length: 300000000' --data-binary '{}' 2>"$E2E_STATE/runs/last.body" || true)
echo "POST /dedup oversize Content-Length: HTTP $oversize $(head -c 200 "$E2E_STATE/runs/last.body")"
req "POST /dedup valid" POST /dedup "$E2E_STATE/runs/ok.json"
req "POST /cluster valid (k=2)" POST /cluster "$E2E_STATE/runs/ok.json"
