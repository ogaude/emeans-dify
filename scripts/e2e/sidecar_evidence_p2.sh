#!/usr/bin/env bash
# Phase 2 sidecar probes from a container on the Dify network: /health dedup block and /diversify.
# Prints status codes and the interesting response fields only; the API key is streamed over stdin into
# a mode-600 header file in the probe container (same handling as sidecar_evidence.sh) and never printed.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
. "$HERE/env.sh"

PROBE=emeans-e2e-api-1
URL=http://emeans-server:8000
RUNS="$E2E_STATE/runs"
mkdir -p "$RUNS"

AUTH_HDR=$(printf 'Authorization: Bearer %s\n' "$EMEANS_API_KEY" \
  | docker exec -i "$PROBE" sh -c 'umask 077; f=$(mktemp); cat > "$f"; echo "$f"') || exit 1
trap 'docker exec "$PROBE" rm -f "$AUTH_HDR" >/dev/null 2>&1 || true' EXIT

# diversify body: 12 vectors in 3 topic groups of 4 (near-identical inside a group), query close to group 0.
body() { # top_n method
  python3 - "$@" <<'PY'
import array, base64, json, math, sys
top_n, method = sys.argv[1], sys.argv[2]
d = 8
def vec(group, j):
    v = [0.0] * d
    v[group] = 1.0
    v[(group + 3) % d] = 0.3 + 0.01 * j
    return v
rows = [vec(g, j) for g in range(3) for j in range(4)]
q = [[1.0, 0, 0, 0.3, 0, 0, 0, 0]]
def wire(m):
    buf = array.array("f", [x for r in m for x in r])
    return {"dtype": "float32", "shape": [len(m), d], "data": base64.b64encode(buf.tobytes()).decode()}
body = {"query": wire(q), "vectors": wire(rows), "method": method}
if top_n != "none":
    body["top_n"] = int(top_n)
print(json.dumps(body))
PY
}
empty() { # n=0 request
  python3 - <<'PY'
import array, base64, json
q = base64.b64encode(array.array("f", [1.0] + [0.0] * 7).tobytes()).decode()
print(json.dumps({"query": {"dtype": "float32", "shape": [1, 8], "data": q},
                  "vectors": {"dtype": "float32", "shape": [0, 8], "data": ""}}))
PY
}

post() { # label bodyfile path -> prints status and a selected/meta summary
  local label=$1 file=$2 path=$3 code
  code=$(docker exec -i "$PROBE" curl -s -m 30 -o /dev/stderr -w '%{http_code}' -X POST "$URL$path" \
    -H "@$AUTH_HDR" -H 'Content-Type: application/json' --data-binary @- < "$file" 2>"$RUNS/last.body")
  python3 - "$label" "$code" "$RUNS/last.body" <<'PY'
import json, sys
label, code, path = sys.argv[1:4]
raw = open(path).read()
try:
    j = json.loads(raw)
except ValueError:
    print(f"{label}: HTTP {code} {raw[:200]}")
    raise SystemExit
if "error" in j:
    print(f"{label}: HTTP {code} error {j['error']}")
else:
    print(f"{label}: HTTP {code} selected={j.get('selected')} meta={json.dumps(j.get('meta'))[:300]}")
PY
}

echo "## /health dedup block"
docker exec -i "$PROBE" curl -s -m 20 -H "@$AUTH_HDR" "$URL/health" | python3 -c "
import json,sys
j=json.load(sys.stdin); print(json.dumps({k:j[k] for k in ('version','backend','dedup') if k in j}))"
echo "## /diversify"
body 4 cluster > "$RUNS/div_cluster.json"
body 4 mmr > "$RUNS/div_mmr.json"
body 0 cluster > "$RUNS/div_top0.json"
body none cluster > "$RUNS/div_none.json"
empty > "$RUNS/div_n0.json"
post "cluster top_n=4" "$RUNS/div_cluster.json" /diversify
post "mmr top_n=4" "$RUNS/div_mmr.json" /diversify
post "top_n=0" "$RUNS/div_top0.json" /diversify
post "top_n omitted" "$RUNS/div_none.json" /diversify
post "n=0 vectors" "$RUNS/div_n0.json" /diversify
