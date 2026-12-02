#!/usr/bin/env bash
# Build dist/<plugin>-<version>.difypkg with the dify CLI matching Dify 1.20.0's plugin daemon.
# Usage: scripts/package_plugin.sh [plugin_dir_name]   (default: emeans_tools)
# Refuses to package when the generated shared-client copies drifted (scripts/sync_shared.py).
set -euo pipefail

CLI_TAG="0.6.15"
ASSET="dify-plugin-linux-amd64"
# sha256 of the $CLI_TAG $ASSET release asset (measured in 01-02-SUMMARY.md). Checked on every
# run, before the CLI is executed, whether it was just downloaded or already in .tools/.
CLI_SHA256="d0a1e3b25bd6c5f6cd749cad2cf04817ea808344e6cc07a2c49bb0108019ab93"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLUGIN="${1:-emeans_tools}"
if ! [[ "$PLUGIN" =~ ^[a-z0-9_]+$ ]] || [ ! -f "$ROOT/plugins/$PLUGIN/manifest.yaml" ]; then
  echo "unknown plugin '$PLUGIN': expected plugins/<name>/manifest.yaml with name [a-z0-9_]+" >&2
  exit 1
fi
PLUGIN_DIR="$ROOT/plugins/$PLUGIN"
CLI="$ROOT/.tools/dify"

if ! python3 "$ROOT/scripts/sync_shared.py" --check; then
  echo "shared client copies drifted; run scripts/sync_shared.py" >&2
  exit 1
fi

if [ ! -x "$CLI" ]; then
  mkdir -p "$ROOT/.tools"
  if command -v gh >/dev/null 2>&1 && gh release download "$CLI_TAG" -R langgenius/dify-plugin-daemon \
      --pattern "$ASSET" -D "$ROOT/.tools" --clobber; then
    :
  else
    curl -fsSL -o "$ROOT/.tools/$ASSET" \
      "https://github.com/langgenius/dify-plugin-daemon/releases/download/$CLI_TAG/$ASSET"
  fi
  mv "$ROOT/.tools/$ASSET" "$CLI"
  chmod +x "$CLI"
fi
if ! echo "$CLI_SHA256  $CLI" | sha256sum -c --quiet - >/dev/null 2>&1; then
  echo "dify CLI checksum mismatch: $CLI is not the pinned $CLI_TAG $ASSET" >&2
  echo "  expected sha256 $CLI_SHA256" >&2
  echo "  actual   sha256 $(sha256sum "$CLI" | cut -d' ' -f1)" >&2
  echo "removing it; rerun to download again" >&2
  rm -f "$CLI"
  exit 1
fi
echo "dify CLI $CLI_TAG sha256 verified: $CLI_SHA256"

[ -f "$PLUGIN_DIR/uv.lock" ] || { echo "missing $PLUGIN_DIR/uv.lock" >&2; exit 1; }

VERSION="$(sed -n 's/^version:[[:space:]]*//p' "$PLUGIN_DIR/manifest.yaml" | head -n1 | tr -d '"'"'"' ')"
[ -n "$VERSION" ] || { echo "no version in manifest.yaml" >&2; exit 1; }
# The version becomes part of a path that is rm -f'ed below: allow only the manifest schema form.
if ! [[ "$VERSION" =~ ^[0-9]{1,4}(\.[0-9]{1,4}){2}(-[A-Za-z0-9_]{1,16})?$ ]]; then
  echo "bad version '$VERSION' in manifest.yaml: expected X.Y.Z (optionally -suffix)" >&2
  exit 1
fi

mkdir -p "$ROOT/dist"
OUT="$ROOT/dist/$PLUGIN-$VERSION.difypkg"
rm -f "$OUT"
"$CLI" plugin package "$PLUGIN_DIR" -o "$OUT"

# Forbidden: tests, venvs, caches, .env and every .env.<x> except .env.example, key files.
BAD="$(python3 -m zipfile -l "$OUT" | awk 'NR>1 {print $1}' \
  | grep -E '(^|/)(tests/|\.venv/)|(^|/)\.env($|[^.])|(^|/)\.env\.[^/]*$|\.(pem|key)$|__pycache__' \
  | grep -vE '(^|/)\.env\.example$' || true)"
if [ -n "$BAD" ]; then
  echo "package contains forbidden entries:" >&2
  echo "$BAD" >&2
  exit 1
fi
echo "built $OUT ($(stat -c %s "$OUT") bytes)"
