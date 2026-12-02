#!/usr/bin/env bash
# Reproduce the Dify Marketplace "Check Plugin Install" step for a built package.
# Usage: scripts/marketplace_install_check.sh dist/<plugin>-<version>.difypkg [...]
#
# Same steps as langgenius/dify-plugins .github/workflows/pre-check-plugin.yaml: unpack the
# package, install its requirements.txt into a fresh Python 3.12 venv, start the plugin with
# INSTALL_METHOD=serverless on port 8080 and run the toolkit's test-plugin-install.py, which passes
# when the plugin serves HTTP within 20 s. The test script is downloaded at a pinned commit and
# its sha256 is checked before it runs (the toolkit repo has no license, so it is not vendored).
# Needs: uv, curl, unzip, and port 8080 (the test hardcodes it). When 8080 is taken, the test runs
# in a private network namespace (`unshare -rn`) instead. No GPU, no sidecar, no Dify.
set -euo pipefail

TOOLKIT_SHA="83ee707c1dde758678f94a311f15b42d74f8c402"
TEST_SHA256="2be4bc912d4999c03bf71681fc64c1e6192ae96e4ba7f7a2f011d2bc4c966255"
TEST_URL="https://raw.githubusercontent.com/langgenius/dify-marketplace-toolkit/$TOOLKIT_SHA/validator/test-plugin-install.py"
PYTHON="${MARKETPLACE_PYTHON:-3.12}"

if [ "$#" -eq 0 ]; then
  echo "usage: $0 dist/<plugin>-<version>.difypkg [...]" >&2
  exit 2
fi
NETNS=()
if (exec 3<>/dev/tcp/127.0.0.1/8080) 2>/dev/null; then
  if unshare -rn true 2>/dev/null; then
    echo "port 8080 is in use; running the test in a private network namespace"
    NETNS=(unshare -rn sh -c 'ip link set lo up && exec "$@"' sh)
  else
    echo "port 8080 is in use and unshare is unavailable; free the port" >&2
    exit 2
  fi
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/toolkit"
curl -fsSL -o "$WORK/toolkit/test-plugin-install.py" "$TEST_URL"
if ! echo "$TEST_SHA256  $WORK/toolkit/test-plugin-install.py" | sha256sum -c --quiet - >/dev/null 2>&1; then
  echo "test-plugin-install.py sha256 mismatch (expected $TEST_SHA256)" >&2
  exit 1
fi

rc=0
for pkg in "$@"; do
  name="$(basename "$pkg" .difypkg)"
  dir="$WORK/$name"
  echo "== $name"
  mkdir -p "$dir/pkg"
  unzip -q "$pkg" -d "$dir/pkg"
  if [ ! -f "$dir/pkg/requirements.txt" ]; then
    echo "no requirements.txt: the Marketplace would skip this test" >&2
    rc=1
    continue
  fi
  uv venv -q --python "$PYTHON" "$dir/.venv"
  VIRTUAL_ENV="$dir/.venv" uv pip install -q -r "$dir/pkg/requirements.txt" requests packaging
  if (
    cd "$dir"
    # shellcheck disable=SC1091
    source .venv/bin/activate
    INSTALL_METHOD=serverless SERVERLESS_PORT=8080 SERVERLESS_HOST=0.0.0.0 \
      "${NETNS[@]}" timeout 300 python3 "$WORK/toolkit/test-plugin-install.py" -d pkg
  ); then
    echo "PASS $name"
  else
    echo "FAIL $name" >&2
    rc=1
  fi
done
exit "$rc"
