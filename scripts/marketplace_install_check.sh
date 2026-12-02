#!/usr/bin/env bash
# Reproduce the Dify Marketplace pre-check for built packages: the toolkit validator plus the
# "Check Plugin Install" step.
# Usage: scripts/marketplace_install_check.sh dist/<plugin>-<version>.difypkg [...]
#
# For each package it runs the toolkit's validate-difypkg.py (the blocking checks of
# langgenius/dify-plugins .github/workflows/pre-check-plugin.yaml: manifest metadata, package
# contents and dependencies, secrets, binaries, vulnerabilities, ...), then unpacks the package,
# installs its requirements.txt into a fresh Python 3.12 venv, starts the plugin with
# INSTALL_METHOD=serverless on port 8080 and runs test-plugin-install.py, which passes when the
# plugin serves HTTP within 20 s. The toolkit is fetched at a pinned commit and verified with
# `git rev-parse HEAD` before anything runs (the toolkit repo has no license, so it is not
# vendored). Needs: uv, git, unzip, jq, network (GitHub, OSV, PyPI) and port 8080 (the test
# hardcodes it); when 8080 is taken the test runs in a private network namespace (`unshare -rn`).
# The validator needs `yq`; when it is absent a pinned `uv tool run` shim of the PyPI yq is used.
# No GPU, no sidecar, no Dify.
set -euo pipefail

TOOLKIT_SHA="83ee707c1dde758678f94a311f15b42d74f8c402"
TOOLKIT_URL="https://github.com/langgenius/dify-marketplace-toolkit.git"
YQ_PIN="4.4.5"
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
mkdir -p "$WORK/toolkit" "$WORK/bin"
git -C "$WORK/toolkit" init -q
git -C "$WORK/toolkit" fetch -q --depth 1 "$TOOLKIT_URL" "$TOOLKIT_SHA"
git -C "$WORK/toolkit" checkout -q FETCH_HEAD
if [ "$(git -C "$WORK/toolkit" rev-parse HEAD)" != "$TOOLKIT_SHA" ]; then
  echo "toolkit checkout is not commit $TOOLKIT_SHA" >&2
  exit 1
fi
if ! command -v yq >/dev/null 2>&1; then
  printf '#!/bin/sh\nexec uv tool run --from yq==%s yq "$@"\n' "$YQ_PIN" >"$WORK/bin/yq"
  chmod +x "$WORK/bin/yq"
  export PATH="$WORK/bin:$PATH"
fi

rc=0
for pkg in "$@"; do
  name="$(basename "$pkg" .difypkg)"
  dir="$WORK/$name"
  echo "== $name"
  if python3 "$WORK/toolkit/validator/validate-difypkg.py" "$pkg" \
    --toolkit-dir "$WORK/toolkit" --output-dir "$dir/validate"; then
    echo "VALIDATE PASS $name"
  else
    echo "VALIDATE FAIL $name" >&2
    rc=1
    continue
  fi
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
      "${NETNS[@]}" timeout 300 python3 "$WORK/toolkit/validator/test-plugin-install.py" -d pkg
  ); then
    echo "PASS $name"
  else
    echo "FAIL $name" >&2
    rc=1
  fi
done
exit "$rc"
