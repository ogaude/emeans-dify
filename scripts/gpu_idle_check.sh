#!/usr/bin/env bash
# Exit 0 only when the GPU is provably idle: rocm-smi succeeds, reports no KFD processes, and
# every GPU shows use and VRAM allocation below the thresholds. Fails closed: any other state
# (rocm-smi missing or failing, unknown output format, a line that cannot be parsed) exits
# non-zero, so callers such as `benchmarks/run.py --pre-cell` never start GPU work on doubt.
# Read-only: runs rocm-smi status queries and starts no GPU workload.
#
# Exit codes: 0 idle, 1 busy, 2 rocm-smi missing, 3 rocm-smi failed or output not recognised.
# Thresholds (integer percent, env): GPU_IDLE_MAX_USE_PCT (default 10),
# GPU_IDLE_MAX_VRAM_PCT (default 10).
# GPU_IDLE_DEVICE (optional, GPU index as rocm-smi numbers it): check only that card's use and
# VRAM lines (`rocm-smi -d <index>`), so a second or integrated GPU that reports N/A does not
# block the run. Unset: every GPU is checked. An index rocm-smi does not report fails closed
# (exit 3). KFD processes are listed system-wide and cannot be tied to a card here, so any KFD
# process still means busy, also with GPU_IDLE_DEVICE set.
set -euo pipefail

max_use=${GPU_IDLE_MAX_USE_PCT:-10}
max_vram=${GPU_IDLE_MAX_VRAM_PCT:-10}
device=${GPU_IDLE_DEVICE:-}
for v in "$max_use" "$max_vram"; do
  if ! [[ "$v" =~ ^[0-9]+$ ]]; then
    echo "invalid threshold '$v' (integer percent expected)" >&2
    exit 3
  fi
done
smi_args=(--showuse --showmemuse --showpids)
gpu_label='GPU\[[0-9]+\]'
if [ -n "$device" ]; then
  if ! [[ "$device" =~ ^[0-9]+$ ]]; then
    echo "invalid GPU_IDLE_DEVICE '$device' (GPU index expected)" >&2
    exit 3
  fi
  smi_args=(-d "$device" "${smi_args[@]}")
  gpu_label="GPU\\[$device\\]"
fi

if ! command -v rocm-smi >/dev/null 2>&1; then
  echo "rocm-smi not found; cannot prove the GPU is idle" >&2
  exit 2
fi

if ! out=$(rocm-smi "${smi_args[@]}" 2>&1); then
  echo "$out"
  echo "rocm-smi failed; cannot prove the GPU is idle" >&2
  exit 3
fi
echo "$out"

# check_pct LABEL_REGEX MAX NAME: every matching line must end in a number below MAX.
# Returns 0 when all are below, 1 when one is at or above, 3 when no line or an unparsable line.
check_pct() {
  local label=$1 max=$2 name=$3 lines line pct
  lines=$(grep -Ei "$label" <<<"$out" || true)
  if [ -z "$lines" ]; then
    echo "no '$name' line in rocm-smi output; unknown format, cannot prove the GPU is idle" >&2
    return 3
  fi
  while IFS= read -r line; do
    if ! pct=$(grep -Eo '[0-9]+(\.[0-9]+)?[[:space:]]*$' <<<"$line"); then
      echo "cannot parse '$name' line: $line" >&2
      return 3
    fi
    pct=${pct%%[[:space:]]*}
    pct=${pct%%.*}
    if [ "$pct" -ge "$max" ]; then
      echo "GPU busy: $name $pct% >= $max%" >&2
      return 1
    fi
  done <<<"$lines"
  return 0
}

if ! grep -qi "No KFD PIDs currently running" <<<"$out"; then
  if grep -Eqi "KFD process|PID +PROCESS NAME" <<<"$out"; then
    echo "GPU busy: KFD process listed" >&2
    exit 1
  fi
  echo "no KFD process status in rocm-smi output; cannot prove the GPU is idle" >&2
  exit 3
fi

rc=0
check_pct "^$gpu_label.*GPU use \(%\)" "$max_use" "GPU use (%)" || rc=$?
[ "$rc" -eq 0 ] || exit "$rc"
check_pct "^$gpu_label.*GPU Memory Allocated \(VRAM%\)" "$max_vram" "GPU Memory Allocated (VRAM%)" || rc=$?
[ "$rc" -eq 0 ] || exit "$rc"

echo "GPU idle"
