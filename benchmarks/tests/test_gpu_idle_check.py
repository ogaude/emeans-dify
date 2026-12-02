"""scripts/gpu_idle_check.sh against a fake rocm-smi (CPU only, no GPU touched)."""

import os
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "gpu_idle_check.sh"

TWO_GPUS = """\
GPU[0]\t\t: GPU use (%): {use0}
GPU[1]\t\t: GPU use (%): N/A
GPU[0]\t\t: GPU Memory Allocated (VRAM%): {vram0}
GPU[1]\t\t: GPU Memory Allocated (VRAM%): N/A
{kfd}
"""
NO_KFD = "No KFD PIDs currently running"


def _fake_smi(tmp_path: Path, use0: int = 0, vram0: int = 0, kfd: str = NO_KFD) -> Path:
    """A rocm-smi that prints the two-GPU output, filtered to one card when given `-d N`."""
    out = TWO_GPUS.format(use0=use0, vram0=vram0, kfd=kfd)
    (tmp_path / "out.txt").write_text(out)
    smi = tmp_path / "rocm-smi"
    smi.write_text(
        "#!/usr/bin/env bash\n"
        f'out="{tmp_path}/out.txt"\n'
        'if [ "$1" = "-d" ]; then\n'
        '  grep -E "^GPU\\[$2\\]|KFD" "$out" || echo "WARNING: No such device card$2"\n'
        'else cat "$out"; fi\n'
    )
    smi.chmod(smi.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def _run(bindir: Path, **env: str) -> int:
    full = {k: v for k, v in os.environ.items() if not k.startswith("GPU_IDLE_")}
    full |= {"PATH": f"{bindir}:{os.environ['PATH']}", **env}
    proc = subprocess.run(["bash", str(SCRIPT)], check=False, env=full, capture_output=True)
    return proc.returncode


def test_all_gpus_fails_closed_on_na_card(tmp_path):
    assert _run(_fake_smi(tmp_path)) == 3


def test_device_checks_only_that_card(tmp_path):
    assert _run(_fake_smi(tmp_path), GPU_IDLE_DEVICE="0") == 0


@pytest.mark.parametrize("use0,vram0", [(50, 0), (0, 10)])
def test_device_busy(tmp_path, use0, vram0):
    assert _run(_fake_smi(tmp_path, use0=use0, vram0=vram0), GPU_IDLE_DEVICE="0") == 1


def test_device_kfd_process_still_busy(tmp_path):
    kfd = "KFD process information:\nPID   PROCESS NAME  GPU(s)\n1234  python  1"
    assert _run(_fake_smi(tmp_path, kfd=kfd), GPU_IDLE_DEVICE="0") == 1


@pytest.mark.parametrize("device", ["5", "x", "-1"])
def test_device_unknown_or_invalid_fails_closed(tmp_path, device):
    assert _run(_fake_smi(tmp_path), GPU_IDLE_DEVICE=device) == 3
