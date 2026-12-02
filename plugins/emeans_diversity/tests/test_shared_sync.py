"""Drift check of the generated shared-client copies."""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "sync_shared.py"

pytestmark = pytest.mark.skipif(
    not (REPO / "shared").is_dir() or not SCRIPT.is_file(),
    reason="plugin extracted without the repo's shared/ and scripts/",
)


def test_repo_copies_in_sync():
    res = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stdout + res.stderr
