"""Drift check of the generated shared-client copies."""

import shutil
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


def _check(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


def _tree(tmp_path: Path) -> Path:
    shutil.copytree(REPO / "shared", tmp_path / "shared")
    lib = "plugins/emeans_tools/emeans_tools_lib"
    shutil.copytree(REPO / lib, tmp_path / lib, ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def test_repo_copies_in_sync():
    res = _check(REPO)
    assert res.returncode == 0, res.stdout + res.stderr


def test_edited_copy_exits_1_with_diff(tmp_path):
    root = _tree(tmp_path)
    target = root / "plugins/emeans_tools/emeans_tools_lib/client.py"
    target.write_text(target.read_text().replace("DEFAULT_TIMEOUT", "DEFAULT_TIMEOUT2", 1))
    res = _check(root)
    assert res.returncode == 1
    assert "emeans_tools_lib/client.py" in res.stdout


def test_missing_copy_exits_2(tmp_path):
    root = _tree(tmp_path)
    (root / "plugins/emeans_tools/emeans_tools_lib/packing.py").unlink()
    assert _check(root).returncode == 2
