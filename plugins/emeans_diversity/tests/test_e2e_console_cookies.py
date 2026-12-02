"""IN-11: scripts/e2e/console.py saves the session cookie jar owner-only (0600).

The helper is extracted with ast and run in isolation: importing console.py would read .e2e/
state and the cookie jar.
"""

import ast
import http.cookiejar
import os
import stat
from pathlib import Path

import pytest

CONSOLE = Path(__file__).resolve().parents[3] / "scripts" / "e2e" / "console.py"


def _load_save_cookies(cookies: Path):
    if not CONSOLE.exists():
        pytest.skip("scripts/e2e/console.py not in this tree")
    tree = ast.parse(CONSOLE.read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_save_cookies"]
    assert funcs, "_save_cookies not found"
    ns: dict = {
        "os": os,
        "COOKIES": cookies,
        "JAR": http.cookiejar.MozillaCookieJar(str(cookies)),
    }
    code = compile(ast.Module(body=funcs, type_ignores=[]), str(CONSOLE), "exec")
    exec(code, ns)  # noqa: S102 - repo-controlled helper function only, no module side effects
    return ns["_save_cookies"]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_new_jar_is_owner_only(tmp_path):
    old = os.umask(0o022)
    try:
        cookies = tmp_path / "state" / "cookies.txt"
        _load_save_cookies(cookies)()
    finally:
        os.umask(old)
    assert _mode(cookies) == 0o600
    assert _mode(cookies.parent) == 0o700
    assert cookies.read_text().startswith("# Netscape HTTP Cookie File")


def test_existing_world_readable_jar_is_tightened(tmp_path):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("")
    cookies.chmod(0o644)
    _load_save_cookies(cookies)()
    assert _mode(cookies) == 0o600
