"""WR-04: scripts/e2e/console.py masks secrets before truncating, including JSON-escaped forms.

The helpers are extracted with ast and run in isolation: importing console.py would read .e2e/
state and the cookie jar.
"""

import ast
import json
from pathlib import Path

import pytest

CONSOLE = Path(__file__).resolve().parents[3] / "scripts" / "e2e" / "console.py"
HELPERS = ("_clip", "_mask", "_masked_clip")


@pytest.fixture(scope="module")
def console():
    if not CONSOLE.exists():
        pytest.skip("scripts/e2e/console.py not in this tree")
    source = CONSOLE.read_text()
    tree = ast.parse(source)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    ns: dict = {"json": json}
    code = compile(ast.Module(body=funcs, type_ignores=[]), str(CONSOLE), "exec")
    exec(code, ns)  # noqa: S102 - repo-controlled helper functions only, no module side effects
    ns["__source__"] = source
    return ns


SECRET = "sk-Very-Secret-Value-0123456789"


@pytest.mark.parametrize("cut", range(1, len(SECRET)))
def test_secret_straddling_the_limit_is_not_printed(console, cut):
    limit = 600
    message = "x" * (limit - cut) + SECRET + " tail"
    out = console["_masked_clip"](message, [SECRET], limit)
    assert SECRET[:cut] not in out
    assert len(out) <= limit


def test_json_escaped_secret_in_dict_body_is_masked(console):
    secret = 'k"\\é-123'
    body = {"error": f"bad key {secret}"}
    out = console["_masked_clip"](body, [secret], 600)
    assert json.dumps(secret)[1:-1] not in out and secret not in out
    assert "***" in out


def test_call_sites_mask_before_clipping(console):
    assert "_mask(_clip(" not in console["__source__"]
