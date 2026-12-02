import re
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


MANIFEST = load("manifest.yaml")
PROVIDER = load("provider/emeans_diversity.yaml")
FORM = PROVIDER["model_credential_schema"]["credential_form_schemas"]
BY_VAR = {f["variable"]: f for f in FORM}

I18N_KEYS = {"label", "description", "help", "placeholder"}
EXPECTED_VARS = {
    "sidecar_url",
    "api_key",
    "embedding_protocol",
    "embedding_url",
    "embedding_model",
    "embedding_api_key",
    "query_prefix",
    "doc_prefix",
    "method",
    "lambda",
    "cluster_count",
    "fill",
    "timeout",
    "max_candidates",
    "upstream_protocol",
    "upstream_url",
    "upstream_model",
    "upstream_api_key",
}


def i18n_objects(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}.{k}"
            if k in I18N_KEYS and isinstance(v, dict):
                yield p, v
            else:
                yield from i18n_objects(v, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from i18n_objects(v, f"{path}[{i}]")


def test_manifest_fields():
    m = MANIFEST
    assert m["author"] == "ogaude" and m["name"] == "emeans_diversity"
    assert str(m["version"]) == "0.1.2" and m["type"] == "plugin"
    assert m["meta"]["runner"] == {"language": "python", "version": "3.12", "entrypoint": "main"}
    assert m["meta"]["minimum_dify_version"] == "1.9.0"
    assert m["tags"] == ["rag"]
    assert m["resource"]["memory"] == 268435456
    assert "permission" not in m["resource"]
    assert m["plugins"]["models"] == ["provider/emeans_diversity.yaml"]
    assert m["privacy"] == "PRIVACY.md"
    assert (ROOT / "_assets" / m["icon"]).is_file()


def test_provider_declaration():
    assert PROVIDER["configurate_methods"] == ["customizable-model"]
    assert PROVIDER["supported_model_types"] == ["rerank"]
    py = PROVIDER["extra"]["python"]
    assert py["provider_source"] == "provider/emeans_diversity.py"
    assert (ROOT / py["provider_source"]).is_file()
    assert py["model_sources"] == ["models/rerank/rerank.py"]


@pytest.mark.parametrize("doc", [MANIFEST, PROVIDER], ids=["manifest", "provider"])
def test_i18n_has_en_and_zh(doc):
    found = list(i18n_objects(doc))
    assert found
    for path, obj in found:
        assert "en_US" in obj and "zh_Hans" in obj, path


def test_variable_set():
    names = [f["variable"] for f in FORM]
    assert list(dict.fromkeys(names)) == list(BY_VAR)
    assert set(BY_VAR) == EXPECTED_VARS


def test_form_types_and_show_on():
    for f in FORM:
        assert f["type"] in {"text-input", "secret-input", "select", "radio", "switch"}
        for cond in f.get("show_on", []):
            assert cond["variable"] in BY_VAR, f["variable"]
        if "default" in f:
            assert isinstance(f["default"], str)
        if f["type"] == "select":
            values = [o["value"] for o in f["options"]]
            assert f["default"] in values if "default" in f else True
            for o in f["options"]:
                assert {"en_US", "zh_Hans"} <= set(o["label"])


def test_form_contract():
    assert BY_VAR["api_key"]["type"] == "secret-input" and BY_VAR["api_key"]["required"]
    assert BY_VAR["embedding_api_key"]["type"] == "secret-input"
    assert BY_VAR["embedding_protocol"]["default"] == "openai"
    assert [o["value"] for o in BY_VAR["embedding_protocol"]["options"]] == ["openai", "tei"]
    assert BY_VAR["method"]["default"] == "cluster"
    assert [o["value"] for o in BY_VAR["method"]["options"]] == ["cluster", "mmr"]
    assert [o["value"] for o in BY_VAR["fill"]["options"]] == ["relevance", "round_robin"]
    assert BY_VAR["fill"]["default"] == "relevance"
    assert BY_VAR["lambda"]["default"] == "0.5" and BY_VAR["lambda"]["type"] == "text-input"
    assert BY_VAR["timeout"]["default"] == "10" and BY_VAR["max_candidates"]["default"] == "100"
    assert BY_VAR["cluster_count"]["type"] == "text-input"
    assert BY_VAR["embedding_model"]["show_on"] == [
        {"variable": "embedding_protocol", "value": "openai"}
    ]
    assert BY_VAR["lambda"]["show_on"] == [{"variable": "method", "value": "mmr"}]
    assert BY_VAR["cluster_count"]["show_on"] == [{"variable": "method", "value": "cluster"}]
    assert BY_VAR["fill"]["show_on"] == [{"variable": "method", "value": "cluster"}]


def test_difyignore():
    lines = (ROOT / ".difyignore").read_text().split()
    for want in ("tests/", ".env", ".venv/", "__pycache__/", "*.difypkg"):
        assert want in lines
    assert "uv.lock" not in lines


def test_upstream_fields():
    def entries(var):
        return [f for f in FORM if f["variable"] == var]

    def shows(f):
        return [c["value"] for c in f["show_on"]]

    assert BY_VAR["upstream_protocol"]["default"] == "none"
    assert [o["value"] for o in BY_VAR["upstream_protocol"]["options"]] == ["none", "cohere", "tei"]
    urls = entries("upstream_url")
    assert [shows(f) for f in urls] == [["cohere"], ["tei"]]
    keys = entries("upstream_api_key")
    assert [shows(f) for f in keys] == [["cohere"], ["tei"]]
    assert all(f["type"] == "secret-input" for f in keys)
    (model,) = entries("upstream_model")
    assert shows(model) == ["cohere"]
    for f in urls + keys + [model]:
        assert f["show_on"][0]["variable"] == "upstream_protocol" and not f["required"]


def test_manifest_contact():
    contact = MANIFEST["contact"]
    assert re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", contact)
    assert contact == "ogaude.code@proton.me"


def test_runtime_dependency_ranges():
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "dependencies"
    ]
    (dify,) = [d for d in deps if d.startswith("dify_plugin")]
    assert ">=" in dify and "<" in dify and "~=" not in dify
    for dep in deps:
        assert "<" in dep and "~=" not in dep, dep
