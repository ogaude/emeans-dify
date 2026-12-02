import re
import tomllib
from pathlib import Path

import pytest
import yaml
from dify_plugin.errors.tool import ToolProviderCredentialValidationError

from emeans_tools_lib.client import EmeansClient
from provider import emeans as provider_module
from provider.emeans import EmeansProvider
from tests.fakes import make_mock_transport, make_sidecar_handler

ROOT = Path(__file__).resolve().parent.parent


def load(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


MANIFEST = load("manifest.yaml")
PROVIDER = load("provider/emeans.yaml")
TOOLS = {path: load(path) for path in PROVIDER["tools"]}
TOOL = TOOLS["tools/emeans_dedup.yaml"]

I18N_KEYS = {"label", "description", "human_description", "help", "placeholder"}


def i18n_objects(node, path=""):
    """Yield (path, dict) for every i18n object under label/description/... keys."""
    if isinstance(node, dict):
        for k, v in node.items():
            p = f"{path}.{k}"
            if k in I18N_KEYS and isinstance(v, dict):
                if "human" in v:  # tool description block: {human: {...}, llm: str}
                    yield p + ".human", v["human"]
                else:
                    yield p, v
            else:
                yield from i18n_objects(v, p)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from i18n_objects(v, f"{path}[{i}]")


def test_manifest_fields():
    m = MANIFEST
    assert m["author"] == "ogaude" and m["name"] == "emeans_tools"
    assert str(m["version"]) == "0.1.6" and m["type"] == "plugin"
    assert m["meta"]["runner"] == {"language": "python", "version": "3.12", "entrypoint": "main"}
    assert m["meta"]["minimum_dify_version"] == "1.9.0"
    assert m["tags"] == ["rag"]
    assert m["resource"]["memory"] == 268435456
    assert m["resource"]["permission"] == {
        "model": {"enabled": True, "text_embedding": True, "rerank": True}
    }
    assert m["privacy"] == "PRIVACY.md"
    assert (ROOT / "_assets" / m["icon"]).is_file()


@pytest.mark.parametrize(
    "doc",
    [MANIFEST, PROVIDER, *TOOLS.values()],
    ids=["manifest", "provider", *TOOLS],
)
def test_i18n_has_en_and_zh(doc):
    found = list(i18n_objects(doc))
    assert found
    for path, obj in found:
        assert "en_US" in obj and "zh_Hans" in obj, path


def test_option_labels_are_i18n():
    for tool in TOOLS.values():
        for p in tool["parameters"]:
            for opt in p.get("options", []):
                assert {"en_US", "zh_Hans"} <= set(opt["label"])


def test_tool_parameters_complete():
    for path, tool in TOOLS.items():
        for p in tool["parameters"]:
            for key in (
                "label",
                "human_description",
                "llm_description",
                "type",
                "form",
                "required",
            ):
                assert key in p, (path, p["name"], key)
            assert p["type"] != "any"
        assert "type: any" not in (ROOT / path).read_text()
        assert (ROOT / tool["extra"]["python"]["source"]).is_file()


def params(tool):
    return {p["name"]: p for p in tool["parameters"]}


def test_diversify_rerank_param_scope():
    p = params(TOOLS["tools/emeans_diversify.yaml"])["rerank_model"]
    assert p["type"] == "model-selector" and p["scope"] == "rerank" and not p["required"]


def test_tools_listed_with_schema_refs():
    assert list(TOOLS) == [
        "tools/emeans_dedup.yaml",
        "tools/emeans_dedup_parent_child.yaml",
        "tools/emeans_cluster.yaml",
        "tools/emeans_cluster_parent_child.yaml",
        "tools/emeans_diversify.yaml",
    ]
    general, pc, cluster, cluster_pc, diversify = TOOLS.values()
    assert diversify["output_schema"]["properties"]["result"] == {
        "type": "array",
        "items": {"type": "object"},
        "description": diversify["output_schema"]["properties"]["result"]["description"],
    }
    assert cluster_pc["output_schema"]["properties"]["result"]["$ref"].endswith(
        "/parent_child_structure.json"
    )
    assert "parent_child_chunks" in params(cluster_pc) and "chunks" not in params(cluster_pc)
    assert cluster["output_schema"]["properties"]["result"]["$ref"].endswith(
        "/general_structure.json"
    )
    assert general["output_schema"]["properties"]["result"]["$ref"].endswith(
        "/general_structure.json"
    )
    assert pc["output_schema"]["properties"]["result"]["$ref"].endswith(
        "/parent_child_structure.json"
    )
    assert "chunks" in params(general) and "parent_child_chunks" not in params(general)
    assert "parent_child_chunks" in params(pc) and "chunks" not in params(pc)
    assert "dedup_level" not in params(general)


def test_tool_parameter_defaults():
    for path, tool in TOOLS.items():
        if "dedup" not in path:
            continue
        ps = params(tool)
        mc = ps["max_chunks"]
        assert mc["type"] == "number" and mc["default"] == 2000
        assert mc["min"] == 1 and mc["max"] == 5000
        assert ps["threshold"]["default"] == 0.95
    lvl = params(TOOLS["tools/emeans_dedup_parent_child.yaml"])["dedup_level"]
    assert lvl["type"] == "select" and lvl["default"] == "parent"
    assert [o["value"] for o in lvl["options"]] == ["parent", "child"]


def test_credentials():
    creds = PROVIDER["credentials_for_provider"]
    assert creds["sidecar_url"]["type"] == "text-input" and creds["sidecar_url"]["required"]
    assert creds["sidecar_url"]["placeholder"]["en_US"] == "http://emeans-server:8000"
    assert creds["api_key"]["type"] == "secret-input" and creds["api_key"]["required"]


def test_difyignore():
    lines = (ROOT / ".difyignore").read_text().split()
    for want in ("tests/", ".env", ".venv/", "__pycache__/", "*.difypkg"):
        assert want in lines
    assert "uv.lock" not in lines


def provider_with(monkeypatch, handler):
    transport = make_mock_transport(handler)
    monkeypatch.setattr(
        provider_module,
        "_client_factory",
        lambda c: EmeansClient.from_credentials(c, transport=transport),
    )
    return EmeansProvider()


def test_validation_ok(monkeypatch):
    p = provider_with(monkeypatch, make_sidecar_handler("k"))
    p._validate_credentials({"sidecar_url": "http://emeans-server:8000", "api_key": "k"})


def test_validation_bad_key_does_not_leak(monkeypatch):
    p = provider_with(monkeypatch, make_sidecar_handler("right"))
    with pytest.raises(ToolProviderCredentialValidationError) as ei:
        p._validate_credentials({"sidecar_url": "http://emeans-server:8000", "api_key": "s3cret"})
    assert "API key rejected" in str(ei.value) and "s3cret" not in str(ei.value)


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
