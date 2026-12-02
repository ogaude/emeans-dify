#!/usr/bin/env python3
"""Re-point an exported knowledge-pipeline DSL at an installed emeans_tools plugin.

Usage:
  uv run --project plugins/emeans_tools python scripts/e2e/repoint_pipeline.py IN OUT \
      --uid <plugin_unique_identifier> [--level parent|child|none] [--max-chunks 2000]

For every tool node of provider `ogaude/emeans_tools/emeans` it sets the form values in
`tool_configurations` (where Dify keeps form parameters): `max_chunks`, and `dedup_level` on the
parent-child tool. It also rewrites the `dependencies` entry for the plugin. Every changed field is
printed; the script fails when no e-means node is found.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROVIDER = "ogaude/emeans_tools/emeans"
PLUGIN_PREFIX = "ogaude/emeans_tools:"
TOOLS_DIR = Path(__file__).resolve().parents[2] / "plugins" / "emeans_tools" / "tools"
LANGS = ("ja_JP", "pt_BR", "zh_Hans")
CLUSTER_ONLY = {"mode", "representative", "r", "cluster_size", "k"}
DEDUP_ONLY = {"threshold", "dedup_level", "method"}
NODE_LABELS = {
    "emeans_cluster": "e-means Cluster",
    "emeans_cluster_parent_child": "e-means Cluster (parent-child)",
    "emeans_dedup": "e-means Dedup",
    "emeans_dedup_parent_child": "e-means Dedup (parent-child)",
}


def _i18n(value):
    value = dict(value or {})
    base = value.get("en_US", "")
    for lang in LANGS:
        value.setdefault(lang, base)
    return value


def param_schemas(tool_name: str) -> list[dict]:
    """The editor's paramSchemas for a tool, built from the tool yaml so the panel shows every field."""
    spec = yaml.safe_load((TOOLS_DIR / f"{tool_name}.yaml").read_text(encoding="utf-8"))
    out = []
    for p in spec["parameters"]:
        out.append(
            {
                "auto_generate": None,
                "default": p.get("default"),
                "form": p.get("form", "llm"),
                "human_description": _i18n(p.get("human_description")),
                "input_schema": None,
                "label": _i18n(p.get("label")),
                "llm_description": p.get("llm_description", ""),
                "max": p.get("max"),
                "min": p.get("min"),
                "multiple": bool(p.get("multiple", False)),
                "name": p["name"],
                "options": [
                    {"label": _i18n(o.get("label")), "value": o["value"]} for o in p.get("options", [])
                ],
                "placeholder": None,
                "precision": None,
                "required": bool(p.get("required", False)),
                "scope": p.get("scope"),
                "template": None,
                "type": p["type"],
            }
        )
    return out


def output_schema(tool_name: str, previous: dict) -> dict:
    """Output schema from the tool yaml; the structure `$ref` stays inlined as in the exported DSLs."""
    spec = yaml.safe_load((TOOLS_DIR / f"{tool_name}.yaml").read_text(encoding="utf-8"))
    props = {}
    old = (previous or {}).get("properties", {})
    for name, schema in spec.get("output_schema", {}).get("properties", {}).items():
        if "$ref" in schema and "result" in old:
            props[name] = old["result"]
        else:
            props[name] = schema
    return {"type": "object", "properties": props}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--uid", required=True, help="plugin_unique_identifier of the installed package")
    parser.add_argument("--level", choices=["parent", "child", "none"], default="none")
    parser.add_argument("--max-chunks", type=int, default=2000)
    parser.add_argument("--tool", help="switch the e-means node to this tool (e.g. emeans_cluster)")
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="form value written to tool_configurations"
    )
    args = parser.parse_args()
    # Refuse before touching any file: an empty or foreign identifier would be written in place
    # into the committed DSLs.
    if not args.uid.startswith(PLUGIN_PREFIX) or len(args.uid) == len(PLUGIN_PREFIX):
        parser.error(f"--uid must start with {PLUGIN_PREFIX} and name an installed version, got {args.uid!r}")

    with open(args.src, encoding="utf-8") as handle:
        dsl = yaml.safe_load(handle)

    changed = 0
    for dep in dsl.get("dependencies", []):
        value = dep.get("value", {})
        old = value.get("plugin_unique_identifier", "")
        if dep.get("type") == "package" and old.startswith(PLUGIN_PREFIX):
            value["plugin_unique_identifier"] = args.uid
            print(f"dependencies: plugin_unique_identifier {old} -> {args.uid}")
            changed += 1

    nodes = dsl["workflow"]["graph"]["nodes"] if "workflow" in dsl else dsl["rag_pipeline"]["workflow"]["graph"]["nodes"]
    for node in nodes:
        data = node.get("data", {})
        if data.get("provider_id") != PROVIDER and data.get("provider_name") != PROVIDER:
            continue
        name = data.get("tool_name")
        conf = data.setdefault("tool_configurations", {})
        if args.tool and args.tool != name:
            print(f"node {node.get('id')}: tool {name} -> {args.tool}")
            name = data["tool_name"] = args.tool
            data["tool_label"] = data["title"] = NODE_LABELS.get(args.tool, args.tool)
            drop = DEDUP_ONLY if "cluster" in args.tool else CLUSTER_ONLY
            for key in sorted(drop & set(conf)):
                del conf[key]
                print(f"node {node.get('id')} ({name}): dropped tool_configurations.{key}")
        data["paramSchemas"] = param_schemas(name)
        data["output_schema"] = output_schema(name, data.get("output_schema"))
        for item in args.set:
            key, _, raw = item.partition("=")
            try:
                value = float(raw) if "." in raw else int(raw)
            except ValueError:
                value = raw
            conf[key] = {"type": "constant", "value": value}
            print(f"node {node.get('id')} ({name}): tool_configurations.{key} = {value!r}")
        conf["max_chunks"] = {"type": "constant", "value": args.max_chunks}
        print(f"node {node.get('id')} ({name}): tool_configurations.max_chunks = {args.max_chunks}")
        if name == "emeans_dedup_parent_child" and args.level != "none":
            conf["dedup_level"] = {"type": "constant", "value": args.level}
            print(f"node {node.get('id')} ({name}): tool_configurations.dedup_level = {args.level}")
        changed += 1

    if not any(
        n.get("data", {}).get("provider_id") == PROVIDER for n in nodes
    ):
        print("no e-means node found", file=sys.stderr)
        return 1

    with open(args.dst, "w", encoding="utf-8") as handle:
        yaml.safe_dump(dsl, handle, sort_keys=False, allow_unicode=True, width=1000)
    print(f"wrote {args.dst} ({changed} changes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
