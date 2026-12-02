#!/usr/bin/env python3
"""Publish and run a knowledge pipeline on a fixture, then report documents and node results.

Usage:
  run_pipeline.py import DSL NAME            import a DSL (confirms a pending import); prints pipeline and dataset ids
  run_pipeline.py run PIPELINE_ID FIXTURE [INPUTS_JSON]   publish, upload FIXTURE, run, wait for indexing, print the outcome
  run_pipeline.py outputs PIPELINE_ID [KEY ...]            print every output of the e-means node of the latest run
                                                           (report/clusters entries are clipped; KEY limits the keys)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console as c  # noqa: E402

START_NODE = "1750836380067"  # the local-file datasource node of the templates


def import_dsl(dsl: str, name: str) -> dict:
    _, body = c.call(
        "POST",
        "/rag/pipelines/imports",
        {"mode": "yaml-content", "yaml_content": Path(dsl).read_text(), "name": name},
        ok=(200, 202, 400, 500),
    )
    if body.get("status") == "pending":
        print("import pending (dependency check), confirming:", c._clip(body, 300))
        _, body = c.call("POST", f"/rag/pipelines/imports/{body['id']}/confirm", None, ok=(200, 400, 500))
    print(json.dumps(body)[:600])
    return body


def run(pipeline_id: str, fixture: str, inputs: dict) -> None:
    status, body = c.call(
        "POST",
        f"/rag/pipelines/{pipeline_id}/workflows/publish",
        {"marked_name": "", "marked_comment": ""},
        ok=(200, 400, 500),
    )
    print("publish", status, c._clip(body, 200))
    path = Path(fixture)
    payload, ctype = c._multipart("file", path.name, path.read_bytes())
    _, info = c.call("POST", "/files/upload?source=datasets", raw=payload, headers={"Content-Type": ctype})
    ds_info = {
        "related_id": info["id"],
        "name": info["name"],
        "extension": info["extension"],
        "size": info["size"],
        "mime_type": info["mime_type"],
        "transfer_method": "local_file",
        "url": "",
    }
    status, body = c.call(
        "POST",
        f"/rag/pipelines/{pipeline_id}/workflows/published/run",
        {
            "inputs": inputs,
            "datasource_type": "local_file",
            "datasource_info_list": [ds_info],
            "start_node_id": START_NODE,
            "is_preview": False,
            "response_mode": "blocking",
        },
        ok=(200, 400, 500),
    )
    print("run", status, c._clip(body, 400))
    dataset_id = body.get("dataset", {}).get("id") if isinstance(body, dict) else None
    if dataset_id:
        for _ in range(60):
            _, docs = c.call("GET", f"/datasets/{dataset_id}/documents")
            rows = docs["data"]
            if rows and all(d["indexing_status"] in ("completed", "error") for d in rows):
                break
            time.sleep(5)
        print("documents:", [(d["name"], d["indexing_status"], d.get("error"), d.get("word_count")) for d in rows])
        _, segs = c.call("GET", f"/datasets/{dataset_id}/documents/{rows[0]['id']}/segments?limit=1")
        print("segments total:", segs.get("total"))
    _, runs = c.call("GET", f"/rag/pipelines/{pipeline_id}/workflow-runs?limit=1")
    for r in runs["data"][:1]:
        print("workflow-run", r["id"], r["status"], r.get("error"))
        _, nodes = c.call("GET", f"/rag/pipelines/{pipeline_id}/workflow-runs/{r['id']}/node-executions")
        for e in nodes["data"]:
            print(" node", e["node_type"], e["title"], e["status"], (e.get("error") or "")[:400])
            if "e-means" in e["title"] and e.get("outputs"):
                out = e["outputs"]
                text = out.get("text") if isinstance(out, dict) else None
                print("   text:", text)
                report = out.get("report") if isinstance(out, dict) else None
                print("   report:", json.dumps(report)[:1500])


def show_outputs(pipeline_id: str, keys: list[str]) -> None:
    _, runs = c.call("GET", f"/rag/pipelines/{pipeline_id}/workflow-runs?limit=1")
    run_id = runs["data"][0]["id"]
    _, nodes = c.call("GET", f"/rag/pipelines/{pipeline_id}/workflow-runs/{run_id}/node-executions")
    for e in nodes["data"]:
        if "e-means" not in e["title"]:
            continue
        out = e.get("outputs") or {}
        print("node", e["title"], e["status"], "output keys:", sorted(out))
        for key in keys or sorted(out):
            if key in out:
                print(f"--- {key}")
                print(json.dumps(out[key], ensure_ascii=False)[:2500])


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "import":
        import_dsl(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "outputs":
        show_outputs(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]) if len(sys.argv) > 4 else {})
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
