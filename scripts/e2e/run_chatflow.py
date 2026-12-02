#!/usr/bin/env python3
"""Ask a chatflow a question and print what Knowledge Retrieval (and emeans_diversify, if present) returned.

Usage:
  run_chatflow.py APP_ID "question"

Reads or creates an app API key through the console API (never printed), posts to /v1/chat-messages
in blocking mode, then fetches the workflow run's node executions through the console API and prints,
for the Knowledge Retrieval node and the e-means Diversify node, the result count, a content preview
and the scores (metadata.score, original_score) of each item, plus the diversify report.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console as c  # noqa: E402


def app_key(app_id: str) -> str:
    _, keys = c.call("GET", f"/apps/{app_id}/api-keys")
    if keys.get("data"):
        return keys["data"][0]["token"]
    _, created = c.call("POST", f"/apps/{app_id}/api-keys", {})
    return created["token"]


def chat(key: str, query: str) -> dict:
    body = json.dumps(
        {"inputs": {}, "query": query, "response_mode": "blocking", "user": "e2e", "conversation_id": ""}
    ).encode()
    req = urllib.request.Request(
        f"{c.BASE}/v1/chat-messages",
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as err:
        raise SystemExit(f"chat-messages -> HTTP {err.code}: {err.read().decode()[:600]}") from None


FULL = "--full" in sys.argv
if FULL:
    sys.argv.remove("--full")


def _score(item: dict) -> object:
    meta = item.get("metadata") or {}
    return meta.get("score"), meta.get("original_score")


def show_items(label: str, items: list[dict]) -> None:
    print(f"{label}: {len(items)} items")
    for i, item in enumerate(items):
        score, original = _score(item)
        content = (item.get("content") or "").replace("\n", " ")
        extra = f" original_score={original}" if original is not None else ""
        dataset = (item.get("metadata") or {}).get("dataset_name", "")
        print(f"  [{i}] score={score}{extra} kb={dataset} | {content[:72]}")
        if FULL:
            print(f"      full: {content[:600]}")


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    app_id, query = sys.argv[1], sys.argv[2]
    reply = chat(app_key(app_id), query)
    print("answer chars:", len(reply.get("answer", "")))
    # the console run lists only show editor runs; a published-app run is found through its message
    _, msgs = c.call("GET", f"/apps/{app_id}/chat-messages?conversation_id={reply['conversation_id']}&limit=1")
    run_id = msgs["data"][0]["workflow_run_id"]
    _, run = c.call("GET", f"/apps/{app_id}/workflow-runs/{run_id}")
    print("workflow-run", run_id, run["status"], run.get("error") or "")
    _, nodes = c.call("GET", f"/apps/{app_id}/workflow-runs/{run_id}/node-executions")
    for e in nodes["data"]:
        out = e.get("outputs") or {}
        if e["node_type"] == "knowledge-retrieval":
            # with a rerank model on the node, these items are the rerank model's output
            show_items("knowledge retrieval", out.get("result") or [])
        elif e["node_type"] == "tool":
            print("diversify status:", e["status"], (e.get("error") or "")[:400])
            show_items("diversify result", out.get("result") or [])
            print("text:", out.get("text"))
            print("report:", json.dumps(out.get("report"), ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
