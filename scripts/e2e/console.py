#!/usr/bin/env python3
"""Console-API helper for the local Dify E2E stack (stdlib only).

Secrets (admin password, sidecar key) are read from the environment, never printed.
Session cookies are kept in .e2e/cookies.txt (gitignored).

Subcommands:
  setup | login | status
  upload-install <pkg>          install a local .difypkg and wait for the task
  list-plugins                  print plugin_id and plugin_unique_identifier of installed plugins
  uninstall <plugin_id_prefix>  uninstall an installed plugin by unique-identifier prefix
  set-tool-credentials <provider> --url URL [--key-env NAME] [--name NAME]
  import-pipeline <dsl.yml>     create a knowledge pipeline dataset from DSL
  export-pipeline <id> <out.yml>
  import-app <dsl.yml> <name>   import a chatflow/app DSL (confirms a pending import); prints the app id
  export-app <app_id> <out.yml> export an app DSL without secrets
  set-model-credentials <provider> --model NAME --type rerank --creds-json JSON [--validate-only]
  hit-test <dataset_id> --query Q --top-k N [--method M] [--rerank-provider P --rerank-model M]
  create-dataset <name> [--embedding-model M --embedding-provider P]   create (or reuse by name) a high-quality knowledge base
  dataset-api-key <dataset_id> <env_out>   create a Dataset API key scoped to that one knowledge base; raw key goes only to env_out
  install-marketplace <plugin_id>          install the latest Marketplace build of a plugin (for example langgenius/huggingface_tei)
  kb-upload <dataset_id> <file> --name N   add a text document through the Dataset (service) API; key from DIFY_DATASET_API_KEY
  kb-state <dataset_id> [--json out]       print every document and segment with its enabled flag (service API)
  patch-kr-node <app_id> --datasets ID1,ID2 (--rerank-provider P --rerank-model M | --no-rerank) --top-k N [--publish]
"""

from __future__ import annotations

import argparse
import base64
import http.cookiejar
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".e2e"
COOKIES = STATE / "cookies.txt"
ADMIN_EMAIL = "e2e@example.com"


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


_load_env_file(STATE / "secrets.env")
_load_env_file(STATE / "ports.env")
BASE = os.environ.get("E2E_CONSOLE_URL") or f"http://127.0.0.1:{os.environ.get('NGINX_PORT', '18580')}"
API = f"{BASE}/console/api"

JAR = http.cookiejar.MozillaCookieJar(str(COOKIES))
if COOKIES.exists():
    JAR.load(ignore_discard=True, ignore_expires=True)
OPENER = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(JAR))


def _csrf() -> str | None:
    for cookie in JAR:
        if cookie.name in ("csrf_token", "__Host-csrf_token"):
            return cookie.value
    return None


def _save_cookies() -> None:
    """Save the jar owner-only: it holds a remember-me admin session."""
    COOKIES.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.close(os.open(COOKIES, os.O_WRONLY | os.O_CREAT, 0o600))
    os.chmod(COOKIES, 0o600)  # also tightens a jar written earlier with the default umask
    JAR.save(ignore_discard=True, ignore_expires=True)


def call(method: str, path: str, body=None, *, raw: bytes | None = None, headers=None, ok=(200, 201)):
    """Perform a request; return (status, parsed JSON or text)."""
    data = raw
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode()
        hdrs["Content-Type"] = "application/json"
    token = _csrf()
    if token:
        hdrs["X-CSRF-Token"] = token
    req = urllib.request.Request(f"{API}{path}", data=data, headers=hdrs, method=method)
    try:
        with OPENER.open(req, timeout=120) as resp:
            status, text = resp.status, resp.read().decode()
    except urllib.error.HTTPError as err:
        status, text = err.code, err.read().decode()
    _save_cookies()
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = text
    if status not in ok:
        raise SystemExit(f"{method} {path} -> HTTP {status}: {_clip(parsed)}")
    return status, parsed


def _clip(value, limit: int | None = 1500) -> str:
    return (value if isinstance(value, str) else json.dumps(value))[:limit]


def _multipart(field: str, filename: str, content: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    head = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
        f"filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
    ).encode()
    return head + content + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def cmd_status(_args) -> None:
    status, body = call("GET", "/setup")
    print(status, body)


def cmd_setup(_args) -> None:
    password = os.environ["E2E_ADMIN_PASSWORD"]
    call("POST", "/setup", {"email": ADMIN_EMAIL, "name": "e2e", "password": password})
    print("setup done")


def cmd_login(_args) -> None:
    password = os.environ["E2E_ADMIN_PASSWORD"]
    encoded = base64.b64encode(password.encode()).decode()
    call("POST", "/login", {"email": ADMIN_EMAIL, "password": encoded, "remember_me": True})
    print("login ok")


def _wait_install_task(task_id: str) -> None:
    for _ in range(120):
        _, body = call("GET", f"/workspaces/current/plugin/tasks/{task_id}")
        task = body["task"]
        state = task.get("status")
        if state == "success":
            print("install success")
            return
        if state == "failed":
            print(json.dumps(task.get("plugins", task), indent=2)[:4000])
            raise SystemExit("install failed (daemon message above)")
        time.sleep(3)
    raise SystemExit("install task did not finish in time")


def cmd_upload_install(args) -> None:
    pkg = Path(args.pkg)
    payload, ctype = _multipart("pkg", pkg.name, pkg.read_bytes())
    _, up = call("POST", "/workspaces/current/plugin/upload/pkg", raw=payload, headers={"Content-Type": ctype})
    identifier = up["unique_identifier"]
    print("uploaded:", identifier)
    _, inst = call("POST", "/workspaces/current/plugin/install/pkg", {"plugin_unique_identifiers": [identifier]})
    if inst.get("all_installed"):
        print("already installed")
        return
    _wait_install_task(inst["task_id"])


def cmd_list_plugins(_args) -> None:
    _, body = call("GET", "/workspaces/current/plugin/list?page=1&page_size=100")
    for plugin in body.get("plugins", []):
        print(plugin.get("plugin_id"), plugin.get("plugin_unique_identifier"))


def cmd_uninstall(args) -> None:
    _, body = call("GET", "/workspaces/current/plugin/list?page=1&page_size=100")
    for plugin in body.get("plugins", []):
        if plugin.get("plugin_unique_identifier", "").startswith(args.prefix):
            call("POST", "/workspaces/current/plugin/uninstall", {"plugin_installation_id": plugin["id"]})
            print("uninstalled", plugin["plugin_unique_identifier"])
            return
    raise SystemExit(f"no installed plugin starts with {args.prefix}")


def cmd_set_tool_credentials(args) -> None:
    key = os.environ[args.key_env]  # never printed
    path = f"/workspaces/current/tool-provider/builtin/{args.provider}"
    credentials = {"sidecar_url": args.url, "api_key": key}
    status, body = call(
        "POST", f"{path}/add", {"credentials": credentials, "type": "api-key", "name": args.name}, ok=(200, 201, 400, 401, 500)
    )
    text = body.get("message", "") if isinstance(body, dict) else str(body)
    # the readable sentence is the tail of the daemon's traceback blob
    print("status", status, "tail:", text.replace(key, "***")[-260:])


def cmd_import_pipeline(args) -> None:
    yaml_content = Path(args.dsl).read_text()
    _, body = call("POST", "/rag/pipelines/imports", {"mode": "yaml-content", "yaml_content": yaml_content, "name": args.name or None}, ok=(200, 202))
    print(json.dumps(body))


def cmd_export_pipeline(args) -> None:
    _, body = call("GET", f"/rag/pipelines/{args.pipeline_id}/exports?include_secret=false")
    Path(args.out).write_text(body["data"])
    print("exported", args.out)


def cmd_import_app(args) -> None:
    body = {"mode": "yaml-content", "yaml_content": Path(args.dsl).read_text(), "name": args.name}
    _, res = call("POST", "/apps/imports", body, ok=(200, 202, 400))
    if isinstance(res, dict) and res.get("status") == "pending":
        print("import pending (dependency check), confirming")
        _, res = call("POST", f"/apps/imports/{res['id']}/confirm", None, ok=(200, 400))
    print("status", res.get("status"), "app_id", res.get("app_id"), _clip(res.get("error", ""), 300))


def cmd_export_app(args) -> None:
    _, body = call("GET", f"/apps/{args.app_id}/export?include_secret=false&format=yaml")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(body["data"])
    print("exported", args.out)


def _mask(text: str, secrets: list[str]) -> str:
    """Replace each secret, raw and in its JSON-escaped forms (dict bodies go through json.dumps)."""
    for secret in secrets:
        if secret:
            forms = {secret, json.dumps(secret)[1:-1], json.dumps(secret, ensure_ascii=False)[1:-1]}
            for form in sorted(forms, key=len, reverse=True):
                text = text.replace(form, "***")
    return text


def _masked_clip(value, secrets: list[str], limit: int) -> str:
    """Mask on the full text, then truncate: a secret straddling the limit is never half-printed."""
    full = _clip(value, None)
    return _mask(full, secrets)[:limit]


def cmd_set_model_credentials(args) -> None:
    """Register a customizable model: validate, then create (workspace/models.py:559 and :411)."""
    credentials = json.loads(args.creds_json)
    secrets = []
    for field, env in (("api_key", args.key_env), ("embedding_api_key", "EMBEDDING_API_KEY"), ("upstream_api_key", "UPSTREAM_API_KEY")):
        value = os.environ.get(env)
        if value:
            credentials[field] = value
            secrets.append(value)
    path = f"/workspaces/current/model-providers/{args.provider}/models/credentials"
    model = {"model": args.model, "model_type": args.type, "credentials": credentials}
    status, body = call("POST", f"{path}/validate", model, ok=(200, 400, 500))
    if isinstance(body, dict) and body.get("result") == "success":
        print("validate: success")
    else:
        message = body.get("error") or body.get("message") if isinstance(body, dict) else body
        print("validate: error", _masked_clip(message, secrets, 600))
        return
    if args.validate_only:
        return
    status, body = call("POST", path, {**model, "name": args.name[:30]}, ok=(200, 201, 400, 500))
    detail = "" if status in (200, 201) else _masked_clip(body, secrets, 600)
    if status == 400 and "already exists" in detail:
        print("create: exists, kept")
        return
    print("create:", status, detail)


def cmd_hit_test(args) -> None:
    """Retrieval Testing with a per-call override (datasets/hit_testing.py:38, RetrievalModel schema)."""
    rerank = bool(args.rerank_model)
    retrieval = {
        "search_method": args.method,
        "reranking_enable": rerank,
        "reranking_model": (
            {"reranking_provider_name": args.rerank_provider, "reranking_model_name": args.rerank_model}
            if rerank
            else {"reranking_provider_name": "", "reranking_model_name": ""}
        ),
        "top_k": args.top_k,
        "score_threshold_enabled": False,
        "score_threshold": None,
    }
    if rerank:
        retrieval["reranking_mode"] = "reranking_model"
    _, body = call("POST", f"/datasets/{args.dataset_id}/hit-testing", {"query": args.query, "retrieval_model": retrieval})
    records = body.get("records", []) if isinstance(body, dict) else []
    print(f"{len(records)} records ({args.method}, rerank={args.rerank_model or 'none'})")
    for rank, record in enumerate(records):
        segment = record.get("segment") or {}
        content = (segment.get("content") or "").replace("\n", " ")[:70]
        score = record.get("score")
        score_text = f"{score:.4f}" if isinstance(score, (int, float)) else str(score)
        print(f"  {rank:2d} {score_text} {segment.get('id', '')[:8]} {content}")
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(body, ensure_ascii=False, indent=2))


def _service(method: str, path: str, body=None, *, ok=(200, 201)):
    """Dataset (service) API call with the scoped dataset key from DIFY_DATASET_API_KEY."""
    key = os.environ["DIFY_DATASET_API_KEY"]
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Authorization": f"Bearer {key}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{BASE}/v1{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            status, text = resp.status, resp.read().decode()
    except urllib.error.HTTPError as err:
        status, text = err.code, err.read().decode()
    parsed = json.loads(text) if text.startswith(("{", "[")) else text
    if status not in ok:
        raise SystemExit(f"{method} /v1{path} -> HTTP {status}: {_masked_clip(parsed, [key], 1500)}")
    return parsed


def cmd_create_dataset(args) -> None:
    page = 1
    while True:  # every page: a workspace with more than 100 datasets must still find the name
        _, listing = call("GET", f"/datasets?page={page}&limit=100")
        for item in listing.get("data", []):
            if item.get("name") == args.name:
                print("dataset exists", item["id"])
                return
        if not listing.get("has_more"):
            break
        page += 1
    _, made = call("POST", "/datasets", {"name": args.name, "indexing_technique": "high_quality"})
    call(
        "PATCH",
        f"/datasets/{made['id']}",
        {
            "indexing_technique": "high_quality",
            "embedding_model": args.embedding_model,
            "embedding_model_provider": args.embedding_provider,
        },
    )
    print("dataset created", made["id"])


def cmd_dataset_api_key(args) -> None:
    _, key = call("POST", "/datasets/api-keys", {"dataset_ids": [args.dataset_id]})
    out = Path(args.env_out)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(f"DIFY_DATASET_API_KEY={key['token']}\n")
    print("dataset key created, scoped to", args.dataset_id, "token", key["token"][:8] + "***", "->", out)


def cmd_install_marketplace(args) -> None:
    req = urllib.request.Request(
        f"https://marketplace.dify.ai/api/v1/plugins/{args.plugin_id}", headers={"User-Agent": "emeans-e2e"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        info = json.loads(resp.read().decode())
    plugin = info["data"]["plugin"]
    identifier = plugin["latest_package_identifier"]
    print("marketplace latest:", identifier)
    _, inst = call("POST", "/workspaces/current/plugin/install/marketplace", {"plugin_unique_identifiers": [identifier]})
    if inst.get("all_installed"):
        print("already installed")
        return
    _wait_install_task(inst["task_id"])


def cmd_kb_upload(args) -> None:
    text = Path(args.file).read_text()
    body = {
        "name": args.name,
        "text": text,
        "indexing_technique": "high_quality",
        "process_rule": {
            "mode": "custom",
            "rules": {
                "pre_processing_rules": [
                    {"id": "remove_extra_spaces", "enabled": False},
                    {"id": "remove_urls_emails", "enabled": False},
                ],
                "segmentation": {"separator": "\n\n", "max_tokens": 400, "chunk_overlap": 0},
            },
        },
    }
    res = _service("POST", f"/datasets/{args.dataset_id}/document/create-by-text", body)
    doc, batch = res["document"]["id"], res["batch"]
    print("document", doc, "batch", batch)
    for _ in range(120):
        status = _service("GET", f"/datasets/{args.dataset_id}/documents/{batch}/indexing-status")
        item = status["data"][0]
        if item["indexing_status"] == "completed":
            print("indexed", item.get("completed_segments"), "segments")
            return
        if item["indexing_status"] == "error":
            raise SystemExit(f"indexing error: {item.get('error')}")
        time.sleep(2)
    raise SystemExit("indexing did not finish in time")


def cmd_kb_state(args) -> None:
    docs, page = [], 1
    while True:
        res = _service("GET", f"/datasets/{args.dataset_id}/documents?page={page}&limit=100")
        docs += res["data"]
        if not res.get("has_more"):
            break
        page += 1
    state = []
    for doc in sorted(docs, key=lambda d: d["created_at"]):
        segs, page = [], 1
        while True:
            res = _service("GET", f"/datasets/{args.dataset_id}/documents/{doc['id']}/segments?page={page}&limit=100")
            segs += res["data"]
            if not res.get("has_more"):
                break
            page += 1
        segs.sort(key=lambda s: s["position"])
        state.append(
            {
                "document_id": doc["id"],
                "name": doc["name"],
                "segments": [
                    {"id": s["id"], "position": s["position"], "enabled": s["enabled"], "preview": s["content"][:60]}
                    for s in segs
                ],
            }
        )
    total = sum(len(d["segments"]) for d in state)
    enabled = sum(1 for d in state for s in d["segments"] if s["enabled"])
    print(f"documents {len(state)} segments {total} enabled {enabled} disabled {total - enabled}")
    for doc in state:
        flags = "".join("1" if s["enabled"] else "0" for s in doc["segments"])
        print(f"  {doc['name']}: {len(doc['segments'])} segments, enabled flags {flags}")
    if args.json:
        Path(args.json).write_text(json.dumps(state, indent=2))


def cmd_patch_kr_node(args) -> None:
    """Point the Knowledge Retrieval node at several datasets and a rerank model (app/workflow.py:613, :674, :1331)."""
    _, draft = call("GET", f"/apps/{args.app_id}/workflows/draft")
    graph = draft["graph"]
    nodes = [n for n in graph["nodes"] if n.get("data", {}).get("type") == "knowledge-retrieval"]
    if len(nodes) != 1:
        raise SystemExit(f"expected exactly one knowledge-retrieval node, found {len(nodes)}")
    if not args.no_rerank and not (args.rerank_provider and args.rerank_model):
        raise SystemExit("give --rerank-provider and --rerank-model, or --no-rerank")
    data = nodes[0]["data"]
    data["dataset_ids"] = [d for d in args.datasets.split(",") if d]
    data["retrieval_mode"] = "multiple"
    if args.no_rerank:
        # baseline for the comparison: same datasets and top_k, no rerank model
        data["multiple_retrieval_config"] = {
            "top_k": args.top_k,
            "score_threshold": None,
            "reranking_enable": False,
            "reranking_mode": "reranking_model",
            "reranking_model": None,
        }
    else:
        data["multiple_retrieval_config"] = {
            "top_k": args.top_k,
            "score_threshold": None,
            "reranking_enable": True,
            "reranking_mode": "reranking_model",
            "reranking_model": {"provider": args.rerank_provider, "model": args.rerank_model},
        }
    payload = {"graph": graph, "features": draft.get("features") or {}, "hash": draft.get("hash")}
    call("POST", f"/apps/{args.app_id}/workflows/draft", payload)
    shown = "none" if args.no_rerank else f"{args.rerank_provider} {args.rerank_model}"
    print("node", nodes[0]["id"], "datasets", data["dataset_ids"], "rerank", shown, "top_k", args.top_k)
    if args.publish:
        call("POST", f"/apps/{args.app_id}/workflows/publish", {})
        print("published")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("setup").set_defaults(fn=cmd_setup)
    sub.add_parser("login").set_defaults(fn=cmd_login)
    p = sub.add_parser("upload-install")
    p.add_argument("pkg")
    p.set_defaults(fn=cmd_upload_install)
    sub.add_parser("list-plugins").set_defaults(fn=cmd_list_plugins)
    p = sub.add_parser("uninstall")
    p.add_argument("prefix")
    p.set_defaults(fn=cmd_uninstall)
    p = sub.add_parser("set-tool-credentials")
    p.add_argument("provider")
    p.add_argument("--url", required=True)
    p.add_argument("--key-env", default="EMEANS_API_KEY")
    p.add_argument("--name", default="e2e")
    p.set_defaults(fn=cmd_set_tool_credentials)
    p = sub.add_parser("import-pipeline")
    p.add_argument("dsl")
    p.add_argument("--name", default=None)
    p.set_defaults(fn=cmd_import_pipeline)
    p = sub.add_parser("export-pipeline")
    p.add_argument("pipeline_id")
    p.add_argument("out")
    p.set_defaults(fn=cmd_export_pipeline)
    p = sub.add_parser("import-app")
    p.add_argument("dsl")
    p.add_argument("name")
    p.set_defaults(fn=cmd_import_app)
    p = sub.add_parser("export-app")
    p.add_argument("app_id")
    p.add_argument("out")
    p.set_defaults(fn=cmd_export_app)
    p = sub.add_parser("set-model-credentials")
    p.add_argument("provider")
    p.add_argument("--model", required=True)
    p.add_argument("--type", default="rerank")
    p.add_argument("--creds-json", default="{}")
    p.add_argument("--key-env", default="EMEANS_API_KEY")
    p.add_argument("--name", default="e2e")
    p.add_argument("--validate-only", action="store_true")
    p.set_defaults(fn=cmd_set_model_credentials)
    p = sub.add_parser("hit-test")
    p.add_argument("dataset_id")
    p.add_argument("--query", required=True)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--method", default="hybrid_search", choices=["hybrid_search", "semantic_search"])
    p.add_argument("--rerank-provider", default=None)
    p.add_argument("--rerank-model", default=None)
    p.add_argument("--json", default=None)
    p.set_defaults(fn=cmd_hit_test)
    p = sub.add_parser("create-dataset")
    p.add_argument("name")
    p.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--embedding-provider", default="langgenius/huggingface_tei/huggingface_tei")
    p.set_defaults(fn=cmd_create_dataset)
    p = sub.add_parser("dataset-api-key")
    p.add_argument("dataset_id")
    p.add_argument("env_out")
    p.set_defaults(fn=cmd_dataset_api_key)
    p = sub.add_parser("install-marketplace")
    p.add_argument("plugin_id")
    p.set_defaults(fn=cmd_install_marketplace)
    p = sub.add_parser("kb-upload")
    p.add_argument("dataset_id")
    p.add_argument("file")
    p.add_argument("--name", required=True)
    p.set_defaults(fn=cmd_kb_upload)
    p = sub.add_parser("kb-state")
    p.add_argument("dataset_id")
    p.add_argument("--json", default=None)
    p.set_defaults(fn=cmd_kb_state)
    p = sub.add_parser("patch-kr-node")
    p.add_argument("app_id")
    p.add_argument("--datasets", required=True)
    p.add_argument("--rerank-provider", default=None)
    p.add_argument("--rerank-model", default=None)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--publish", action="store_true")
    p.set_defaults(fn=cmd_patch_kr_node)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
