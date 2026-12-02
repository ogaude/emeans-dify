# Marketplace readiness (langgenius/dify-plugins)

Status: submitted 2026-12-02 from the fork `ogaude/dify-plugins`, one package per PR:
https://github.com/langgenius/dify-plugins/pull/4081 (`emeans_tools` 0.1.5) and
https://github.com/langgenius/dify-plugins/pull/4082 (`emeans_diversity` 0.1.1), both labelled
`risk: medium`. The packages are the v1.0 release assets
(https://github.com/ogaude/emeans-dify/releases/tag/v1.0). The Marketplace pre-check and governance
workflows wait for a maintainer to approve runs from a first-time contributor. This file records
what was checked before submitting. The Marketplace signs packages on upload; community authors never
sign themselves, so no signing step belongs in the PR.

Checks were run on 2026-12-02 against packages built by `scripts/package_plugin.sh` (dify CLI
0.6.16, the latest plugin-daemon release, sha256-pinned to the digest GitHub publishes):
`dist/emeans_tools-0.1.5.difypkg` and `dist/emeans_diversity-0.1.1.difypkg`. The governance scripts of the `langgenius/dify-plugins`
clone in `.refs/` were read first (stdlib only, no network), copied to a scratch directory and
run on a scratch layout `<tmp>/ogaude/<plugin>/<plugin>-<version>.difypkg`. The reference clones
were never written to. The scripts compare against the packages in the repository they are given,
so the scratch corpus holds only our two packages; the real Marketplace corpus was not available.

## Commands used as evidence

| Id | Command | Result |
|----|---------|--------|
| C1 | `scripts/package_plugin.sh <plugin>` | both packages built (158190 and 134773 bytes) |
| C2 | `.tools/dify-0.6.16 plugin checksum dist/<pkg>` | decodes with CLI 0.6.16, prints a checksum for both |
| C3 | `python3 check_manifest_tags.py --changed-files ch.json --repo-root <tmp>` | 0 errors for both manifests |
| C4 | `python3 check_packaging_rules.py --changed-files ch.json --repo-root <tmp>` | 0 blocking, 0 warnings for both |
| C5 | `python3 check_near_duplicates.py --changed-files ch.json --repo-root <tmp>` (also with `--audit-all`) | 0 blocking, 0 warnings (corpus of 2 packages) |
| C6 | icon logic of `check-plugin-icons.sh`, run with `sed` in place of `yq` (not installed) | PASS for both icons (run 2026-12-01; icons unchanged since, and the C7 icon test passes) |
| C7 | `uv run --frozen pytest -q tests/test_docs.py` in each plugin dir | 7 passed each (README, zh_Hans README, PRIVACY, icon, manifest `repo`) |
| C8 | zip listing of each package (all entries, sizes, forbidden names) | 32 and 25 files, 498206 and 445025 bytes uncompressed, no forbidden entries |
| C9 | `.tools/dify-0.6.16 plugin readme list <plugin>` | en_US and zh_Hans available for both |
| C10 | `GET https://marketplace.dify.ai/api/v1/plugins/ogaude/<plugin>` | 404 for both (not published; a published plugin such as `langgenius/openai` returns its record) |
| C11 | `scripts/marketplace_install_check.sh dist/*.difypkg` (the Marketplace install test: `requirements.txt` into a Python 3.12 venv, serverless start, toolkit `test-plugin-install.py` at a pinned commit) | PASS for both; a package with a broken `main.py` FAILs |

The three governance scripts live in `.refs/dify-plugins/.github/scripts/governance/`
(`check_manifest_tags.py`, `check_packaging_rules.py`, `check_near_duplicates.py`).
`check_manifest_tags.py` does not accept `--summary-file`; the other two do.

## Checklist: emeans_tools (version 0.1.5)

| Rule | Status | Evidence or action |
|------|--------|--------------------|
| Directory `ogaude/emeans_tools` equals manifest `author` | Pass | manifest `author: ogaude`, `name: emeans_tools`; scratch layout in C4 |
| One plugin per directory, not flattened | Pass | C4 (rules R1, R2) |
| Manifest fields: author, name, version, type, runner, icon, privacy | Pass | `manifest.yaml`; `tests/test_manifest.py` |
| Runner python 3.12, entrypoint main, `minimum_dify_version` 1.9.0 | Pass | `manifest.yaml` meta block |
| Tags in the controlled list | Pass | C3: `[rag]` |
| Tags consistent across versions | Pass | C4 (rule R3); only one version exists |
| Icon exists and is not the template | Pass | C6 and C7 |
| README: setup, usage, credentials, connection requirements, source link | Pass | C7 pins the headings and the link `https://github.com/ogaude/emeans-dify` |
| PRIVACY.md says no data is collected and names destinations | Pass | C7; destinations: workspace embedding model and optional rerank model (inside Dify), your sidecar (vectors only) |
| Primary text in English | Pass | README, labels, descriptions en_US (zh_Hans labels also present) |
| Package decodes with the dify CLI | Pass | C2 with 0.6.16, the release the Marketplace CI downloads |
| Size under 50 MB | Pass | C1: 158 KB |
| No forbidden files (.env, VCS data, venvs, caches, IDE files, binaries) | Pass | C8; `.difyignore` also excludes `tests/` and `*.pem` |
| Dependencies minimal, no URL or VCS installs | Pass | `pyproject.toml`: `dify_plugin~=0.11.1`, `httpx>=0.28.1` |
| Version not already published | Pass | C10: the plugin is not on the Marketplace yet |
| Plugin installs in the Marketplace CI (`test-plugin-install.py`) | Pass | C11; also runs in this repo's CI `package` job |
| Manifest `repo:` field | Pass | `repo: https://github.com/ogaude/emeans-dify`; C7 |
| README in zh_Hans (`readme/README_zh_Hans.md`) | Pass | C7, C8, C9; also counts toward `verified: true`, which the Marketplace sets, not the author |
| Risk level | Pass | Medium: sends user content to a user-configured endpoint; timeouts (5 s connect, 60 s response), sanitised errors, http/https only, no redirects |
| Packaging in the PR: one `.difypkg` per PR | Pass | one package per plugin, two PRs (see below) |

## Checklist: emeans_diversity (version 0.1.1)

| Rule | Status | Evidence or action |
|------|--------|--------------------|
| Directory `ogaude/emeans_diversity` equals manifest `author` | Pass | manifest `author: ogaude`, `name: emeans_diversity`; scratch layout in C4 |
| One plugin per directory, not flattened | Pass | C4 (rules R1, R2) |
| Manifest fields: author, name, version, type, runner, icon, privacy | Pass | `manifest.yaml`; `tests/test_manifest.py` |
| Runner python 3.12, entrypoint main, `minimum_dify_version` 1.9.0 | Pass | `manifest.yaml` meta block |
| Tags in the controlled list | Pass | C3: `[rag]` |
| Tags consistent across versions | Pass | C4 (rule R3); only one version exists |
| Icon exists and is not the template | Pass | C6 and C7 |
| README: setup, usage, credentials, connection requirements, source link | Pass | C7 pins the headings and the link `https://github.com/ogaude/emeans-dify` |
| PRIVACY.md says no data is collected and names destinations | Pass | C7; destinations: embedding endpoint, optional upstream rerank endpoint, your sidecar (vectors and scores only) |
| Primary text in English | Pass | README, labels, descriptions en_US (zh_Hans labels also present) |
| Package decodes with the dify CLI | Pass | C2 with 0.6.16 |
| Size under 50 MB | Pass | C1: 135 KB |
| No forbidden files | Pass | C8; `.difyignore` excludes `tests/` and `*.pem` |
| Dependencies minimal, no URL or VCS installs | Pass | `pyproject.toml` pins only the SDK and httpx |
| Version not already published | Pass | C10: the plugin is not on the Marketplace yet |
| Plugin installs in the Marketplace CI (`test-plugin-install.py`) | Pass | C11; also runs in this repo's CI `package` job |
| Manifest `repo:` field | Pass | `repo: https://github.com/ogaude/emeans-dify`; C7 |
| README in zh_Hans (`readme/README_zh_Hans.md`) | Pass | C7, C8, C9 |
| Risk level | Pass | Medium: query and chunk text go to a user-configured embedding endpoint and optional upstream rerank endpoint; timeouts, sanitised errors, http/https only |

## Expected warnings

The near-duplicate check (`check_near_duplicates.py`) can warn (never block) when two packages share a source skeleton at
Jaccard 0.85 or more. Both plugins carry a generated copy of the shared sidecar client
(`emeans_*_lib/client.py` and `packing.py`, produced by `scripts/sync_shared.py`). On the scratch
corpus of our two packages the script reported no warning (C5), but the real Marketplace corpus
may differ, and a reviewer comparing the two packages could still ask. If it fires, paste this
into the PR:

> The two packages (emeans_tools, a tool provider, and emeans_diversity, a rerank model provider)
> are separate because Dify does not allow a tool provider and a model provider in one plugin.
> They share one generated HTTP client for the same user-run e-means sidecar, kept identical by
> `scripts/sync_shared.py` in the source repository. Everything else (providers, tools, model
> class, validation) differs.

## Before submitting

- Done 2026-12-02: `repo:` in both manifests, `readme/README_zh_Hans.md` in both packages, a
  "What's new" entry for each submitted version (tools 0.1.5, diversity 0.1.1), rebuilt and
  re-checked with the dify CLI 0.6.16 (C1 to C10).
- Done 2026-12-02: the Marketplace install test reproduced locally and in CI (C11).
- Submitted 2026-12-02: PRs #4081 and #4082 (see Status).
- If either package changes again, bump its manifest version and re-run C1 to C11.

## PR steps (NOT EXECUTED)

Submit two PRs, one per plugin, because the Marketplace allows one `.difypkg` change per PR.

1. NOT EXECUTED: fork `langgenius/dify-plugins` under the owner's account.
2. NOT EXECUTED: on a branch, add `ogaude/emeans_tools/emeans_tools-<version>.difypkg`
   (only the package file for a version update; new plugins also put source in the directory if
   the README of the Marketplace repository asks for it).
3. NOT EXECUTED: open the PR with the template fields: author `ogaude`, plugin name
   `emeans_tools`, version, source repository `https://github.com/ogaude/emeans-dify`, contact,
   submission type "New plugin", risk level "Medium risk", security and privacy notes (user-run
   sidecar and endpoints, timeouts, no redirects, no credential leakage), the local validation
   commands C1 to C6 with their results, and the ticked checklist.
4. NOT EXECUTED: repeat for `ogaude/emeans_diversity/emeans_diversity-<version>.difypkg`.
5. NOT EXECUTED: wait for the pre-check workflow (package validation, PR body, icon, version
   uniqueness, dependency install, plugin install, packaging) and fix any finding.

Requires the owner's explicit go for every step; no issue, PR, fork or push has been made.
