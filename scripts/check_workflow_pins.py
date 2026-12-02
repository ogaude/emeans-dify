#!/usr/bin/env python3
"""Fail when a workflow `uses:` line is not pinned to a full 40-hex commit SHA.

Usage: scripts/check_workflow_pins.py [--dir PATH]   (default: .github/workflows)
Local actions (`./path`) are allowed. A trailing `# <tag>` comment is expected but optional.
Exit 0 when every `uses:` line is pinned, 1 when any offender is found.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PINNED = re.compile(r"^[\w.-]+/[\w.-]+(/[\w./-]+)?@[0-9a-f]{40}(\s+#.*)?$")


def uses_value(line: str) -> str | None:
    stripped = line.strip()
    if stripped.startswith("- "):
        stripped = stripped[2:].lstrip()
    if not stripped.startswith("uses:"):
        return None
    return stripped[len("uses:") :].strip()


def check(directory: Path) -> tuple[int, list[str]]:
    count = 0
    offenders: list[str] = []
    files = sorted([*directory.glob("*.yml"), *directory.glob("*.yaml")])
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            value = uses_value(line)
            if value is None:
                continue
            count += 1
            if value.startswith("./"):
                continue
            if not PINNED.match(value):
                offenders.append(f"{path}:{number}: not pinned to a 40-hex SHA: {value}")
    return count, offenders


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default=".github/workflows", type=Path)
    args = parser.parse_args()
    count, offenders = check(args.dir)
    if offenders:
        print("\n".join(offenders), file=sys.stderr)
        return 1
    print(f"{count} uses: lines pinned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
