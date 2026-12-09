#!/usr/bin/env python3
"""Rows of docs/acceptance.md. Exit 0 none open, 2 rows open, 3 the table cannot be judged.
With --stall-minutes, open rows are RED only once the table has had no commit for that long."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

STATUSES = {"todo", "landed", "verified", "owner"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--stall-minutes", type=int)
    args = parser.parse_args()
    path = args.table
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        print(f"UNKNOWN: {exc}")
        return 3
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.startswith("|") or cells[0] in ("ID", "") or set(cells[0]) <= {"-"}:
            continue
        if len(cells) < 3 or cells[-1] not in STATUSES:
            print(f"UNKNOWN: malformed row: {line[:100]}")
            return 3
        rows.append((cells[0], cells[-1]))
    if not rows:
        print("UNKNOWN: no rows")
        return 3
    todo = [i for i, s in rows if s == "todo"]
    landed = [i for i, s in rows if s == "landed"]
    print(f"{len(todo)} todo ({' '.join(todo)}); {len(landed)} landed awaiting breaker ({' '.join(landed)})")
    if not (todo or landed):
        return 0
    if args.stall_minutes is None:
        return 2
    try:
        out = subprocess.run(["git", "-C", str(path.parent), "log", "-1", "--format=%ct", "--", path.name],
                             capture_output=True, text=True, timeout=60, check=True).stdout.strip()
        idle = (time.time() - int(out)) / 60
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"UNKNOWN: {exc}")
        return 3
    if idle <= args.stall_minutes:
        return 0
    print(f"stalled: no row has changed for {idle:.0f} minutes")
    return 2


if __name__ == "__main__":
    sys.exit(main())
