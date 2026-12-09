#!/bin/sh
# pre-commit hook: the leak check always runs on what is staged; the full gate runs when code changes.
root=$(git rev-parse --show-toplevel) || exit 0
python3 "$root/tools/leakcheck.py" --staged || exit 1
git diff --cached --name-only | grep -Eq '\.(py|sh|toml|yml)$' || exit 0
exec "$root/tools/gate.sh"
