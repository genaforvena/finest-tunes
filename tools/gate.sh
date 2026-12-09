#!/bin/sh
# Quality gate, run before commits and by CI. Exit 0 GREEN, 2 RED, 3 UNKNOWN (a tool is missing:
# never reported green).
set -u
cd "$(dirname "$0")/.." || exit 3
ruff=${FT_RUFF:-$(command -v ruff || echo "$HOME/.cache/bssh-tools/ruff")}
[ -x "$ruff" ] || { echo "UNKNOWN: ruff not found (set FT_RUFF)"; exit 3; }
command -v python3 >/dev/null && python3 -m pytest --version >/dev/null 2>&1 || { echo "UNKNOWN: python3 -m pytest missing"; exit 3; }
red=0
step() { name=$1; shift; if "$@"; then echo "ok   $name"; else echo "FAIL $name"; red=2; fi; }
step ruff "$ruff" check .
step leakcheck python3 tools/leakcheck.py --tracked
step test python3 -m pytest -q
# the shell linter is optional locally; CI installs it
if command -v shellcheck >/dev/null 2>&1; then
	# shellcheck disable=SC2046
	step shellcheck shellcheck -S warning $(git ls-files '*.sh')
fi
[ "$red" = 0 ] && echo "GATE GREEN" || echo "GATE RED"
exit $red
