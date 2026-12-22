# How this repository is built

Three [Mishe](https://github.com/genaforvena) minds work here: `trainer` writes code, `evaluator` tests
and evaluates, `docs` keeps the documentation true. The rules they follow are in [AGENTS.md](../AGENTS.md).

- `tools/gate.sh` is the quality gate (ruff, leak check, tests, shellcheck when it is installed; CI
  installs it). The pre-commit hook (`tools/pre-commit-gate.sh`) always runs `tools/leakcheck.py
  --staged` and runs the gate when a `.py`, `.sh`, `.toml` or `.yml` file is staged (install it with
  `tools/install-hooks.sh`).
- `tools/leakcheck.py` needs a git checkout (it lists paths with `git ls-files` / `git diff`). It scans the
  repository around the current directory, so run it from inside the clone; `--repo DIR` scans another one.
  Outside any repository it falls back to the checkout holding the script, and if that is not a checkout
  either it prints UNKNOWN and exits 3 rather than scanning some parent folder.
- Every commit on `main` is pushed automatically (`tools/post-commit-push.sh`).
- `duties.json` lists the detectors that run on a schedule (`checks/acceptance.py`, `docs-lag.py`,
  `push-lag.py`, `disk-floor.py`, `signal-coverage.py`, the gate and the leak check via `tools/`, plus
  the built-in dispatch and CI checks): a wake
  left open too long, open acceptance rows going stale, the gate, the leak check, unpushed commits,
  documentation lag, disk use, CI on the pushed commit and the signal coverage. Each one is GREEN, RED or
  UNKNOWN (a tool missing or the check not run is never GREEN); `duties.json` names its `resolver` (docs for
  documentation lag, trainer for the rest).
- Real data is under `$FT_HOME` (default `~/finest-tunes-private/`), outside the checkout.
