# How this repository is built

Three [Mishe](https://github.com/genaforvena) minds work here: `trainer` writes code, `evaluator` tests
and evaluates, `docs` keeps the documentation true. The rules they follow are in [AGENTS.md](../AGENTS.md).

- `tools/gate.sh` is the quality gate (ruff, leak check, tests, shellcheck). It runs before commits that
  touch code. `tools/leakcheck.py --staged` runs before every commit.
- Every commit on `main` is pushed automatically (`tools/post-commit-push.sh`).
- `duties.json` and `checks/` are the detectors: open acceptance rows, the gate, the leak check,
  unpushed commits, CI, documentation lag and disk use.
- Real data is under `$FT_HOME` (default `~/finest-tunes-private/`), outside the checkout.
