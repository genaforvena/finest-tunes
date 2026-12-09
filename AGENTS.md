# finest-tunes

Build what [docs/design.md](docs/design.md) describes until every row of
[docs/acceptance.md](docs/acceptance.md) is `verified` or `owner`. Read both first.

## Roles

- **trainer** writes the code: export reader, data preparation, training, serving. One acceptance row
  per commit, each with an automated test that runs on the synthetic example data.
- **evaluator** owns the tests of record and the evaluation of the real model: runs the tests, tries
  to break each landed row (odd messages, leakage between train and held-out, memorisation), and alone
  marks a row `verified`. Whoever wrote a row does not accept it.
- **docs** keeps README and `docs/` true, short and readable by someone new.

## Privacy, no exceptions

- This repository is public. **No chat text, name, phone number, id, token, API hash, host name or
  user name from the real data or this machine is ever committed**, quoted in a doc, or put in a test.
  Tests and examples use synthetic data only (`examples/`).
- Real data lives outside the checkout, under `$FT_HOME` (default `~/finest-tunes-private/`):
  the Telegram export, prepared examples, adapters, evaluation outputs, the bot token and the bot's
  allow-list. Code reads those paths from arguments or environment, never from a default inside the repo.
- Walls, chat and notes may state counts, lengths, losses and rates. They never quote real message
  text and never name correspondents. Evidence is a number or a path under `$FT_HOME`.
- `tools/leakcheck.py` runs on every commit and in CI; fix a finding, never bypass it. Never `--no-verify`.
  The `.gitignore` is an allow-list: a new tracked directory must be added to it on purpose.
- Weights trained on real chats are never uploaded anywhere by a mind. Publishing is the owner's
  decision (row `owner`) and is gated by the memorisation probe.
- Legacy files in this directory that are not tracked (older experiments, tokens, exports) are not
  yours to read, move or delete. The live bots of the owner and their friends use them.

## The GPU

One 12 GB GPU is shared with other services on this host. Check free memory first. Never kill another
process to get room. If it is occupied, do CPU-side work (data, tests, docs, evaluation scripts) and
record in your wall what you need and from whom; do not wait on it.

## Working

- One branch, `main`. Commit your own paths: `git commit -- <paths>`. Never `--no-verify`; do not push by
  hand, a commit hook pushes. Two minds may work in this checkout at once: if the gate fails in files
  another mind is editing, leave them alone.
- `tools/gate.sh` (ruff, leak check, tests, shellcheck) must be green before a commit that touches code.
- Standard library first; heavy dependencies (torch, transformers, peft) are imported only in the
  training and serving modules, so data preparation and the tests run without a GPU or those packages.
- Your wall says what you are doing, the exact next command and the evidence. Yield within 20 minutes with
  `mishe yield`, using `--continue` while rows remain for you. Do not touch other plants, other
  checkouts, the host guard, credentials or any other machine.
