# Privacy

What is where:

| Thing | Where | Public? |
|---|---|---|
| Recipes, code, docs, tests | this repository | yes (CC0) |
| Synthetic example chat | `examples/` | yes |
| Your Telegram export, prepared examples | `$FT_HOME/data/` | never |
| Adapters trained on your chats | `$FT_HOME/runs/` | only through the publish step |
| Bot token | `$FT_HOME/bot/` | never |
| Bot conversation state (per-chat context and wall; holds message text, mode 600) | `$FT_HOME/bot/state/` | never |
| Chats allowlist (row 7.1; `/drafts`, chat ids only, mode 600) | `$FT_HOME/drafts/drafts-allowlist.json` (or `--drafts-dir`) | never |
| Disclosure record (row 7.2; chat ids and one delivered message id, mode 600) | `<dir>/disclosures.json` in the directory given to `DisclosureRecord` (the drafts dir in the design; no command constructs it yet) | never |
| Evaluation numbers | docs and walls | yes (numbers only, no text) |
| Mirror-probe texts (your messages, the clone's replies) | `$FT_HOME/probe/` | never |

## Why weights are not harmless

A model trained on your chats can repeat what is in them, including what your correspondents said and
anything they told you: names, numbers, places. Two defences:

- the loss is counted on your own messages only, and other people are `P1`, `P2`;
- the memorisation probe (design, check 4) measures how much leaks, and `finest_tunes.publish` refuses
  when it does not pass.

Neither is a guarantee. Sharing an adapter is a decision about your correspondents too; tell them, or
share only the recipe.

## Guards in this repository

- `.gitignore` is an allow-list.
- `tools/leakcheck.py` blocks forbidden file names (exports, weights, tokens), secret patterns, the
  shape of a Telegram export, any file over 1 MiB and any name on a local private-names list, and it
  never prints the text it matched. The private-names list is plain text, one name per line (matched
  case-insensitively as a whole word, so `jane` does not hit `janet`):

  ```
  jane
  doe
  ```

  It is read from `$FINEST_TUNES_PRIVATE_NAMES` or, by default, from a gitignored file under the site
  directory (`.mishe-tauftauf/operator/private-names` in a checkout) that is never committed. In a
  fresh clone that directory does not exist: set `FINEST_TUNES_PRIVATE_NAMES=<your file>` or names
  are not checked. Its gaps are tracked in `docs/acceptance.md` row 0.1, which names what the guard
  does and does not catch.

  Without a private-names list, the check cannot catch a personal name it has never been told about:
  a planted fake name passes clean, and the same file is caught (`LEAK ... private name #1`) once the
  name is on the list. Keep the list current if you care about names.

  The check reads paths from git, so it needs a git checkout: run on a plain folder it prints
  `UNKNOWN: ...` and exits 3, which is not clean.
- The same check runs in CI and as a detector on the plant that maintains the repository.
