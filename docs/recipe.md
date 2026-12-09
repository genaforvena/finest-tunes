# Recipe: build the clone yourself

The steps a stranger follows, on the synthetic example data, from a clean checkout. **This page does
not work end to end yet.** Some steps below are runnable today and say so; the rest name the
[acceptance](acceptance.md) row that will make them real. Check that table before trusting a step,
and do not run anything on real data until the rows for reading, preparing and training are `verified`.

What exists now: the leak guard (`tools/leakcheck.py`) and its tests, the quality gate
(`tools/gate.sh`), the synthetic example export and its generator, the export reader, the
example builder, the scrubber, the split, the Telethon export fetcher, the memorisation harness,
and these docs. Of the 28 rows in the acceptance table, five are `verified` (1.1, 1.3, 1.4, 1.5,
1.7), three are `landed` (0.1, 1.2, 3.4), three need the owner (3.6, 4.5, 5.2) and the
other 17 are `todo`.
Nothing here needs the Mishe tooling that maintains this repository: a plain checkout and the tools
below are enough.

You need Python 3.10 or newer (see `pyproject.toml`), `git`, and (for the GPU steps) one 12 GB CUDA GPU. The data and test
steps need nothing else; training and serving install their own packages.

```sh
git clone <this repository>
cd finest-tunes
python3 -m pip install pytest ruff
```

Check the gate is green before you change anything:

```sh
tools/gate.sh
```

## 1. The synthetic example

`examples/telegram_desktop/result.json` is a small fake Telegram export: three invented chats (two
personal, one supergroup), a forward, a service message, a photo, a sticker, formatted text parts,
Latin and Cyrillic text. `examples/make_example_export.py` writes it from a seed (row 1.1).
`examples/simple_dialogs/export.json` is the same synthetic chat in the simple dialogs format
(`owner_id`, chats with `peer`/`peer_id`, messages with `id`, `from`, `out`, `text`, `ts`; row 1.2a).

Both are read by `finest_tunes.reader` (rows 1.2, 1.2a) and give the same message streams:

```sh
python3 -c "from finest_tunes.reader import read_export_file; print([(c.name, len(c.messages)) for c in read_export_file('examples/simple_dialogs/export.json')])"
```

The builder and scrubber (rows 1.3, 1.4) are library code with tests, not wired into a command yet:

```sh
python3 -m pytest tests/test_builder.py tests/test_scrub.py
```

Use it exactly as you would use your own export in step 2.

## 2. Your export (or the example)

From Telegram Desktop: Settings, Advanced, Export Telegram data, JSON. Keep it outside the
checkout. The reader takes `result.json` (all chats or one chat) or the simple dialogs format
(rows 1.2, 1.2a). Reading your own chats directly with Telethon is `finest_tunes.export`
(row 1.7): it reads `telegram.env` under `$FT_HOME`, with the lines `TG_API_ID=...` and
`TG_API_HASH=...`, keeps only your one-to-one chats with other people (bot chats such as
BotFather are skipped) and writes the dialogs file readable by you only (mode 0600, also when
the file already existed). Telethon is only imported when the real client starts.

## 3. Prepare

Turns the export into training examples: the last few turns as context, one of your replies as the
target, loss on your replies only, other speakers renamed `P1`, `P2`, ... per chat; scrubbing of
numbers, emails, URLs and handles; a time-based split with whole chats held out (rows 1.3 to 1.6).
When many messages share one timestamp at the cut, the held-out share can come out smaller than the
requested fraction (never larger): the cut moves past the tie.

```sh
python3 -m finest_tunes prepare --export <path to result.json> --out <a directory under $FT_HOME>
```

Not available yet.

## 4. Train

A (Q)LoRA on Nanbeige4.3-3B, refusing to start if the GPU has too little free memory (rows 2.1 to 2.4).
The base weights are 8.3 GB and are downloaded on the first run, so a slow download is normal. On a
12 GB GPU the plan is 4-bit base weights (QLoRA) with gradient checkpointing; row 2.0 is the spike
that proves this fits before the rest depends on it.

```sh
python3 -m finest_tunes train --data <prepared directory> --out <adapter directory>
```

Not available yet.

## 5. Evaluate

Four checks: held-out likelihood, style statistics, the blind test you take yourself, and the
memorisation probe (rows 3.1 to 3.6).

```sh
python3 -m finest_tunes eval likelihood ...
python3 -m finest_tunes eval style ...
python3 -m finest_tunes eval blind ...
python3 -m finest_tunes eval memorise ...
```

Not available yet.

## 6. Serve

A Telegram bot that loads base plus adapter and, by default, answers only your account (rows 4.1 to
4.5). The token is read from a file under `$FT_HOME` or the environment, never from the repository.

```sh
python3 -m finest_tunes.bot
```

Not available yet.

## 7. Share (optional)

The publish step refuses unless the memorisation probe passed for this adapter and you confirmed it
yourself (rows 5.1, 5.2).

```sh
python3 -m finest_tunes publish ...
```

Not available yet.

## What to do meanwhile

Read [design.md](design.md) for the choices, [privacy.md](privacy.md) before touching real data, and
[acceptance.md](acceptance.md) for what actually works. When row 6.1 is `verified`, this page runs
end to end in CI on the synthetic data and you can follow it literally.
