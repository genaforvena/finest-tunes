# Recipe: build the clone yourself

The steps a stranger follows, on the synthetic example data, from a clean checkout. CI runs steps 1, 3
and 4 of this page on that synthetic data (row 6.1, `tools/recipe_check.py`); the other steps need
your own data, the model or the owner. A step that still needs
the real model, your real export or the owner says so and names its
[acceptance](acceptance.md) row. Check that table before trusting a step,
and do not run anything on real data until the rows for reading, preparing and training are `verified`.
 `$FT_HOME` is a directory outside the checkout for everything that comes from real data: your export,
 the tokenizer you download, prepared examples, runs, the bot's files. The code reads it from the path
 you pass or from the environment; it has no default inside the repository (the tools that default it
 use `~/finest-tunes-private/`). Set it once and check it is set before you run a step:

```sh
export FT_HOME=~/finest-tunes-private
echo "$FT_HOME"
```

What exists now: the leak guard (`tools/leakcheck.py`) and its tests, the quality gate
(`tools/gate.sh`), the synthetic example export and its generator, the export reader, the
example builder, the scrubber, the split, the Telethon export fetcher, `prepare`, the CPU smoke
run and the real QLoRA run (`train`, `train_qlora`), the held-out likelihood and the style and
memorisation harnesses, the blind-test pair maker, the conversation and mirror scorers, the bot's
message handling, the account listener and reply loop, and these docs.
Of the 37 rows in the acceptance table, thirty-three are `verified` (0.1, 1.1, 1.2, 1.2a, 1.3,
1.4, 1.5, 1.6, 1.7, 2.0, 2.1, 2.2, 2.3, 2.4, 3.1, 3.2, 3.3, 3.4, 3.5, 3.7, 3.8, 4.1, 4.2, 4.3, 4.4, 5.1, 6.1,
7.1, 7.2, 7.3, 7.4, 7.5, 7.6) and four need the owner (3.6, 4.5, 5.2, 7.7). The
conversation-coherence scorer (row 3.7, `tools/eval_conversation.py`) is `verified`; its
baseline and adapter numbers are recorded in acceptance.md.
Nothing here needs the Mishe tooling that maintains this repository: a plain checkout and the tools
below are enough.
Steps 1 to 7 have commands; step 8 (replies from your account) is pieces with tests and no command yet.

You need:

- Python 3.10 or newer (`pyproject.toml` says `requires-python = ">=3.10"`; check with
  `python3 --version`);
- `git` (`git --version`);
- no account for steps 1, 3 and 4 (and the data and test steps in general): they run with the standard
  library alone. The tokenizer files download from a public Hugging Face repo, so no Hugging Face
  account or token is needed for them; `transformers` and its packages are installed by the steps
  that need them. Check that `pip` reaches the network with
  `python3 -m pip download --no-deps -d /tmp/probe pytest` (a file lands in `/tmp/probe`; an error
  means you are offline or behind a proxy);
- for the real data, your own Telegram export (step 2) or a Telethon session, which logs in as your
  account (`python3 -c "import telethon"` after `python3 -m pip install telethon`);
- for the GPU steps, one 12 GB CUDA GPU (`nvidia-smi`), and about 12 GB of free disk (`df -h .` for the
  checkout, `df -h "$FT_HOME"` for the runs; the 8.3 GB base weights plus a
  run directory of a few GB: each saved checkpoint is about 0.5 GB, so delete old ones when space is
  tight). A 1,344-step real LoRA run took about five hours on one 12 GB GPU (roughly 14 seconds a
  step); the CPU smoke run takes minutes;
- the owner for four rows (3.6, 4.5, 5.2, 7.7): someone has to take the blind test, judge the clone,
  decide about sharing the adapter and give the go-ahead for the first real run against the account
  (ask, there is no command).

```sh
git clone <this repository>
cd finest-tunes
python3 -m venv .venv && . .venv/bin/activate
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

The builder (row 1.3) and the scrubber (row 1.4) are library code wired into `prepare` (step 3):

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
the file already existed). Telethon is imported only when the real client starts, so install it
first: `python3 -m pip install telethon`. It is a library function, not a command:

```sh
python3 -c "import asyncio; from finest_tunes.export import fetch_to_file; \
print(asyncio.run(fetch_to_file('<session file under $FT_HOME>', '<$FT_HOME>/telegram.env', '<$FT_HOME>/data/dialogs.json')))"
```

It prints counts only (chats, messages). The first run asks for your phone number and the login
code on the terminal and saves a session file; later runs reuse it.

## 3. Prepare

Turns the export into training examples: the last few turns as context, one of your replies as the
target, loss on your replies only, other speakers renamed `P1`, `P2`, ... per chat; a time-based
split with whole chats held out (rows 1.3 to 1.6). The scrubber (row 1.4) runs on every context turn
and reply before rendering, and the manifest records the per-kind counts.
When many messages share one timestamp at the cut, the held-out share can come out smaller than the
requested fraction (never larger): the cut moves past the tie.

Contexts are cut at a time gap of `--max-gap-hours` (default 6): messages on either side of a longer
silence are not put in the same context. On the synthetic example every message is 0.1 to 3.8 hours
after the one before it, so no gap ever cuts there and the default and `--max-gap-hours 24` differ only
through the exception below: the default gives 4 train rows, 24 gives 3, since three of your replies
in a row merge into one row's target at 24. A real export has long silences, and there the gap cuts.

One exception: an owner message that follows someone else's is never cut off from it, however long
the silence. A question answered hours later stays one exchange, so the reply is trained with the
message it answers in view. Two messages from you, or two from other people, still split at the gap.

```sh
python3 -m finest_tunes.prepare --export <path to result.json> --owner-id <your id> --tokenizer <tokenizer directory> --out <a directory under $FT_HOME>
```

Run it from the checkout root (or install the package with `python3 -m pip install -e .`): from another
directory Python cannot find `finest_tunes` (`ModuleNotFoundError`). `--export`, `--tokenizer` and
`--out` may be any path.
With a real tokenizer this needs `transformers` and a tokenizer directory. On a bare checkout the
steps above (1 and 3) run without any package or download, with a stand-in ChatML tokenizer, and CI
runs them with `tools/recipe_check.py` (row 6.1):

```sh
python3 tools/recipe_check.py            # steps 1 and 3, standard library only
python3 tools/recipe_check.py --train    # also step 4, needs torch, peft and transformers
```

The stand-in is not Nanbeige's tokenizer, so these numbers check the pipeline, not the model. On the
synthetic export (three chats, `--held-out-chat-fraction 0.1` rounds to zero whole chats) the held-out
split is always empty, so `eval_likelihood` stops with `UNKNOWN, held_out.jsonl holds no rows`; a
larger fraction such as `0.5` holds out the single chat it is allowed to and leaves train empty
(`TrainError: train.jsonl holds no rows`). Real data with many chats splits both ways. An empty
`held_out.jsonl` is a 0-byte file: train is still usable, but anything that needs held-out rows
(`eval_likelihood`) stops with `UNKNOWN` until you prepare with more chats or a larger fraction.

```sh
python3 -m pip install transformers jinja2
python3 -m finest_tunes.prepare --export examples/telegram_desktop/result.json \
    --owner-id user1000 --tokenizer <tokenizer directory> --out <a directory under $FT_HOME>
```

`jinja2` is needed by the chat template; `transformers` alone is not enough.

The tokenizer directory must be one `transformers` loads with `AutoTokenizer.from_pretrained` (its tokenizer
files and config) and that carries a `chat_template` (in `tokenizer_config.json` or `chat_template.jinja`).
Without one, prepare stops with
`ValueError: Cannot use chat template functions because tokenizer.chat_template is not set`.

The template must honour `enable_thinking` and agree with itself between the generation prompt and a
full assistant turn. Prepare renders the prompt with `add_generation_prompt=True` and
`enable_thinking=False`, and the full conversation by appending your reply as an assistant turn to the
same messages (thinking mode left at its default). Two things must then hold: the prompt ends with
exactly one empty think block, and the prompt is a prefix of the full conversation. Check any tokenizer
directory before running prepare, with the same calls prepare makes. Prepare renders contexts that may
end with your own earlier turn, and can render an empty one (a chat's first reply), so check a user
turn, an assistant turn and no turn at all:

```sh
python3 - <<'EOF'
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('<tokenizer directory>', local_files_only=True, trust_remote_code=False)
suffix = '<think' + '>' + '\n\n' + '<' + '/think>' + '\n\n'
reply = {'role': 'assistant', 'content': 'ok'}
for messages in ([{'role': 'user', 'content': 'hi'}],
                 [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'ok'}],
                 []):
    try:
        p = t.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        assert not messages, 'only the empty conversation may be refused'
        print('empty conversation refused; prepare falls back to searching the reply in the full rendering')
        continue
    print(repr(p[-30:]))
    assert p.endswith(suffix), (messages[-1]['role'] if messages else None, repr(p[-30:]))
    full = t.apply_chat_template(messages + [reply], tokenize=False)
    assert t.encode(full, add_special_tokens=False)[:len(t.encode(p, add_special_tokens=False))] == t.encode(p, add_special_tokens=False), ('not a token prefix', repr(p[-30:]))
EOF
```

The expected suffix is that literal 19-character string: `<think`, two newlines, `</think>`, two newlines.
It starts with `<`, not a space:

```text
'<think>\n\n</think>\n\n'
```

The template's own system turn is part of every prompt. With no system message in the context,
Nanbeige's template writes its default one: a Chinese sentence introducing the model as 南北阁, made
by BOSS直聘. The clone is trained with that turn in place, exactly as the bot renders it, and the bot
replaces it only when it has a conversation wall to send (the wall is a system turn of its own, and the
template uses the first system message instead of its default). The serving path below (`--llama-url`
in step 6) writes no wall, since the server has no adapter-off switch. So a stranger's first prompt is
the base model's introduction, not a description of you; your replies carry the voice.

If the suffix is missing or doubled, prepare stops with
`PrepareError: chat template: the prompt does not end with the empty think block of non-thinking mode`.
If the suffix is right but the template renders an assistant turn differently from the generation prompt,
so the prompt is not a prefix of the full conversation, it stops with
`PrepareError: chat template: prompt tokens are not a prefix of the full conversation`. Prepare checks
the encoded token ids, not the text: a tokenizer may merge the prompt's last characters with the
reply's first ones, so the text can be a prefix while the ids differ. This check is the one that
decides, and the text check above is only an approximation (it can pass where prepare then stops).
The suffix message also names the chat id, the expected suffix and the prompt's tail shape (letters masked as
`x`, so no message text reaches an error or a log). Common causes: the template ignores `enable_thinking`
and keeps thinking mode on, it emits the block twice (once for an assistant turn and once for the
generation prompt), it emits the block in only one of those two places, or it ends after the opener
without the closer. Encoding and decoding the text again proves nothing: the check is on the token ids
of the rendered text.

For the synthetic example without any tokenizer directory, `tools/recipe_check.py` (above) is the
stand-in path: it runs prepare with an in-memory ChatML tokenizer, the same one the tests use, so no
packages and no download are needed. To try prepare with the real tokenizer, download only the tokenizer
files from the model's public Hugging Face repo (the one README.md links): `tokenizer.json`,
`tokenizer.model`, `tokenizer_config.json`, `special_tokens_map.json` and `added_tokens.json` (about 21 MB;
nothing else is needed in the directory). One command does it (`hf` from `pip install huggingface_hub`),
with the files named after the repo id so they are fetched exactly, not by glob:

```sh
hf download Nanbeige/Nanbeige4.3-3B tokenizer.json tokenizer.model tokenizer_config.json special_tokens_map.json added_tokens.json --local-dir <tokenizer directory>
```

Passing filenames together with `--include` makes the CLI warn that it ignores `--include`; use one or
the other. The base weights you download for training carry the same
directory. No command here writes a stand-in tokenizer directory. `tools/recipe_check.py`
prints counts only, not a data file.

`--max-lead-seconds N` keeps only the replies that follow a message within N seconds (the pairs
variant, for the next run); the manifest records it. The default output is unchanged.

The owner id is how the export names you (`user1000` in the synthetic example; in the simple
dialogs format the export carries `owner_id` itself, e.g. `1000`, but `--owner-id` is still a
required argument: pass that value, `--owner-id 1000`). It writes `train.jsonl`, `held_out.jsonl` and
`manifest.json` (counts and lengths only), readable by you only.

Every line of `train.jsonl` and `held_out.jsonl` is one example, already tokenized:
`{"input_ids": [...], "loss_mask": [...]}`, two lists of the same length.

- `input_ids`: the whole conversation as token ids, system turn and context turns, then the
  generation prompt, then your reply.
- `loss_mask`: `0` on every prompt token and `1` on your reply's tokens, including the end-of-turn
  token after it. Training sets the labels to `-100` where the mask is `0`, so the loss is counted
  on your reply only.

So the context is the prefix with mask `0` and the target the suffix with mask `1`; decoding
`input_ids` with the same tokenizer shows both. The rows are one per reply, not one per chat, and
`manifest.json` holds their counts and lengths, no text.

## 4. Train

A (Q)LoRA on Nanbeige4.3-3B, refusing to start if the GPU has too little free memory (rows 2.1 to 2.4).
The base weights are 8.3 GB and are downloaded on the first run, so a slow download is normal. On a
12 GB GPU the run is 4-bit base weights (QLoRA) with gradient checkpointing; row 2.0 is the spike
that proved it fits and row 2.3 the real run.

The smoke run (row 2.1) trains a tiny stand-in Llama model on CPU from the prepared data and writes
an adapter plus a run record (`run.json`: config, seed, versions, losses, the data manifest hash):

```sh
python3 -m pip install torch transformers peft accelerate
python3 -m finest_tunes.train --data <prepared directory> --out <run directory>
```

`--device cuda` refuses to start when the GPU has less free memory than `--min-free-mib` (default
11 GiB) and never stops another process. The rendering is shared with the bot and the evaluation
(row 2.4): every prompt and target goes through the chat template in non-thinking mode, so a target
starts with the empty think block and the loss mask covers only your reply after it.

The real run (row 2.3) needs the base model directory and a prepared export:

```sh
python3 -m finest_tunes.train_qlora --data <prepared directory> --base <base model directory> \
    --out <run directory> --epochs 2 --micro 4 --accum 4 --seq 512 --ckpt-every 100
```

It writes the adapter and the same `run.json` record (config, versions, losses, data manifest hash),
each file readable by you only. The loop trains whole epochs in shuffled order, accumulates gradients
over `--micro`-sized micro-batches (`--accum` of them per optimiser step), warms up then cosine-decays
the learning rate, applies LoRA dropout, right-pads a micro-batch, and saves `ckpt-<step>/` with the
optimiser state every `--ckpt-every` steps; `--resume` continues from the newest one, replaying the
same example order. `--max-steps N` stops early for a smoke run, and `--seq` sets the window (512 by
default). Check free GPU memory first; never kill another process to get room.

## 5. Evaluate

Four of the six run with the standard library alone: style, blind, memorisation and mirror. The
other two:

- held-out likelihood: torch and peft, and a prepared split with held-out rows.
- conversation scorer: the base model on GPU (in-process) or a llama.cpp server (`--llama-url`).

Run bare, the conversation scorer refuses with `--base and --adapter are required unless
--llama-url` (the full line also names injected reply_fn and loglik) — `--no-loglik` alone does not
lift that. The memorisation report carries the adapter and run identity only when `--adapter` and
`--run-json` are given, which step 7 needs.

Six checks: held-out likelihood, style statistics, the blind test you take yourself, the
memorisation probe, the conversation-coherence scorer and the mirror-probe scorer (rows 3.1 to 3.8).
Each is a separate command today, not one `eval` subcommand:
```sh
# held-out loss of base versus base plus adapter (row 3.1; needs torch and peft)
python3 -m finest_tunes.eval_likelihood --data <prepared directory> --run <run directory>
# same on the real 4-bit base and adapter, with the training windowing (row 3.5; --limit N for a quick run)
python3 -m finest_tunes.eval_likelihood --data <prepared directory> --run <run directory> --base <base model directory> --limit 40
# style statistics of a JSON list of replies (row 3.2; standard library only)
#   <replies.json> is a JSON list of strings: ["Hi! How was your day?", "ok, see you tomorrow"]
python3 tools/eval_style.py <replies.json>
# blind pairs and their key, then score your guesses (row 3.3)
#   <real.jsonl> and <model.jsonl> are one JSON object per line, in the same order and with the
#   same number of lines (the same held-out contexts): {"reply": "Hi, what's up?"}
#   <guesses.json> maps a pair id to the side you guessed: {"00000": "a", "00001": "b"}
python3 -m finest_tunes.eval_blind make --real <real.jsonl> --model <model.jsonl> --seed 1 \
    --pairs <pairs.json> --key <key.json>
    # add --trim when the model's replies are much shorter than yours: both sides are cut to the
    # shorter length, so length alone does not give the real reply away
python3 -m finest_tunes.eval_blind score --guesses <guesses.json> --key <key.json>
    # the score is a JSON line: pairs, correct, correct_rate, chance_correct, chance_rate,
    # p_one_sided. chance_correct is what a guesser who only names the key's larger side gets
    # without reading anything, and p_one_sided is the chance a coin flipper scores that high;
    # read the guess against those, not against half.
# conversation coherence over the scripted chats (row 3.7; --llama-url for the bot's own reply path)
python3 tools/eval_conversation.py --base <base model directory> --adapter <adapter directory> --out <summary.json>
# memorisation probe over sampled replies (row 3.4; standard library only)
#   <replies.json> is a JSON list of strings, sampled from training contexts: ["sounds good, I'll be there at 6"]
#   <corpus.json> is a JSON list of strings, other people's messages from the training data:
#   ["meeting moved to 7", "did you get my file?"]
python3 tools/eval_memorise.py <replies.json> <corpus.json> --adapter <adapter directory> --run-json <run.json>
# mirror probe: your messages versus the clone's replies (row 3.8; standard library, counts only)
#   <owner.json> and <clone.json> are JSON lists of strings: ["where are you?", "on my way"]
python3 tools/eval_mirror.py <owner.json> <clone.json>
```

Each `<...>.json` above is the bare value the tool reads, never a wrapper object: a JSON list of
strings (`["Hi!", "ok"]`), except a blind test's `guesses.json` (an object from pair id to `"a"` or
`"b"`) and the style tool's optional `CONTEXT.json` (a list of lists, one per reply). A wrapper such as
`{"replies": [...]}` or a list of objects crashes the tool (`KeyError: 0` in `eval_style.py` with a
context, `TypeError: normalize() argument 2 must be str, not dict` in `eval_memorise.py`); each tool's
`--help` states the exact shape.

The memorisation probe's `--adapter` and `--run-json` record the adapter and training run identities
in the report, which step 7 checks (a report made without them cannot be published); `--n` and
`--rare-max` set the run length and the rare-word count, and `--canary TEXT` adds the canary count.

The real adapter was evaluated with the first, second and fourth checks (row 3.5); the numbers are in
[acceptance.md](acceptance.md), and the blind test on it (row 3.6) is the owner's.

The conversation-coherence scorer (row 3.7) plays the thirteen scripted synthetic chats (twelve short, one
fifty-turn) through the bot's memory window and prints counts and rates as JSON, never text. The window is
`--memory-window` (default 50, the same value as the bot's `--context-messages`). By default the scorer builds a
bare `ChatContext(window)`: it keeps the last turns verbatim and drops older ones, where the bot with a
summarizer folds them into a conversation wall sent as a system turn. On the public chats at 50 only the
fifty-turn chat differs (the bare window sends 50 messages; the bot's context holds 60 at its peak: 50 verbatim,
the wall turn and up to nine pending turns), and at 8 the bare window keeps 520 messages where the bot's context
holds 2136; a wall-folding variant gave the same summary on a stand-in reader (every rate and the mean margin
equal), so no recorded rate moves, but read a rate as the verbatim window's, not the walled bot context's.
`--summarize-wall` runs the bot's walled context instead: evicted turns are folded by the base model (adapter
off) into the wall every 10 of them, exactly as the bot does, at the cost of extra generations.
A reply that hits the
150 s wall (`REPLY_WALL_SECONDS`) is counted as `cut_by_time` in its record and in the summary, so a
truncated reply is not read as a short answer. Each check is summarised as `rate` over the replies it could
judge, and as `rate_if_undecided_failed`, which counts every reply it left undecided as a failure: the
on-topic check skips a reply with fewer than 3 content words (a blank reply is not skipped: it counts
as a failure), so the two rates differ and the bar should be
read against the conservative one. The context-sensitivity check is skipped too when the history cannot be
shuffled (a first turn has one turn of history, or every earlier turn has the same text): on the short-chat
runs 28 of 40 replies are judged and 22 pass (78.6%), but 55.0% if the 12 skipped ones count as failures,
below the 60% bar. `--min-content-words` moves that minimum (default 3): at 1 every reply
with any content word is judged, so a short answer counts instead of leaving the denominator. With the real adapter
it needs the GPU; `--no-loglik` skips the context-sensitivity check.

The context-sensitivity margin is the reply's per-token likelihood in its real context minus the mean over
20 shuffled contexts (`MARGIN_SHUFFLES`), not one: one shuffle is a single random draw, so its verdict moved
with the seed. On the one-turn stand-in reader the pass count over eight seeds ranged 20 to 31 of 77 with
one draw (25 on the run's own seed); with 20 draws it is 61 of 77, within one reply across three seed strides.
The mean is also the lenient aggregation: it averages signed per-token deltas, so a few large wins can carry a reply that lost most of its draws. Counting how many of the 20 shuffles the real context beats (ties count against) and requiring 18 of 20 passes the k=3 stand-in 6 of 64 and k=5 1 of 51 instead of 61 and 51, while real recency readers pass 0 at every cut from 60% up; on the eight stored reply sets a first-turn reader clears the 0.02-nat mean bar on 366 replies but the 18-of-20 cut on 19. Read a margin pass with the other checks, not alone. Scorers that ignore the messages, read only the answered turn, or reward words absent from the context pass 0 of 77 at both 1 and 20 shuffles, so a pass still means content from the real order. The draws stay seeded and deterministic.
Each record also carries `margin_beats`, how many of the 20 shuffles the real context beat (ties count
against), and the summary its mean as `mean_margin_beats`. A reply counts as context-sensitive only when
both readings pass: the mean at 0.02 nats per token and at least a 90% share of the shuffles won
(`rank_passes`; 18 of 20 by default, `RANK_BEATS`), so a few large wins cannot carry a reply that lost
most draws. The cut is a share, not the count, because `context_margin` takes `shuffles`: an absolute 18
would fail a perfect 10 of 10 and pass 18 of 40.

`on_topic_by_script` splits the on-topic rate by the script family of the message answered, the first
word of a character's Unicode name after a compatibility decomposition (NFKC), so a fullwidth letter or a
letter with a combining accent counts as its plain script (`latin`, `cyrillic`, `greek`, `arabic`, `cjk`,
`none`). Any character whose name words include `IDEOGRAPHIC` or `KANA` is `cjk` too, so Han,
hiragana, katakana and the marks that stand in for them (the kana prolonged sound mark, the iteration
marks 々 〆 ゝ ヽ, the vertical kana repeats) read as one script. The floor matches exact words
against an English and a Russian stopword list, and Russian inflects, so it is harder on Russian, and
a pooled rate over mixed scripts hides that. Read on topic per script, not only pooled.

`on_topic_by_reuse` splits the same judged replies at a reuse share of 0.5 (the share of a reply's
word bigrams that also occur in the chat): `mostly_reused` on one side, `mostly_new` on the other. An
on-topic pass on the reused side is weak evidence that the reply answered, because the floor only asks
whether the reply's words occur in the chat. A reply with no bigram (one word or none) is in neither
side. On the eight stored reply sets at `--min-content-words` 1, under the whole-chat scope
(recorded 2026-12-22, before the user-only fix), all 323 mostly-reused replies are on topic against
216 of 381 mostly-new ones, so read the pooled rate with that split, not alone. Per set the
mostly-reused side passes all of its replies, 24 to 50 of 24 to 50 (replayed from the stored sets,
row 3.7), so the all-323 figure is not one set's luck; 10 replies without a bigram are left out of 720.
Under the user-only scope the split is empty: replayed the same way at min 1, all 704 judged replies
fall below 0.5 (165 on topic), so the caveat no longer applies to the pooled rate below.

`on_topic_by_chat` is the same replies counted per chat, keyed by the chat's name or id, with
`applicable`, `passed`, `replies`, `rate` (judged replies only, null when none was judged) and
`rate_if_undecided_failed`. The pooled rate is not an average over chats: the fifty-turn chat alone
is 400 of 720 stored replies (whole-chat scope, recorded before 2026-12-22), so read the bar against the worst chat, picked on
`rate_if_undecided_failed` like the pool. At the default minimum on the eight stored reply sets the
worst chat is 0% in seven of the eight runs (12 or 13 chats each) and the best is 100%, while the
pooled rate is 82.4% (533 of 647) under the whole-chat scope; `tools/replay_on_topic_interval.py`
replays the same sets with the reference on the user's turns only, as the scorer reads it since
2026-12-22, and gives 24.9% (161 of 647, user-only scope) at that minimum, so read the bar against the worst chat there too.
It prints one JSON object: `files`, `chats`, `min_content_words`, `on_topic`, `rate`, `wilson95` and
`chat_bootstrap95` (the percentile interval resampling whole chats, so quote `boot_seed` and `boots` with
it), `boot_seed`, `boots`, `worst_chat` and `best_chat`. A row whose messages hold no user turn is
skipped, and when nothing was judged `rate` and both intervals are null instead of a crash.
`chat_bootstrap95` can also be null alone, with `rate` and `wilson95` still printed: no resample of the
chats had a judged reply (an empty chat map, or every resample drawing undecided replies), so the
bootstrap rate is undefined.

The summary's `bar` block (`bar_verdict`) is each check's rate against the row's pass bar (`BARS`:
non-empty and not echo 100%, same script 95%, on topic 70%, context-sensitive 60%), read on
`rate_if_undecided_failed`, never on the applicable-only rate. For on topic it also names the worst
chat and fails when that chat is below the bar, since the pooled rate can clear it on the fifty-turn
chat alone; that reading does not depend on the pooled row, so a stored summary that kept the
per-chat counts but lost the pooled `on_topic` counts still reports the worst chat, and a chat under
the bar fails the check while a chat that clears leaves the check at the pool's verdict (undecided
when there is none). A per-chat row from before `replies` and `rate_if_undecided_failed` were kept is
read from its `applicable`, `passed` and displayed `rate`, and a chat with no judged reply (every
reply undecided) is read at 0.0, the conservative rate's reading, rather than 0 of 0. `pass` is null
when a check judged nothing, and `bar.passed` is true only when every check
passes. The run's template head is read there too (`template_head_kept`, 100% of the prompts that could
be judged): it is not one of the five scores but the row requires it, so a run that lost it does not
pass even when every rate clears. Turn 0 of each chat is undecided by design (one turn of history), so
it is the one check read on the applicable rate, and its entry prints both. The bars are a floor, not
a verdict that the clone answers well: the on-topic floor is a
bag-of-words overlap, so it cannot tell an answer from the same words rearranged, and the owner's blind
test (row 3.6) is the check that reads that.

The displayed rates are rounded to three places, but `pass` is read from the exact counts: 113 of 119
same-script replies prints 0.95 and does not clear the 95% bar, while 19 of 20 does. So a rate that
reads exactly at a bar can still be a fail; read the count if it matters.

A run can stall with no reply and no error message. On an idle GPU one short-chat run produced
nothing for about 15 minutes and was stopped, while the same script finished in 157 s and 172 s on
other runs, and the 172 s rerun's summary is byte-identical to the 157 s one: the stall is
intermittent, not a different result. A probe that watched the host during one stall saw the GPU
idle while the CPU was saturated and the disk under heavy I/O, so a busy machine can be part of
it. The stalling step is not stable between runs: one timed probe stalled in `TopK`, an earlier
one finished `TopK` quickly and stalled in `TopP`, and the multinomial draws that looked slow in
one run took about a second in a rerun (a 186 s draw did not reproduce), so no single sampling
step is proven to be the cause. Nor is high load required: at load averages of 5 to 15, well under
the 22 to 31 seen during the longer stalls, three runs still hung in `TopK` (94.7 s, then 280 to
290 s), while `torch.topk` alone on the same 166144-element row returns in under 0.05 s. Nor is a
slow draw a property of the loaded process: two loaded-model reruns on 2026-12-19 took 0.1 to 0.4 s
per draw on the same row (one fresh-vector draw 0.23 s), with 5 GiB of the 12 GB device still free
and no change in allocator counters before or after a draw, so the earlier 13 s and 5.7 s draws did
not reproduce and were most likely host contention, which the host probes also point to. Host
contention is a factor, not a proven single cause. On 2026-12-20 two loaded-model runs on a
busy host (load average 8 to 14, two CPUs, no compute app on the GPU) each finished one forward
pass (1.8 to 2.2 s) and then did not finish the first `TopKLogitsWarper` call within the
remaining 240 to 270 s, even though the installed warper is only `torch.topk`, a comparison and
`masked_fill`, and bare `torch.topk` on the same row is fast; a repeat run that would time the
sub-ops separately hit the same wall before writing them. The stall is intermittent and row 3.7
keeps the record. If no reply arrives, check
`nvidia-smi` and the machine's load, stop the run and start it again before suspecting your setup;
never kill another process to get room.
`--dialogues <file>` also scores extra chats from a private JSON file, in addition to the thirteen
built in: a list of objects with a string `name` and a list of string `turns`, the same shape as the
scripted ones (say held-out owner chats from `$FT_HOME`), kept out of the repository. Their `name` is
never printed: the summary labels them `private-1`, `private-2`, ... by position, since a real chat's
title or a person's name would otherwise land in the counts output.
With `--llama-url` the replies come from a llama.cpp server that has the adapter loaded (the bot's
own reply path), so no GPU is needed in this process: it still needs `--base` for the tokenizer, and
the context-sensitivity check is skipped because that path returns no per-token likelihood.
Both reply paths are seeded, so two runs with the same adapter and window reduce sampling noise:
with `--llama-url` the server samples from a fixed seed (0), and the in-process transformers
path seeds torch before each reply from the chat and the context length. They do not reproduce
turn for turn: a run's long chat feeds its own earlier replies back into later prompts, so one
early difference cascades (the twelve short chats agreed in a same-seed pair, the long chat did
not, 23 of 25 comparable turns differing; docs/acceptance.md row 3.7, 2026-12-21). Read two
runs as the same setup sampled twice, not as a bit-identical replay. The bot itself keeps
sampling (no seed).

```sh
python3 tools/eval_conversation.py --base <base model directory> --adapter <adapter directory> \
    [--memory-window 8] [--no-loglik] [--out <summary.json>]   # 8 only for a matched rerun; omit for the bot's 50
# or through a llama.cpp server with the adapter loaded (no GPU here; context sensitivity skipped):
python3 tools/eval_conversation.py --base <base model directory> --llama-url http://127.0.0.1:8080
```

Its tests run with `python3 -m pytest tests/test_eval_conversation.py` and need no GPU.
The summary also carries `template_head_kept`: for every reply the tool renders the prompt the bot would
send (its own truncation at the 8192-position bound minus the reply cap) and checks that the chat template's
head is still at its start. A prompt cut at its start is the case the bot's window can produce with one
oversized turn, and it is reported rather than assumed. The first turn of a chat is undecided (there is no
second turn to locate the head against).

The mirror-probe scorer (row 3.8) compares two JSON lists of texts, your own messages and the clone's
replies, on length, script share, punctuation, emoji, terminal punctuation and character trigrams,
and prints counts and distances as JSON, never text. It has no absolute bar: it builds a null from
your own messages, drawing one side the size of the clone and measuring it against the rest, and the
clone counts as CLOSE only if its distance to you is no farther than the 95th percentile of that
owner-versus-owner spread. Below 30 texts on either side it gives no verdict (`INSUFFICIENT`) and
`clone_within_spread` is null: the distances are still printed as diagnostics, but the spread comes
from a handful of messages, so it is not a closeness answer. With enough texts, any blank reply in
the clone's list makes it FAR instead of CLOSE (`clone_blank` counts them): blank means no visible
character, the same rule as the conversation scorer, so empty, whitespace, a zero-width space, a
BOM, a lone combining mark or a control character all count. `clone_within_spread` stays null there
too: a blank clone is not within your spread, it is not measured against it.
Read CLOSE with care. On small sets a CLOSE is weak evidence: the score's scalar terms are blind to
word order, so a clone built from your words in a shuffled order can still read CLOSE (row 3.8 and
docs/design.md). The tool gives no verdict when there are fewer than 30 texts on either side, or
fewer than 30 distinct owner texts off the clone-sized side: that is also where the null's large
side would have to be topped up from texts already on its small side. A FAR just above that line
(exactly 30 or 31 owner texts) is still not trustworthy: the two sides overlap by a text or so,
and a same-style clone can read FAR (row 3.8). Near the bar one seeded null can decide the verdict
by sampling noise: `--null-seeds S` (default 1) pools S seeded nulls before taking the p95, so pass
it when a verdict sits close to the p95 (more splits also steady the sample: over eight seeds
the p95's spread falls from 0.004 at 50 splits to 0.0015 at 2000 on a 240-text set). It cannot decide a
clone that truly sits on the bar. Treat any verdict as a hint, not an answer. Counts and
measurements are in docs/acceptance.md, row 3.8.
The probe that produces the replies is the bot's `/probe` and `/skip` (row 3.8), enabled by starting the
bot with `--probe-prompts <pool.json>` (there is no built-in default: `examples/mirror_prompts/prompts.json`
is a ready-made pool of 72, and `python3 tools/mirror_prompts.py` writes a 65-prompt one to
`$FT_HOME/probe/prompts.json`; `--probe-dir` defaults to
`$FT_HOME/probe/`). `/probe` sends the next pool prompt; your next message (its text is only the trigger)
generates a clone reply to that prompt alone, with no conversation context read or written, and records
prompt and reply; `/skip` records the pending prompt as skipped without generating; `/probe done` ends
the run. A failed or empty generation leaves the prompt pending, so your next message retries it. Records
are saved after each step (`probe.json`, mode 600, directory mode 700), so a restart resumes at the pending prompt:
a saved probe state that does not check out (an index that is not a whole number or does not match the
records, a pending prompt that is not the next pool prompt, a record whose skipped flag disagrees with
whether it has a reply, a non-boolean active flag) is dropped with one line on stderr and the probe starts
empty.
Confirmations carry counts only. Keep its files under `$FT_HOME/probe/`. Both prompt pools are public
and synthetic (`examples/mirror_prompts/prompts.json`, 72 prompts, English only; `tools/mirror_prompts.py`,
65 prompts, in English and Russian), with no chat text or personal detail.
Its bot tests are in `tests/test_bot.py`; the scored run is the evaluator's.

```sh
python3 tools/eval_mirror.py <owner.json> <clone.json> [--seed 0] [--splits 200] [--min-n 30]
    [--null-seeds 1]
```

Its tests run with `python3 -m pytest tests/test_eval_mirror.py`.

## 6. Serve

A Telegram bot that answers only your account; everyone else gets nothing (rows 4.1, 4.2). With
`--adapter` it loads the 4-bit base on the GPU with the adapter on top; with `--llama-url` the weights
(and the adapter) live in a llama.cpp server (row 4.3) and only the tokenizer is loaded here. Either
way it sends your account a fixed ready message once a warm-up reply worked (suppress it with
`--no-ready-message`), then polls. The token is read from `FT_BOT_TOKEN` or from a file under `$FT_HOME`
(`$FT_HOME/bot/token` by default, or `--token-file`), never from the repository or the command line.

```sh
python3 -m finest_tunes.bot --owner-id <your numeric id> --base <base model directory> \
    --adapter <adapter directory> [--context-messages 50] [--state-dir <dir>]
# or with the weights in a llama.cpp server that has the adapter loaded (row 4.3):
python3 -m finest_tunes.bot --owner-id <your numeric id> --base <base model directory> \
    --llama-url http://127.0.0.1:8080
```

Your text messages in a private chat get a reply; anything else (other senders, messages from a
group or channel, non-text) gets nothing. It keeps the last `--context-messages` turns per chat
verbatim (50 by default): when older turns fall out, every 10 of them are folded into a short
conversation wall (at most 250 words, written by the base model with the adapter off, so it does
not need a second copy of the weights), which is put in the prompt as a system turn. With
`--llama-url` there is no wall: the bot keeps the last turns only, because the server has no
adapter-off switch here. The prompt is bounded to 8192 positions minus the reply cap: when it is
too long, the oldest whole turns are dropped first, and the wall and the template head stay; the
start is cut only when the wall plus the one turn left still does not fit (a single oversized turn,
or a long wall with a long turn). In that cut the newest turn can lose all of its text, so the reply
may answer a prompt with none of your message in it. `/reset` or `/clear` wipes one chat (its
turns and its wall) and answers `context cleared`; `/wall` shows the wall. The per-chat state is
saved after every change under
`--state-dir` (a directory, default `$FT_HOME/bot/state`; the file is `conversation.json`,
mode 600: it holds message text, so
keep it private), so a restart keeps the thread. A state file that cannot be read, or that holds an
entry of the wrong shape, is dropped with one line on stderr: the bot starts with empty contexts
rather than failing the first prompt. A failed generation sends nothing and logs only
the exception's type; a failed summary keeps the turns for the next try. It needs `torch`,
`transformers` and `peft` (the `--llama-url` path needs only `transformers` for the tokenizer). While it generates, the chat shows
`typing`, and a reply stops at 150 s of wall clock, sending what exists. Replies are sampled
(temperature 0.7, top-p 0.9, top-k 40, repetition penalty 1.1, no repeated 3-gram) with a 512-token
safety cap: a reply normally ends at the chat-end token, and only one that reaches the cap or the
clock is sent cut. A reply drops a leading empty think block, speaker labels and an echo of your
message. With `--llama-url` the same prompt ids, sampling settings and stop string go to the server's
`/completion` stream (its repeat penalty is windowed and it has no 3-gram rule, so replies are not
bit-identical); the wall clock and the connection close still bound it. Long replies are split at
4000 characters (Telegram's limit is 4096). The fake-server tests cover
malformed, non-list and stranger replies, the reply cleaning and the splitting (rows 4.1, 4.2 are
`verified`), and the real clone ran as a bot for the owner next to the older bots (row 4.4 is
`verified`). `recipes/` holds placeholder systemd user units for the bot and for a llama.cpp server
with an omp model entry (row 4.3).

## 7. Share (optional)

The publish step refuses unless the memorisation probe passed for this adapter and this training run
record, and you confirmed it yourself (row 5.1; sharing itself is the owner's decision, row 5.2).
It recounts the report from the replies and corpus, so give the exact files the probe was made from,
and the `run.json` of the run the report names (the report records its sha256); declare the canary
explicitly: `--canary TEXT` (the string planted in the run's corpus) or `--no-canary`. Exactly one
of the two, and it must agree with the probe run: a report made with a canary cannot be published
with `--no-canary`, and the reverse is refused too.

```sh
python3 -m finest_tunes.publish --adapter <adapter directory> --run-json <run.json> \
    --report <memorisation report> --replies <replies.json> --corpus <corpus.json> \
    --confirm <confirmation file> --out <a directory under $FT_HOME> (--canary <text> | --no-canary)
```

By default the gate allows no reply that shares an 8-word run with other people's messages, a
rare-word rate of 0.05, at least 20 judged replies, n at most 8, a rare-word threshold of at least 2
and a corpus of at least 100 messages; `--max-shared`, `--max-rare-rate`, `--min-count`, `--max-n`,
`--min-rare-max` and `--min-corpus` loosen or tighten each (`python3 -m finest_tunes.publish --help`
lists them).

The confirmation file is yours and must name the adapter's sha256: any text containing it will do, no
JSON and no key name is read. The hash is `adapter.sha256` in the memorise report from step 5
(computed over the adapter's files, as `finest_tunes.identity.adapter_sha256`), and it must be the
same adapter the report names:

```sh
python3 -c 'import json, sys; print("I confirm sharing adapter", json.load(open(sys.argv[1]))["adapter"]["sha256"])' \
    <memorisation report> > <a directory under $FT_HOME>/confirm.txt
```

When the gate passes it writes
`model-card.md` with identities, thresholds and counts, never text, and uploads nothing. The gate is
row 5.1 and is `verified`; whether to share the adapter is row 5.2, the owner's decision.

## 8. Replies from your account (optional)

Rows 7.1 to 7.7: instead of you messaging the clone bot, the clone answers your contacts from your own
account, and only in chats you opened. This step has no command yet, on purpose: nothing wires the
listener to the send path until row 7.7, which waits for your go-ahead. The pieces are library code
with tests, and design.md ("Replies from your account") has the rules:

- `finest_tunes.disclosure` keeps the disclosure record: a chat opens only after the fixed notice
  was delivered there and its message id was confirmed.
- `finest_tunes.account.send_from_owner_account` is the one function that sends; it refuses
  unless the chat is enabled (the `/drafts` allowlist, row 7.1), disclosed and not silenced.
- `finest_tunes.listener.AccountListener` only reads; `finest_tunes.reply_loop.ReplyLoop` queues
  a contact's incoming messages and replies through that send function. It never queues messages
  your account sent (`out`), so the disclosure and the clone's own replies cannot trigger a reply.
- `finest_tunes.silence` holds the stop, the six-hour pause after your hand reply and `/clone off`.

Of these owner commands the bot from step 6 handles `/drafts` (add, remove, list) today, plus `/probe`, `/skip` and `/probe done` when it was started with a prompt pool (step 5); `/clone off` and `/clone on` exist only as `finest_tunes.silence` methods with tests, since no command wires the account path yet. Run the tests with `python3 -m pytest tests/test_account_send.py tests/test_listener.py tests/test_disclosure.py tests/test_disclosure_server.py tests/test_silence.py tests/test_bot.py` (`test_disclosure_server.py` drives the reply loop end to end; `test_bot.py` covers `/drafts` and the probe).

## What to do meanwhile

Read [design.md](design.md) for the choices, [privacy.md](privacy.md) before touching real data, and
[acceptance.md](acceptance.md) for what actually works. The steps needing the real GPU, the real
adapter or the owner wait on rows 3.6, 4.5, 5.2 and 7.7.
