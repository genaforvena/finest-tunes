# finest-tunes

Make a small language model that writes like you, from your own Telegram history, and serve it as
a bot. Everything needed is a recipe here (CC0, public domain): export, data preparation, LoRA
fine-tuning, evaluation, a privacy check before anything is shared, and a Telegram bot to talk to
your clone (served by transformers or by a llama.cpp server).

**Nothing private is in this repository, by construction.** Your chats, your tokens and any
weights trained on them stay on your machine. See [docs/privacy.md](docs/privacy.md).

Status: under construction. The synthetic path runs end to end, real QLoRA training and the
real-adapter evaluation have run on the owner's machine, and the clone has run as a bot for the
owner; switching to it and judging how it talks, and the owner's other checks, are still open.
Of the 37 rows in [docs/acceptance.md](docs/acceptance.md), 33 are `verified` and four need the
owner (3.6, 4.5, 5.2, 7.7). That table says what works and what is still
to do; this page only claims what is `verified` there.

## The path

1. **Export** your chats with Telegram Desktop (Settings, Advanced, Export Telegram data, JSON), or
   fetch them directly with Telethon.
2. **Prepare**: turn the export into training examples (the last few turns as context, one of your
   replies as the target; loss is counted on your replies only). A silence longer than a set time
   starts a new conversation, except before one of your replies: the message it answers stays in
   view however long the gap.
3. **Train** a (Q)LoRA on [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) on one 12 GB GPU.
   The base weights are 8.3 GB: the first download can be slow.
4. **Evaluate**: held-out likelihood against the base model, style statistics, a blind real-versus-model
   test for you to take (its score reports the chance baseline beside your count, so an uneven key
   cannot read as skill), a memorisation probe, scripted multi-turn chats that check the bot stays
   coherent in context (each reply also scored for being likelier in its real context than in a
   shuffled one, for staying on topic against the chat so far, and for keeping the prompt's template
   head at its start; the margin is a mean over 20 shuffles, and a reply counts as context-sensitive
   only when it also wins at least 90% of the shuffles it was scored against (18 of 20 by default;
   scored against no shuffle at all, the margin is undecided, not a pass),
   compares the clone's style with yours against how much your own messages vary (your repeated
   texts count once; it gives no verdict below 30 texts a side or when fewer than 30 distinct owner
   texts are left off the clone-sized side, a FAR at exactly the minimum size is still not
   trustworthy, a blank clone reply is FAR, never CLOSE, and CLOSE itself is weak evidence: the
   score is blind to word order, so trust FAR more than CLOSE, and the one real probe that read
   CLOSE did so with a clone about twenty times the owner's mean reply length, so read CLOSE as
   "not far", not "good"). The mirror probe (row 3.8) compares your messages with the clone's
   replies on counts and distances only, against a null drawn from your own messages, and reads
   CLOSE or FAR (or no verdict when there is too little text): near its bar the verdict depends on
   the null's seed, so `--null-seeds` pools several (docs/recipe.md). The scripted
   chats are a hard bar (row 3.7 is `verified`): at the bot's own
   window of 50 turns no stored run cleared it either (the eight stored reply sets fail on their worst
   chat, eight to twelve of thirteen chats under the 70% bar; recorded under the whole-chat scope,
   the twelve short chats are 3 of 35 at seed 0 and 5 of 35 at seed 1 (whole-chat scope, recorded before 2026-12-22), and re-scored against the
   user's messages only no run clears the bar either, 165 of 711 at min 1), and the fifty-turn chat's
   42 of 50 (whole-chat scope, recorded before 2026-12-22) is not a pass either: its fifty
   turns draw from one fixed pool of 22 distinct words (24 draws, 15 of them content words after the
   stopword list and the four-letter minimum), so any reply of pool words shares every content word
   with the chat and the floor is vacuous there (docs/design.md).
   The untuned base model misses the same on-topic bar on those chats (23 of 40, whole-chat scope, recorded before 2026-12-22), so the floor is not
   only an adapter problem. Capping both runs at 32 new tokens (whole-chat scope, recorded before
   2026-12-22) keeps the base's lead (on topic 22 of
   40 against the adapter's 3 of 34, whole-chat scope, recorded before 2026-12-22, base at or above the adapter in every chat, strictly ahead in
   8), so it is not only the base's longer
   replies; the cap bounds length without matching it (the base hit the cap on all 40 replies, the
   adapter stopped early on 34). The on-topic check is also weaker than its name says: it passes a
   reply when at least a tenth of its content words (after dropping common English and Russian
   function words) appear anywhere the user has said so far in the chat, so it mostly rewards echoing
   the message answered (over 574 judged replies, whole-chat scope, the answered turn alone explains 464 of the 512 passes,
   and a context from another chat still passes 19%, whole-chat scope), and it leaves replies with fewer than three
   content words out of its rate (`--min-content-words` changes that; the summary also prints the
   rate with those counted as failures). Since 2026-12-22 the model's own earlier replies are not
   in scope: the scorer reads the user's turns only. Under that scope the eight stored reply sets
   are 165 of 711 on topic at min 1 (23.2%, 95% Wilson 20.3-26.4%, chat-cluster bootstrap
   15.5-27.8% at seed 0, user-only scope) and 161 of 647 at the default min 3 (24.9%, 21.7-28.4%, 18.0-30.9%, user-only scope); no run
   clears the 70% bar at min 1, one does at min 3 (user-only scope, docs/design.md, docs/recipe.md).
   The not-echo check counts the answered message only as whole
   words, so "is a test" does not count inside "tester", it flags the incoming repeated with its words
   in another order, and a short incoming repeated with filler ("Why not" for "Why?") is an echo too
   (row 3.7). The summary also splits on topic by script (a fullwidth letter or one with a combining
   accent counts as its plain script, and any character whose Unicode name words include IDEOGRAPHIC
   or KANA counts as cjk), because the floor matches exact words and Russian inflects, so it is harder
   on Russian replies; read that rate per script, not only pooled. A stem match (a four-character
   prefix) lifts the twelve short chats from 151 of 256 to 177 of 256 judged replies on topic (whole-chat scope, recorded before 2026-12-22), and a
   suffix-stripping stem reads 166 (whole-chat scope, recorded before 2026-12-22), still under the 70% bar: most of the 67 replies (whole-chat scope) sharing no word
   with the chat are answers to another subject, not inflections, so inflection is not what fails them.
   Those stem numbers are whole-chat scope, recorded before 2026-12-22; under the user-only scope the
   exact-match rate is lower (63 of 256 at min 3, user-only scope), so read them as a comparison of floors, not as the
   current rate.
   Under the older whole-chat scope, a reply that only reuses words already in the chat passes whether
   or not it answers: 271 of the 711 stored replies at min 1 (whole-chat scope, recorded before 2026-12-22) bring no new content word and all pass, so
   that pooled rate falls from 75.8% to 60.9% (or 37.7% if they count as failures) when set aside (same whole-chat scope).
   A pooled on-topic rate is not a binomial one: replies in a chat share its history and style, and
   the fifty-turn chat is 400 of 720 stored replies (whole-chat scope, recorded before 2026-12-22), so the user-only 23.2% has a Wilson interval of
   20.3-26.4% but a chat-cluster bootstrap of 15.5-27.8% (user-only scope, seed 0, 2000 resamples; the half depends on
   the seed, 15.3-28.2% at seed 1, user-only scope). Read the bar against the worst chat too, not
   only the pooled count. A blank reply counts as a topic failure, not an undecided reply, and a reply
   of only invisible characters (a control character such as NUL included) is blank too, so it cannot
   slip the non-empty bar.
   At the serving path (llama.cpp with the real adapter) the finished run is on topic 71 of 87
   (81.6% applicable, 78.9% counting undecided replies as failures, whole-history scope, recorded before 2026-12-22) pooled, but read per chat the bar
   still fails: the worst chat, s12-ru-hold, is 0 of 2, s11-ru-follow is 1 of 4 and s06-hold-flat is 1 of 3 (whole-history scope, same run),
   and the fifty-turn chat alone is 49 of 50 (whole-chat scope, same run) (docs/acceptance.md). That run is from before the user-only
   context, so its pooled number is under the older, easier scope: re-scored under both floors, the
   stored replies are on topic 68 of 85 with the whole history and 8 of 85 with the user's messages
   only (the fifty-turn chat 49 of 50 under the whole-history scope against 0 of 50 under the user-only scope), and 49 of that chat's 50 replies share a token
   with the model's own earlier replies, so most of the pooled rate was the reply agreeing with itself
   (row 3.7).
   The summary also gives each check's verdict against its bar, read on the conservative rate
   (undecided replies count as failures) and on exact counts when a run record kept them (an older
   record kept only the rates, and its displayed rate is read instead), with the worst chat's on-topic rate
   named: a pooled number at or above a bar can still fail, so a chat below it fails the check even
   when the pooled counts are missing from an older record (a chat with no judged reply reads 0.0).
   It reads the template head too: a run fails when any prompt it could judge lost the chat template's
   head at its start, even when every rate clears; a prompt whose turns were all cut is left
   undecided rather than passed (turn 0 of a chat is undecided there by design).
5. **Serve** your clone as a Telegram bot that, by default, answers only you in a private chat. It
   keeps a short memory per chat: the last 50 turns verbatim and a summary of the older ones
   (with `--llama-url` the server has no adapter-off switch, so there is no summary and only the turns
   are kept), saved under `$FT_HOME` so a restart keeps the thread (an unreadable or wrongly shaped
   saved state is dropped with one line on stderr and the bot starts empty); `/reset` or `/clear` forgets a chat,
   `/wall` shows its summary, and the owner-only `/drafts add|remove|list` keeps the list of chats
   where it may draft replies (row 7.1). Started with `--probe-prompts <pool.json>` (`examples/mirror_prompts/prompts.json`
   is a ready-made pool; `tools/mirror_prompts.py` writes another), it also runs the
   owner-only mirror probe (row 3.8): `/probe` sends the next pool prompt, your next message makes the
   clone answer that prompt alone, `/skip` drops it and `/probe done` ends the run; records stay under
   `$FT_HOME/probe/`, a restart resumes at the pending prompt, and a saved state that does not check out
   is dropped with one line on stderr and the probe starts empty.
   A prompt longer than the model's window drops its oldest whole turns first, keeping the summary;
   the start is cut only as a last resort, when the summary plus one turn still does not fit.
6. **Share** (optional): the publish step recounts the memorisation probe, refuses unless it passed for
   this adapter and this training run record, and you confirmed it yourself.
7. **Reply from your account** (optional, rows 7.x): one send function is the only path, and it sends
  only to chats you enabled and where a fixed disclosure is already on record (row 7.3). A read-only
  listener and the silence rules (a contact's stop, a six-hour pause after your hand reply, `/clone off`)
  are verified (rows 7.4, 7.5); letting the clone reply on its own is verified too (row 7.2), and the
  first real run against your account waits for your go-ahead (row 7.7).

[docs/design.md](docs/design.md) explains the choices; [docs/operations.md](docs/operations.md) says how
this repository is maintained.

## Try it without any data

`examples/` holds a synthetic chat in the real export format (Telegram Desktop JSON and the simple
dialogs format), so the data path can run without anyone's history: `python3 tools/recipe_check.py` runs
the reader and preparation steps on that data with the standard library only (`--train` also runs the
training step), and CI runs both. [docs/recipe.md](docs/recipe.md)
has the steps and [docs/acceptance.md](docs/acceptance.md) says what actually works.

Before you commit anything, check it for private data: `python3 tools/leakcheck.py --tracked` scans every
tracked file (or `--staged` for what a commit is about to add) for chat exports, weights, tokens and the
names in your local private-names list, and prints the file and rule but never the matched text. It needs a
git checkout; exit 0 is clean, 2 a finding, 3 could not run. Put your own names on that list first, or the
check cannot catch them: [docs/privacy.md](docs/privacy.md) says where it is read from and what it misses.

## Licence

This repository is CC0 1.0: no rights reserved. The base model, Nanbeige4.3-3B, is Apache-2.0: keep its
licence notice and read it before you share weights trained on it.
