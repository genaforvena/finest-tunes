# Design

Goal: a clone of one person that answers in their voice, built entirely from recipes in this
repository, from the person's own Telegram history, on one 12 GB GPU. A reader should be able to
repeat it for themselves without reading anything but these pages.

## Choices

- **Base model**: Nanbeige4.3-3B (`Nanbeige/Nanbeige4.3-3B`, Apache-2.0): 4.2 B parameters, a looped transformer
  with custom modelling code (`trust_remote_code`), 512K context, an agentic model with a chat template that has a
  thinking mode and XML tool calls. It replaces LFM3-1.7B (a first plan) because the same model can later also act as
  the owner in a coding-agent session (phase 2), and can be served to coding agents today. The weights are 8.3 GB in
  bf16, so on 12 GB the training uses 4-bit base weights (QLoRA) and gradient checkpointing; row 2.0 proves that fits
  before anything else depends on it. Replies are trained and served in the non-thinking format
  (`enable_thinking=False`: the assistant turn opens with an empty think block), so the clone answers at once.
  An earlier version of this idea used GPT-2; the evaluation compares against the untuned base so the gain is
  measured, not assumed.
- **Method**: (Q)LoRA on all linear layers, rank 32 and alpha 64 for the real run (rank 4 in the CPU smoke
  run), with dropout 0.05, gradient accumulation and a warmup-cosine schedule. Adapters are small, so trying
  again is cheap.
- **Input**: the JSON export of Telegram Desktop, one `result.json` for all chats or one per chat, or
  the simple dialogs format (`owner_id`, chats with `peer`/`peer_id`, messages with `id`, `from`, `out`,
  `text`, `ts`).
- **Example**: the last K turns of a chat as context, then a run of consecutive messages from you as the
  target. Context is rendered with the model's chat template; you are `me`, every other person in a chat
  is `P1`, `P2`, ... for that chat, so the model never needs a real name.
- **Gap cuts, one exception.** A silence longer than `--max-gap-hours` (default 6) starts a new
  conversation, so the context never reaches across it. An owner message that follows someone else's
  is the exception: it stays with the message it answers however long the silence, so a question
  answered hours later is one exchange with the question in view. Two messages from you, or two from
  other people, still split at the gap.
- **Loss on your turns only.** The model learns to answer, not to continue whoever spoke last, and does not
  learn to imitate other people.
- **Split by time.** The last part of each chat, by date, is held out; examples never straddle the cut, and a
  few whole chats are held out entirely. Random splits would leak neighbouring messages. Messages with the
  same timestamp are kept on one side of the cut, so the held-out share may be smaller than requested, never larger.
- **Scrubbing** (row 1.4): `finest_tunes.scrub` replaces numbers that look like phone, card or id numbers,
  emails, URLs and handles with placeholders and counts them per kind. `prepare` scrubs every context turn
  and reply before rendering, and its manifest records the per-kind counts (never text).
- **Serving**: a long-polling Telegram bot (`finest_tunes.bot`) that answers only the owner's account;
  every other sender gets nothing. By default it loads base model plus adapter on the GPU; with
  `--llama-url` the weights live in a llama.cpp server and the bot only streams from it with the same
  prompt ids, sampling settings and stop string. It keeps a bounded context per chat (the
  last 50 turns verbatim by default) plus a conversation wall: older turns are folded into a short
  summary written by the base model with the adapter off, and the whole per-chat state is saved
  under `$FT_HOME/bot/state` (mode 600, it holds message text) so a restart keeps the thread. The
  `--llama-url` path keeps the turns only: the llama.cpp server has no adapter-off switch, so it
  writes no wall.
  `/reset` or `/clear` clears one chat, `/wall` shows its wall, it sends nothing when generation fails,
  shows `typing` while generating, stops a reply at 150 s of wall clock, logs only counts and
  exception types and never message text, and reads its token from `FT_BOT_TOKEN` or a file under
  `$FT_HOME`. `recipes/` holds placeholder systemd user units for the bot and a llama.cpp server,
  plus a coding-agent (omp) model entry for the served model (row 4.3); there is no sandbox example.

## Replies from your account

A second way to use the clone, specified by rows 7.1 to 7.7: instead of you messaging the clone
bot, the clone answers your contacts from your own account, and only in chats you opened. The
allowlist of chats starts empty and changes only through your bot commands (`/drafts` add, remove,
list); it is stored under `$FT_HOME` (mode 600) and holds chat ids, never message text. A chat is
open only when you enabled it and a fixed disclosure was delivered there and confirmed, and the
disclosure comes before any clone reply. Exactly one function may send from your account
(`finest_tunes.account.send_from_owner_account`), and it checks both gates again; there is no
per-reply approval, no timeout and no auto-enable. The listener only reads: it never marks a chat
read, reacts, types or sends. A contact who writes stop or стоп silences the clone in that chat for
good, your own hand reply pauses it there for six hours, and `/clone off` stops everything (so far
`finest_tunes.silence` methods with tests, not a bot command); the
metrics are counts only (replies sent, times the contact noticed or asked, opt-outs, pauses).
Row 7.1 (the allowlist), 7.2 (the clone replying on its own), 7.3 (the single gated send),
7.4 (the read-only listener), 7.5 (silencing) and 7.6 (counts-only metrics) are verified, and
the first real run against your account needs your go-ahead (row 7.7).

## Evaluation

A lower loss does not mean a better clone: a previous experiment with another model scored well on held-out
text and failed in real use. So six independent checks, and the model counts only when all agree:

1. **Likelihood** of your held-out replies under base versus tuned.
2. **Style statistics**: reply length distribution, emoji and punctuation rates, language mix, how often
   the reply is empty or repeats the context.
3. **Blind test**: for held-out contexts, your real reply and the model's, in random order, with the key
   kept apart. You guess which is real; a score near chance is the goal, and the score reports that
   chance (the key's larger side) and the one-sided p beside your count, so a lopsided key cannot pass
   for skill. This needs you (row `owner`). `--trim` cuts
   both sides of a pair to the shorter length, so length alone does not give the real reply away.
4. **Memorisation probe** (`tools/eval_memorise.py`, row 3.4): sample replies from training contexts and
   measure verbatim overlap with *other people's* messages (a run of 8 words) and rare words (a word the
   corpus holds at most twice). It gates every publication, and `publish` also refuses unless the canary
   decision is explicit: the planted string was counted, or no canary exists in that corpus.
5. **Conversation coherence** (`tools/eval_conversation.py`, row 3.7): scripted multi-turn chats played
   through the bot's own memory window, each reply scored for being non-empty, in the script of the
   message it answers, not an echo, on topic and likelier in its real context than in a shuffled one.
   It is the check closest to how the clone is used; the bars (non-empty 100%, not echo 100%, same
   script 95%, on topic 70%, context-sensitive 60%) are fixed, and the baseline run already falls short.
   A pooled rate is a point estimate over replies, not independent samples: a chat's turns share its
   history and style, and the fifty-turn chat alone is 400 of 720 stored replies. Under the whole-chat
   scope (the model's own replies in the context too), the eight stored reply sets at min 1 give a
   pooled 75.8% on topic (539 of 711, whole-chat scope), 95% Wilson 72.5-78.8%, and a 42.5-88.6% bootstrap that
   resamples whole chats at seed 0, 2000 resamples (per-chat rates from 4 of 23 to the long chat's
   383 of 400). At the default min 3 it is 533 of 647 (82.4%, whole-chat scope), Wilson 79.3-85.1%,
   bootstrap 52.3-92.3% (both at seed 0, 2000 resamples); I reproduce both counts from the stored
   sets with the committed `check_reply` fed every message. `tools/replay_on_topic_interval.py`
   replays the same sets under the current user-only scope and prints its two intervals; the
   bootstrap half depends on the seed (whole-chat scope, seed 1 gives 42.9-88.6% at min 1), so quote the seed with it.
   Read a bar against the worst chat, not only the pooled count.
   From 2026-12-22 the replay reads the user's turns only, like the scorer: with the model's own replies
   in the context the floor satisfied itself (of the 374 replies whose verdict the scope changes at
   min 1, every one passes under the whole-chat scope and none under the user-only one), and the same
   eight sets read 165 of 711 (23.2%, Wilson 20.3-26.4%, bootstrap 15.5-27.8%, user-only scope) at min 1 and 161 of
   647 (24.9%, Wilson 21.7-28.4%, bootstrap 18.0-30.9%, user-only scope) at min 3, with 0 of 8 runs clearing the 0.70
   bar at min 1 and 1 of 8 at min 3 (user-only scope).
   The min-words floor mostly drops replies that would fail anyway: pooled over the eight sets the
   foreign-chat control is flat at 0.048 / 0.049 / 0.046 for min 1 / 2 / 3 (whole-chat scope, recorded before 2026-12-22), and of the 64 dropped
   replies only 6 pass against their own chat (4 also against a foreign one; probes under
   a private scratch replay, counts only). It does bias the anchor set's model side, where the
   decided replies fall 26 -> 14 from min 1 to 3 while the real side stays 29 -> 26. Quote an on-topic
   rate with its min.
   Replayed under the user-only scope the same figures hold: the foreign-chat control is 1 of 711,
   1 of 688 and 0 of 647 at min 1 / 2 / 3, and of the same 64 dropped replies 4 pass against their own
   chat and none against a foreign one (2026-12-23 replay of the committed `check_reply`, counts only,
   foreign chat rotated, probe in private scratch, not committed).
   The min-words and reuse counts around this paragraph were measured under the whole-chat scope and
   are not recomputed here; the pooled, interval and per-chat figures are replayed under the user-only one.
   On the stored sets under the user-only scope the conservative rate (undecided counted as failures)
   is 165 of 711 (0.232) / 164 of 688 (0.238) / 161 of 647 (0.249) at min 1 / 2 / 3, and per run 0 of 8
   clear the 0.70 bar at min 1 and 1 of 8 at min 3. The 23 replies at min 1 with exactly one content
   word pass 1.
   The pooled rate meets the bar only because one chat carries it. Per chat at the default min 3, the
   long chat is 98 of 391 on topic (25.1%, whole-chat scope, recorded before 2026-12-22) and the twelve short chats run from 0 of 16 to 14 of 26
   (0.0% to 53.8%, two chats at 0, same scope); every short chat is below the 70% bar (docs/acceptance.md, row 3.7).
   An on-topic pass is also weak evidence that the clone answered (whole-chat scope, recorded before 2026-12-22): of the 711 stored replies judged at
   min 1 (same scope), all 273 with a verbatim run of 12+ words copied from the chat are on topic, against 269 of
   the 438 without one, and by the share of word bigrams found in the chat all 322 at 0.5 or more
   pass against 212 of 331 below. The floor rewards reusing earlier text, so a bar read on the pooled
   rate inherits that (`test_topic_floor_passes_a_pure_copy_of_the_chat_known_limit`).
   A reply with no content word of its own is the same weakness in another shape (whole-chat scope, recorded before 2026-12-22): 271 of the 711 stored
   replies at min 1 (same scope) use only words already in the chat, and all 271 are on topic, against 268 of the 440
   that bring at least one new word (60.9%). So the pooled 75.8% becomes 60.9% if those replies are
   left undecided, and 37.7% if they count as failures
   (`test_topic_floor_passes_a_reply_with_no_content_word_of_its_own_known_limit`). Read the bar on
   the replies that bring a word of their own.
   The first two runs are recorded in [acceptance.md](acceptance.md), both at the old baseline: the seeded
   baseline passed the not-echo, same-script and context-sensitivity bars but missed on topic (28.6%,
   two-turn on-topic scope, recorded before 2026-12-22, against 70%), and the window-8 run of the current adapter was 19.5% context-sensitive, below that bar,
   though the sign check on those replies showed a real margin for the base model (+0.159 nats per token)
   against the adapter's +0.004, which read as a fine-tune losing its use of context. Both later baselines
   were corrected (the shuffle now permutes only the contents of the non-system turns, keeping the head,
   roles and last turn), and at that baseline the adapter is 67 of 77 (87.0%) context-sensitive
   at window 50 on the in-process transformers path at the delivered adapter scale (PEFT scaling 2.0);
   the 2026-12-22 fix that keeps a system turn at its own index in the shuffle moves it to 63 of 77
   (81.8%, mean margin 0.3536 against 0.3817 nats per token, the replies identical and only the
   likelihood side moving; the rerun section below carries the details).
   19.5% is an old-baseline number and not comparable. Its on topic there was 24.6% under the
   2026-12-16 floor (whole-chat scope, recorded before 2026-12-22); the same stored replies score
   41.5% under the current floor (whole-chat scope, recorded before 2026-12-22; stopword list, Russian filler, no-new-word rule), so that figure
   moved with the check, not the model. The same window-50 path with other scales and seeds varies
   sharply (whole-chat scope, recorded before 2026-12-22): at scale 0.5, seed 1 clears on topic
   (84.1%) but misses context-sensitivity (57.1%), while seed 2 clears both (86.7%, 76.6%) but misses
   not-echo (89 of 90); at scale 1.0, seed 1 clears context-sensitivity (70.1%) but misses on topic
   (33.9%).
   The on-topic and not-echo figures there come from the stored summaries of 2026-12-11 and are
   stale: replayed with the current scorer (whole-chat scope, recorded before 2026-12-22) the same
   reply sets are on topic 52 of 87, 59 of 82, 12 of 76 and 13 of 80, and not echo 90 of 90
   (docs/acceptance.md, row 3.7). At
   scale 0.60 both seeds switch script in about half their replies (same script 41 and 40 of 90), a second
   failure mode beside the on-topic floor; over all eight stored reply sets (whole-chat scope,
   recorded before 2026-12-22) same script is 621 of 720 (86.3%), against a 95% bar.
   The window-50 on-topic failures were replayed by kind (whole-chat scope, recorded before 2026-12-22): 46 of the 48 are low overlap with the last four
   messages, spread over every kind (hold 35 of 47 failed, short 6 of 6, follow-up 5 of 6, question 2 of 2),
   so it is topic drift rather than one broken kind; at most 4 of the 48 can be reply truncation (the
  150 s wall cut 4 of the 90 replies). Row 3.7 is `verified`; the
  failure numbers above are why it stayed landed so long, and they stay as the record of the
  bar's hardness.
  At scale 0.5 the bar fails in two runs of the same setup (whole-chat scope, recorded before
  2026-12-22), but their rates differ (on topic 73.3%, same scope,
  against 68.9%, same scope, context-sensitive 75 against 76 of 77, mean margin 0.2568 against 0.3791 nats per
  token) and they do not reproduce turn for turn: the twelve short chats agree (24 turns ended by
  "stop" in both runs, none differs in length) but the long chat does not (25 such turns, 23 differ):
  each prompt carries the run's own earlier replies, so one early difference cascades. The lower scale
  also answers at length (35 of its 90 replies cut at scale 0.5 against 1 at scale 2.0), so read a
  single-run rate on this path with that spread in mind.
  Those context-sensitive counts are mean-margin readings, not rank-gated ones: every pooled
  scale-0.5 run was started before the rank gate landed (364a2d3, 21:28Z; the last of the five runs
  started 18:45Z). The three rank-gated reruns since (unit `row37-rank-gated`, same adapter, scale,
  window and seed) sit inside the ungated pool's band on context-sensitivity (f, 75 of 77 passed,
  0.833 conservative; g, 76 of 77, 0.844) and all fail on the worst chat, the third also on topic
  (63 of 90, 0.700, worst chat s03-book 0 of 4; it ran after the user-only scope, so its 63 is not
  inflated by the model's own replies, unlike the pooled runs above), so the gate did not move the
  verdict and the pool's numbers stand as an upper bound of the same size (docs/acceptance.md, row
  3.7). A
  rank-gated rerun at the delivered scale 2.0 (a private scratch run record, 15:39Z, after the
  corrected shuffle, whole-chat scope, recorded before 2026-12-22) reads context-sensitive 63 of 77 (0.818, 0.700 conservative) against the
  stored 67 of 77 from before the shuffle fix, and on topic 22 of 53 (0.415, 0.244 conservative)
  with the worst chat s01-plans 0 of 3, so it fails the same bar for the same reason.
   A matched window-8 rerun (same in-process transformers path, scale 2.0, seed 0, fixed baseline,
   short chats only, two-turn on-topic scope, recorded before 2026-12-22) gave context-sensitive 22 of
   28 (78.6%, clears) but on topic 1 of 21 (4.8%) and same script 37 of 40 (92.5%, below 95%), so the
   on-topic shortfall is not a window effect. Of those
   40 replies 12 have no margin to compute (turn 0 has one turn of history), so counting them as failures
   gives 55.0%, below the 60% bar: read that bar on the conservative rate too (docs/recipe.md).
   A fresh window-50 run of the twelve short chats (2026-12-23, the delivered adapter at its own
   scale 2.0, seed 0, min 3, 40 replies, none cut by the wall, user-only on-topic scope) fails on topic and on
   context-sensitivity at the same bar: on topic 1 of 17 applicable (0.059, 0.025 of all 40), every
   chat but s09-why at 0; context-sensitive 18 of 28 (0.643 displayed, 0.45 of all 40) at a mean
   margin of 0.1728 nats per token, where the mean alone would pass 23 of 28, so the rank gate rejects
   five replies the mean admits on real generated replies. At window 8 the same short chats were
   4.8% on topic and 78.6% context-sensitive (whole-chat on-topic scope, recorded before 2026-12-22), so the on-topic shortfall is not a window effect and
   the context-sensitive rate is the one that moves with the window (docs/acceptance.md, row 3.7).
   The context-sensitive bar is not passed for free: with the corrected baseline, a scorer that ignores
   the messages and scores only the reply, or reads only the last turn, passes 0 of 77, so passing it
   needs the earlier turns' contents in their real order. But a fixed order can still be gamed: a scorer
   that rewards exactly the words of the turn just before the answered one, answered by repeating it,
   passes 25 of 77 (32.5% of the replies it could judge, 27.8% counting the unjudged replies as failures;
   20 of the 49 long-chat replies, 0 of 28 short-chat ones) though it is on topic 0% of the time, and the
   same reader repeating the *first* turn passes 29 of 77 (37.7% / 32.2%). Both are below 60%, but not 0,
   so read a margin pass together with the other checks (docs/acceptance.md, row 3.7).
   Why the one-turn reader wins at all was checked by sweeping the offset k: it is parity, not one
   lucky turn. Rewarding the k-th turn before the answered one passes k=1 25 of 77, k=2 0 of 77,
   k=3 34 of 64 (53.1%) and k=5 21 of 51 (41.2%); the parrot reply is the previous user turn and
  roles alternate, so an odd k reads a user turn with the same words. On a single draw no stand-in
  clears 60%, but the leak is the one-turn shape of the margin, not a single turn (docs/acceptance.md,
  row 3.7).
   Two limits of that margin: the adversarial scorers are stand-ins, not models, so the counts say what
   a scorer of that shape can pass, not what a reader understands; and the margin is computed only where
   the history can be shuffled, so like the on-topic bar it is a rate over judgeable replies (read the
   conservative rate too, docs/recipe.md).
  The serving path finally ran at window 50 with the real adapter in llama.cpp (scale 0.5, 13 chats,
  90 replies in 213 s, none cut by the wall): non-empty, not-echo, same-script and template head all
  clear, and on topic is 71 of 87 pooled (81.6%, whole-history scope, recorded before 2026-12-22). It still fails the bar, because the bar also judges
  every chat and the worst one, s12-ru-hold, is 0 of 2; s11-ru-follow is 1 of 4 and
  s06-hold-flat 1 of 3; the pooled rate is mostly the long chat (49 of 50), and cyrillic is 3 of 8
  where latin is 68 of 79 (all whole-history scope, same run). That 71 of 87 is under the whole-history
  scope: re-scored on the user's turns only, the same stored replies are on topic 8 of 85 (the
  fifty-turn chat 49 of 50 under the whole-history scope against 0 of 50 under the user-only scope), and 49 of that chat's 50 replies share a token with the
  model's own earlier replies, so most of the pooled 81.6% was the reply agreeing with itself. The
  rank-gated window-50 runs are the transformers path, not this one, and are read above.
  Context-sensitivity is not measured on that path (the llama.cpp server returns no likelihood of the
  real context), and an earlier run that stalled on a long-chat reply was a reused server's state:
  a fresh server finished the run.
  The margin's baseline is the mean over 20 shuffles instead of one draw: with one draw the one-turn
  stand-in's pass count moved 20 to 31 of 77 over eight seeds (25 on the run's own), so a single pass was
  partly a lucky permutation; at 20 draws it is 61 of 77, within one reply over eight seed strides
  (the docstring's "+-1" bound, not constancy: one stride gives 60), and the k=3 and
  k=5 readers now pass 61 of 64 and 51 of 51, above the 60% bar. So averaging removed the seed noise but
  made the leak easier to pass: the statement above that no stand-in clears 60% holds only for one draw,
  and the parity leak is not a baseline artifact (docs/acceptance.md, row 3.7).
  Averaging is also the lenient aggregation: `context_margin` returns the mean of 20 signed
  per-token deltas, so a few large wins can carry a reply that lost most of its draws. Counting
  instead how many of the 20 shuffles the real context beats (ties count against) and requiring,
  say, 18 of 20 turns this back. On the parrot stand-in at k=1, k=3 and k=5 that cut passes 17 of
  77, 6 of 64 and 1 of 51 replies where the mean passes 61, 61 and 51 (all above the 60% bar for
  k=3 and k=5); real recency readers pass 0 at every cut from 60% up, so the cut is not merely
  strict. It holds on real reply sets too, not just the parrot: over the eight stored reply sets
  (616 of 720 applicable), a stand-in that rewards words from the first turn of the context
  clears the 0.02-nat mean bar on 366 replies but 18 of 20 on 19, and all 20 on 15. So a margin
  pass is a weak statement about a single reply, and since 2026-12-21 the check requires both
  readings: the mean at 0.02 nats per token and at least a 90% share of the shuffles won
  (`rank_passes`, 18 of 20 by default, `RANK_BEATS`). The share, not the count, so a caller that
  passes another `shuffles` to `context_margin` keeps the same cut: an absolute 18 fails a perfect
  10 of 10 and passes 18 of 40.
  The cut's spread by draw count is measured (row 3.7): a reader that wins 80% of pairwise
  comparisons passes 11 of 60 replies at 20 shuffles but 0 of 60 at 100 and 200, a 90% reader
  35, then 32 and 27 (the nominal rate), a 95% reader 56, 59 and 60. So 20 draws is noisy for a
  reader near the cut, and a coin flip (50%) passes 0 of 60 at every count.
  Read it with the other checks, as above (docs/acceptance.md, row 3.7).
   The on-topic check itself was then found too narrow: it compared a reply with only the last two
   turns, so a calibration that scored a coherent reply to every short-chat turn passed only 16 of
   28 (57.1%), all 12 misses with no shared words. It now scores against everything the user said so
   far, with the same word-overlap floor; a test pins the difference. (It read the whole bot history,
   the model's own earlier replies included, until 2026-12-22: a model repeating an off-topic line
   then passed on topic from the second turn on, so only the user's messages are read now.) The short
   chats are 3 or 4 turns each, so the old scope already was the whole chat for them and only the
   fifty-turn chat changes: re-scoring the calibration's coherent replies at both scopes repaired 0
   and regressed 0 of 29, and 18 of the 29 share no content word with the chat at all, which a larger
   reference cannot fix. A window-8 rerun on the real model with the whole-chat scope gave on topic
   2 of 21 (9.5%, up from 1 of 21, two-turn scope), the other checks unchanged (context-sensitive 22 of 28, same
   script 37 of 40), so the narrow scope was not the main cause of the on-topic shortfall. The floor
   itself is the weaker part: it counts any shared word of four letters, so pooled stored replies
   (whole-chat scope, recorded before 2026-12-22) pass 79.3% against their own chat but 21.4%
   against another chat's context, and a plain
   stopword list barely moves the first rate while cutting the second to 12.4%. Most of that first
   rate is self-echo: the reference includes the model's own earlier replies, and scoring against the
   user turns only drops the pass rate to 25.6% (82.4% whole history, whole-chat scope, recorded before 2026-12-22). Against a foreign context of
   the same size the floor still separates well, but the foreign rate depends on how that context is
   picked: pairing it with the next chat's history gives own chat versus foreign 82.4% versus 7.0% at
   floor 0.1 (73.7% versus 2.5% at 0.2, whole-chat scope, recorded before 2026-12-22), while pooled over all other chats the same replies score
   537 of 672 (whole-chat scope, recorded before 2026-12-22) and mirroring the chat order gives 44 of 672 (6.6%, whole-chat scope, recorded before 2026-12-22). What it rewards most is history:
   bucketed by the messages in the chat so far, the pass rate is 20% at one message, about 70% at three to
   five, 89% at seven and 98.9% from eight on, and the always-full fifty-turn chat passes 97.5%
   against 57.3% for the short chats (whole-chat scope, recorded before 2026-12-22), while the verdict at a given chat position is stable across
   runs (same stored-reply replays, whole-chat scope, recorded before 2026-12-22). So the on-topic bar measures the wrong thing more than the model; that reading is the
   evaluator's to accept. Only numbers that name their scope compare directly: everything before
   the scope change is two-turn; the 9.5% rerun and the replays after it are whole-chat (from
   2026-12-22 the user turns only, see above).
   The floor drops function words before counting (`STOPWORDS` in the tool: `ENGLISH_STOPWORDS` and
   `RUSSIAN_STOPWORDS`), so a reply that shares only "that", "have" or "they" no longer passes: replayed on
   the same 720 stored replies with the English list, own-chat passes 533 of 649 (82.1%, was 554 of 672)
   and foreign-context passes fall from 47 of 672 (7.0%) to 13 of 649 (2.0%); these four counts are
   whole-chat scope, and under the user-only one the same replay is own-chat 157 of 649 and
   foreign-context 0 of 649, so the separation there is exact on this set but the own-chat rate is far
   lower (2026-12-23 replay of the committed tool, counts only, no text). The Russian list (2026-12-20)
   moves 6 verdicts of the eight stored reply sets, all in Cyrillic replies, net 3 passes gained
   (1 pass-to-fail, 5 fail-to-pass or undecided). It was then extended with relative pronouns and adverbs
   (который, тогда, потом, тут) and particles and fillers (ведь, значит, просто, ну, вот, вообще, же, ли,
   бы, мол, типа, короче, давай, пожалуйста, плиз) after an evaluator xfail showed the first list still
   let filler pass: that moves 4 verdicts at min 3 and 3 at min 1, all pass-to-fail or
   pass-to-undecided, none fail-to-pass. With the extended list, by the script of the message answered,
   Cyrillic passes 33 of 58 at the default min 3 (34 of 77 at min 1) and Latin 500 of 589 (505 of 634)
   (whole-chat scope, recorded before 2026-12-22). Pooled it is 533 of 647 at min 3 (539 of 711 at min 1), against 536 of 648 (542 of 711) with the
   first list and 554 of 672 with no list (whole-chat scope, recorded before 2026-12-22). The rate moves by fewer than the verdict count because
   a flipped reply also changes whether it is judgeable. The Russian model
   replies mostly inflect, so the list rarely meets the exact token it would need, but it stops filler
   like "там было когда" from counting as content. It removes function-word false positives; it does
   not turn the floor into a topic test, and every on-topic number recorded before it was measured
   without it.
   The share divides by the reply's content words that the list leaves, not by all of them, and the
   chat's side is filtered the same way (pinned 2026-12-22), so a reply of ten content words of
   which five survive the list is scored on those five.
   The floor stays 0.1 (`TOPIC_FLOOR` in the tool): 0.2 above is a measured trade-off, not the
   current setting, and every recorded on-topic number is at 0.1. Moving the bar is a separate
   decision that needs a rerun on the real model, since a stricter floor lowers the pass rate.
   The bar's denominator also hides replies: `on_topic` is undecided (left out of its rate) when a
   reply has fewer than 3 content words after the stopword list (`MIN_CONTENT_WORDS`, the default of
   `--min-content-words`), so 73 of the same 720 stored replies are silently skipped, up to 19 of 90
   (21.1%) in one run at scale 0.75. A blank reply is never undecided: it counts as a topic failure
   (a reply of punctuation only is still undecided, it is not blank). A reply of nothing but invisible
   characters (zero-width space, a BOM with a no-break space, a lone combining mark, a control character
   such as NUL or BEL) is blank too (`_has_visible`; trainer, 2026-12-20): an evaluator fuzz found it
   counted as non-empty and was undecided on topic, so it would not have counted against the 100%
   non-empty bar. It is now non-empty False and on topic False, pinned by
   `test_invisible_only_reply_is_blank`. Control characters (Cc) were added later the same day, when the
   Cc category turned up still counted as visible (a NUL-only reply was non-empty and undecided); the
   format characters (Cf) alone do not cover them. None of the 720 stored replies is like that, so no
   recorded number moves.
   Every skipped reply is short (median 5 tokens, at most 14), and 9 have no content word at all. The
   applicable-only rate under the whole-chat scope (recorded before 2026-12-22) is 533 of 647 (82.4%); counting every skipped reply
   as a failure gives 533 of 720 (74.0%), the worst case. A short reply therefore never lowers the bar,
   and a reader should treat the on-topic rate as a rate over judgeable replies, not over all replies.
   Whether the skip is right is the question of the bar's wording, not of the tool alone, so the
   summary now prints both rates for every check (`rate` over applicable replies and
   `rate_if_undecided_failed`, which counts each undecided reply as a failure): per stored run, on
   topic is 78.9-86.7% applicable and 64.4-86.7% worst case (whole-chat scope, recorded before 2026-12-22), so every run clears 70% on the
   applicable rate while four sit at or under it worst case (scale 0.75, 64.4%; scale 1.0, 66.7%;
   scale 0.60 seed 1, 68.9%; seed 2, 70.0%).
   Which rate answers the 70% bar is settled: the bar is a share of replies, so
   `rate_if_undecided_failed` is the reading, and `bar_verdict` in the summary reads every check
   against it (`rate` is still printed for comparison). The bar is compared as an exact count, not
   the rounded rate, so a displayed 0.95 can fail a 95% bar (docs/recipe.md).
   The per-chat reading of on topic uses that same rate: the worst chat is the one with the lowest
   `rate_if_undecided_failed` (a chat with 19 passes and 81 undecided replies is 0.19, not a clean
   1.0), and a chat with no judged reply is 0.0 of its replies rather than left out.
   The worst-chat reading is under-powered at the short chats' size: a short chat has 3 or 4
   replies, so it clears 70% only at 3 of 3, 3 of 4 or 4 of 4, and one miss fails it. For a model
   equally good everywhere at per-reply on-topic p, a 3-reply chat clears 34% of the time at p 0.7
   and 86% at p 0.95, and all twelve short chats clear 6% of the time at p 0.9 (exact binomial,
   counts only). So a worst-chat failure at 3-4 replies is evidence that the model is not nearly
   perfect there, not that the chat's rate is measured; the pooled count stays the powered reading.
   The undecided replies are all function words: of the 720 stored replies at min 1, 9 are undecided, and
   every one has no content word left after the stopword list (9 of 9; 3 of them are nothing but
   stopwords). Without any stopword list 4 of the 9 would be judged, all 4 failures; with the English list
   only 1 ("Why?") is judged, a failure; the Russian list makes the other 8 undecidable, since their
   content words ("она", "как", "нет") are Russian function words. So the skip hides 9 replies that would
   not pass: the worst-case rate, 74.9% pooled (539 of 720 at min 1, whole-chat scope, recorded before 2026-12-22), is the honest reading for them, and
   the applicable rate 75.8% (539 of 711) is not inflated by a reply the list would have passed
   (whole-chat scope, recorded before 2026-12-22).
   A non-empty reply left with no content word could also be a failure instead of undecided; that is the
   same wording question as above and would move these 9 only.
   The long and short chats are now reported apart at window 50, min 1 (window 50 is the bot's
   default, min 1 stops the content-word skip): the fifty-turn chat clears on topic 42 of 50 (84.0%,
   whole-chat scope, recorded before 2026-12-22) but the twelve short chats are 3 of 35 (8.6%, same scope), so pooled they are 45 of 85 (52.9%), below the bar
   (whole-chat scope, recorded before 2026-12-22; acceptance 120/119).
   A second seed on the short chats (seed 1) is 5 of 35 (14.3%) against 3 of 35 at seed 0: the
   shortfall is the short chats' at either seed, not one unlucky sample (same scope; acceptance 122).
   The long chat is vacuous for this floor: its fifty turns draw from one fixed pool of 22 distinct
   words (24 draws of `_LONG_WORDS`, 15 of them content words after the stopword list and the
   four-letter minimum), so any reply
   of pool words shares every content word with the chat and passes. Twelve nonsense replies (the previous
   turn's tail plus one pool word) are 12 of 12 on topic, and "gears wheels brakes." passes against the
   whole chat. The short chats are not vacuous: another chat's text as the reply passes 1 of 6 there
   (s05, which shares "bike" and "gears" with it). So the long chat's 84.0% measures vocabulary overlap
   with a fixed pool, not topic (`test_topic_floor_on_the_long_chat_accepts_any_reply_from_its_word_pool_known_limit`).

   The not-echo check was strict in the same way: it failed a reply that quoted the message it answers
   inside a longer answer, and all 17 stored failures were exactly that (the incoming 4-8 words appeared
   as a contiguous run inside an 8-322 token reply; only one had the incoming as a whole sentence).
   It now counts the incoming's covered share of the reply, per occurrence
   (occurrences × incoming tokens / reply tokens, `ECHO_SHARE` 0.5), so a question quoted once inside a
   longer answer passes while a reply that repeats the incoming fails: "Where is the bike lock?" three
   times covers the whole reply. On the same 720 stored replies not echo is 720 of 720, 0 flips against
   the previous single-occurrence share (703 of 720 before the quote fix).
   Whole-word runs only: the incoming counts only where it occurs as whole tokens, so "is a test" no
   longer counts inside "tester". Replayed over the same 720 stored replies, 0 flips.
   Reordered echoes: the run match missed an echo whose words come in another order, so a reply that
   repeats the incoming shuffled passed not-echo (pinned by `test_reordered_incoming_message_is_an_echo`,
   once an xfail). When the reply's words fully cover the incoming as a multiset, that coverage also
   counts toward the share. A quote of the incoming inside a longer answer still passes (its covered
   share stays under `ECHO_SHARE`), and a reversed copy of every 3+-word incoming in the stored
   sets fails not-echo (704 of 704; 0 did before). Those 704 incomings are only 88 distinct token
   multisets (the long chat repeats a fixed pool), and a random shuffle is sometimes the identity
   (0-5 of 704 over 5 seeds), which is why the earlier "1 did before" moved with the seed. On the
   720 stored replies, 0 verdicts flip.
   A short incoming repeated with filler is also an echo: when the reply has every incoming word and
   no content word the incoming lacks, it fails even under `ECHO_SHARE` ("Why not" for "Why?"), because
   on a one-word incoming the share alone passes it. An answer that brings one new content word is
   judged by the share ("Yes works" for "Yes" passes).
   The check is a floor on the incoming, not a repetition check: "gear gear gear" and "the the
   the the the" pass because no incoming word is covered, and a reply that restates the question
   ("why is the sky blue? rayleigh scattering") is still an echo at `ECHO_SHARE` 0.5 (row 3.7).
   Two more floor variants were tried on the same 720 stored replies and rejected (the trainer's own
   sweep, replayed from the committed `check_reply`; no acceptance row records their counts yet):
   dropping the 4-letter minimum (then subtracting stopwords) gives own-chat 594 of 699 but
   foreign-context passes rise from 76 to 223, so it separates far worse; adding Russian function words
   (что, как, там, ...) changed almost nothing on that replay (537 of 647 own, 76 foreign) because most of
   them are shorter than four letters and the length filter already drops them; the Russian list was
   adopted later anyway, to keep filler from passing as content (see above). Applying the stopword list
   before or after the length filter is a no-op for the same reason. These variant counts are whole-chat
   scope; replayed under the user-only one the dropped minimum keeps own-chat at 165 of 717 (0.230)
   against 165 of 711 (0.232) for the current floor but lets foreign-context passes rise from 1 to 50,
   so the worse separation is not a scope artifact (2026-12-23 replay, counts only).
   The floor matches exact tokens, so it is still harder on Russian: an equally coherent Russian reply
   usually inflects the context's words instead of repeating them, and the list holds few inflected forms.
   On twelve hand-written English/Russian reply pairs with the same content (deterministic replay of
   `check_reply`, no model, no real data) English passes 9 of 12 and Russian 7 of 12. In the stored
   short-chat runs (window 50 and window 8, min 1, whole-chat scope, recorded before 2026-12-22) the
   Russian chats give 0 of 7 judged replies on topic against 3 of 28 for the Latin ones (same scope). Over the eight stored reply sets (replayed through
   `check_reply`) the pooled on-topic rate is 533 of 647 at min 3 and 539 of 711 at min 1 (whole-chat scope); split by
   the script of the message answered it is 33 of 58 Cyrillic against 500 of 589 Latin at min 3
   (34 of 77 against 505 of 634 at min 1), both whole-chat scope. The same replay under the current
   user-only scope (probe in private scratch, not committed) gives 14 of 58 Cyrillic
   against 147 of 589 Latin at min 3, and 15 of 77 against 150 of 634 at min 1: under the user-only
   scope the gap is 4 points at min 1 (19.5% against 23.7%) and under 1 at min 3 (24.1% against
   25.0%), not the 35 and 28 the whole-chat scope showed, since it let replies match the model's own
   earlier words. The earlier
   "26 of 44 Cyrillic against 487 of 530 Latin"
   could not be reproduced: the committed replay gives 34 of 77 and 505 of 634 at min 1, and no
   script pairing or minimum tried gives 44 judged Cyrillic replies. Dropped. So `run_dialogues`
   records the script of the message answered and `summarise` prints
   `on_topic_by_script` beside the pooled rate. A pooled rate over mixed scripts is not a topic
   reading until it is read per script.
   The same floor is a bag-of-words overlap, so it also passes a reply that only reuses the chat's words
   in the chat's order: `summarise` therefore prints `on_topic_by_reuse` beside it, split at a reuse
   share (word bigrams of the reply found in the chat) of 0.5. A reply with no bigram (one word or none)
   is in neither side. On the eight stored reply sets at min 1, under the whole-chat scope (recorded
   2026-12-22, before the user-only fix), 323 replies are mostly reused and all 323 pass, against 216
   of 381 mostly new ones, so an on-topic pass on the reused side is weak evidence of an answer. Under
   the user-only scope the split is empty: replayed the same way at min 1, all 704 judged replies fall
   below 0.5 (165 on topic), because the model's own replies no longer count as the chat's words.
   The share is a heuristic on one seedless sample: read it as a hint, not a second bar.
   Base against adapter on the same twelve short chats (window 50, min 1, seed 0, whole-chat scope,
   recorded before 2026-12-22) is not a clean fine-tune verdict either: the base run was cut by the
   150 s wall on 28 of its 40 replies (median 283.5 tokens, 4 at the 512 cap) and the adapter's are
   terse (median 10.5), so the two sets sit in different length regimes. The base is also below the
   on-topic bar (23 of 40, 57.5%, whole-chat scope, recorded before 2026-12-22) and at or above the adapter in every chat (whole-chat scope, recorded before 2026-12-22); among its cut replies
   23 pass on topic against 0 of the 12 uncut (whole-chat scope, recorded before 2026-12-22), so truncation is not what inflates it. Length alone
   does not decide the floor (the adapter's short replies pass 3 of 35, whole-chat scope, recorded before 2026-12-22). A rerun with `max_new_tokens`
   32 on both sides keeps the base's lead (on topic 22 of 40 against the adapter's 3 of 34, whole-chat scope, recorded before 2026-12-22; base at
   or above the adapter in every chat, strictly ahead in 8), so the gap is not only the base's longer
   replies; the cap bounds length without matching it (the base hit it on all 40 replies, the adapter
   stopped early on 34).

6. **Mirror probe** (`tools/eval_mirror.py`, row 3.8): the clone's replies against your own messages
   on length, script share, punctuation, emoji, terminal punctuation and character trigrams, judged
   against a null made from your own messages split at random into a side the size of the clone and
   the rest: the clone is CLOSE only if it is no farther from you than you are from yourself (the
   null's 95th percentile). It asks whether the clone looks like a plausible sample of you, not
   merely unlike a stranger. A half-split null mismatches a clone smaller than half your set, so the
   null draws the clone's size; when that leaves fewer than 30 texts on the remainder, the
   remainder is topped up by resampling from your messages, because a one-text remainder has no
   useful p95. The p95 is itself a sample: one seeded null moved a near-bar verdict between seeds
   (0.2328 to 0.2507 at 200 splits on a 240-text set, only 0.2407 to 0.2497 at 2000), so
   `--null-seeds` pools several seeded nulls before the percentile (default 1, existing callers
   unchanged). A verdict that truly sits on the bar still cannot be decided by more seeds, only
   made stable. The null is built from your set read as its distinct texts, and so is the profile
   the clone is compared against: a repeated text adds no new trigrams or scalars, it only weights
   the pool toward itself, and 30 copies of one text pulled a same-style 30-text clone to FAR
   (0.2176 against a null p95 of 0.1852) where the same 100 texts distinct read CLOSE (0.0972).
   So when fewer than 30 distinct texts are left off the clone-sized side the null overlaps it and
   a same-style clone can read FAR: there the tool gives no verdict (INSUFFICIENT), as it does
   below 30 texts a side. A verdict therefore needs at least 30 distinct owner texts besides the
   clone-sized side: with 60 owner texts and a 30-text clone that leaves exactly 30, the smallest
   size that gets a verdict (row 3.8), and there the null's large side is drawn without any
   top-up. The real probe (30-60 clone replies against a far larger owner set) is well above it.
   One blank reply is enough: the guard is any-blank, so a clone is FAR whatever the sizes even
   when only some of its replies are blank (pinned by a test; an all-blank reading passed the
   suite until 2026-12-23, row 3.8). Even so a CLOSE is weak evidence beside the order
   blindness below, while FAR is the trustworthy verdict wherever one is given: a same-style clone
   reads FAR at about the nominal 5% at every verdict size (0 to 6 of 90 over five sizes, 1 of 90 at
   the smallest, row 3.8), where a half-off-style clone reads FAR 89 or more of 90.
   A separate limit does not go away with a size-matched null: the score is a pooled trigram
   distance plus mean scalar gaps, and the scalar terms are blind to word order. On synthetic
   random text (counts and distances only, no real data), a clone made of the owner's own 30
   texts with every word shuffled reads CLOSE at 0.0805 against a p95 of 0.1889, and the same
   texts with punctuation stripped read CLOSE too; a same-length clone on a disjoint vocabulary
   is FAR (0.8487 at n 30, 0.8164 at 240), so this is not merely "no shared words". A CLOSE
   therefore says the clone shares your vocabulary and scalar style, not that it phrases like
   you. One text repeated 30 times is still FAR (0.6462), and so is a blank-only clone.
   The owner is read as its distinct texts but the clone is not: a self-repeating clone reads FAR by
   its repetition count where the same texts distinct read CLOSE, so deduplicate a clone before you
   read its verdict (row 3.8).
   `examples/mirror_prompts/prompts.json` is a ready-made pool of 72, and `tools/mirror_prompts.py`
   holds 65 general, public-register prompts (English and Russian, questions, small talk, tasks,
   open-ended turns; no chat text and no personal detail) and writes them as a private JSON list under
   `$FT_HOME/probe/`, the shape the bot's `--probe-prompts` reads.

## Privacy

See [privacy.md](privacy.md). The short version: the repository holds code, synthetic data and numbers;
$FT_HOME holds everything real; the publish step has a gate.

## Not yet

A second phase would train on how you work with Claude Code (what you asked and what state the
project was in) so the clone can also act as you there. It is a separate spec, started only after
the Telegram clone has been evaluated.
