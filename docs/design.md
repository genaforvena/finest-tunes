# Design

Goal: a clone of one person that answers in their voice, built entirely from recipes in this
repository, from the person's own Telegram history, on one 12 GB GPU. A reader should be able to
repeat it for themselves without reading anything but these pages.

## Choices

- **Base model**: LFM3-1.7B (`LiquidAI/LFM3-1.7B`). Small enough to train a LoRA in bf16 on 12 GB and to
  serve next to other work. An earlier version of this idea used GPT-2; the evaluation compares
  against the untuned base so the gain is measured, not assumed.
- **Method**: LoRA (rank 16, all linear layers). Adapters are small, so trying again is cheap.
- **Input**: the JSON export of Telegram Desktop, one `result.json` for all chats or one per chat.
- **Example**: the last K turns of a chat as context, then a run of consecutive messages from you as the
  target. Context is rendered with the model's chat template; you are `me`, every other person in a chat
  is `P1`, `P2`, ... for that chat, so the model never needs a real name.
- **Loss on your turns only.** The model learns to answer, not to continue whoever spoke last, and does not
  learn to imitate other people.
- **Split by time.** The last part of each chat, by date, is held out; examples never straddle the cut, and a
  few whole chats are held out entirely. Random splits would leak neighbouring messages.
- **Scrubbing**: numbers that look like phone, card or id numbers, emails, URLs and handles are replaced with
  placeholders before training. The manifest records counts only.
- **Serving**: a long-polling Telegram bot (`finest_tunes.bot`) that loads base model plus adapter. By default
  it answers only the owner's account; extra chats are an explicit allow-list. It keeps a short context per
  chat in memory, logs counts and never message text, and its token is read from a file under `$FT_HOME`
  or the environment. A systemd user unit template and a sandbox example are in `recipes/`.

## Evaluation

A lower loss does not mean a better clone: a previous experiment with another model scored well on held-out
text and failed in real use. So four independent checks, and the model counts only when all four agree:

1. **Likelihood** of your held-out replies under base versus tuned.
2. **Style statistics**: reply length distribution, emoji and punctuation rates, language mix, how often
   the reply is empty or repeats the context.
3. **Blind test**: for held-out contexts, your real reply and the model's, in random order, with the key
   kept apart. You guess which is real; near 50% is the goal. This needs you (row `owner`).
4. **Memorisation probe**: sample many replies from training contexts and measure verbatim overlap with
   *other people's* messages and with rare tokens (numbers, names). It gates every publication.

## Privacy

See [privacy.md](privacy.md). The short version: the repository holds code, synthetic data and numbers;
$FT_HOME holds everything real; the publish step has a gate.

## Not yet

A second phase would train on how you work with Claude Code (what you asked and what state the
project was in) so the clone can also act as you there. It is a separate spec, started only after
the Telegram clone has been evaluated.
