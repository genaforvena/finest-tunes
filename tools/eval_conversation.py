"""Conversation coherence for the clone (acceptance row 3.7).

Runs scripted multi-turn chats through the bot's own context path (finest_tunes.bot.ChatContext, the same memory
window the bot uses) and scores each reply with deterministic checks and one likelihood check.

Checks per reply (a check is "not applicable" when it cannot be decided, and is then left out of its rate):
  non_empty      the reply has a visible character (invisible-only: zero-width, BOM, control character, combining
                 mark, counts as blank)
  same_script    the reply's dominant letter script equals the script of the message it answers
  not_echo       the reply is not the message it answers repeated back (a question quoted inside a longer
                 answer is not an echo)
  on_topic       the reply shares content words with the chat so far (a coarse topic-switch floor)
  context_sensitive  the reply is likelier in its real context than in a shuffled one, by a margin, and it
                     wins the rank cut (rank_passes): a 90% share of the shuffles drawn, ties count against

The context-sensitivity score needs a model: `loglik(messages, reply) -> (sum_logprob, n_tokens)` is injected, so
the scorer is testable without a GPU. Stdlib only. Prints counts and rates; never prints message or reply text.

Synthetic dialogues live in SCRIPTS below. The private variant loads the same JSON shape from a file under
$FT_HOME with load_dialogues (never committed). A driver that wires a model's reply and loglik functions calls
run_dialogues and summarise; the driver is not in this file because it needs torch and an adapter.
"""

from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finest_tunes.bot import ChatContext  # noqa: E402  -- the same memory the bot keeps per chat

ReplyFn = Callable[[int, list[dict[str, str]]], "str | tuple[str, dict[str, Any]]"]
LogLikFn = Callable[[list[dict[str, str]], str], tuple[float, int]]
SummarizeFn = Callable[[int, str, list[dict[str, str]]], str]

CONTENT_MIN_LEN = 4


def _has_visible(text: str) -> bool:
    """Whether `text` holds a character a reader can see. A zero-width space, a BOM, a no-break space, a lone
    combining mark or a control character (NUL, BEL; Cc, not just the Cf format characters) draws nothing, so a
    reply of only those is blank for the non-empty bar, not non-empty."""

    return any(not (ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf", "Mn", "Me")) for ch in text)


TOPIC_FLOOR = 0.1  # share of a reply's content words that must appear in the chat so far
MARGIN = 0.02  # nats per token the real context must win by over a shuffled one
MARGIN_SHUFFLES = 20  # shuffles the baseline averages: one shuffle's variance is +-6 replies on a stand-in reader
# The mean is lenient (a few large wins can carry a reply that lost most draws), so a pass also needs the
# rank: 18 of the 20 shuffles won (ties count against) is a 90% share. Read it through rank_passes, which
# keeps that share when a caller passes another `shuffles` to context_margin: an absolute 18 would fail a
# perfect 10 of 10 and pass 18 of 40. On stored replies a first-turn stand-in clears the mean bar on 366 but
# ranks 18 on 19 (docs/acceptance.md, row 3.7).
RANK_BEATS = 18
MIN_CONTENT_WORDS = 3  # the default shortest reply judged on topic (--min-content-words overrides it)
# An echo is the incoming message occupying most of the reply, not a question quoted inside an answer: on the
# stored replies every not-echo failure had the incoming as a 2-8 word run inside an 8-322 token reply.
# Share is counted per occurrence (occurrences * incoming tokens / reply tokens), so a reply that repeats
# the incoming is an echo: one occurrence under-counted "Where is the bike lock?" three times as 0.32.
ECHO_SHARE = 0.5
# The row's pass bar (docs/acceptance.md, 3.7). A check is read against the conservative rate (every
# undecided reply a failure) and against the worst chat, never the pooled count alone. No ceiling here
# can tell an answer from a rearrangement: the floor is bag-of-words, so the owner's blind test judges that.
BARS = {
    "non_empty": 1.0,
    "not_echo": 1.0,
    "same_script": 0.95,
    "on_topic": 0.70,
    "context_sensitive": 0.60,
}
# Checks where a pooled rate can hide a failing chat, so the bar reads the worst chat too.
WORST_CHAT_CHECKS = ("on_topic", "context_sensitive")
# Function words are not topic. Without this list the floor mostly rewards a reply that reuses "that",
# "have", "they": pooled on stored replies, 82% pass against their own chat and 21% against another.
ENGLISH_STOPWORDS = frozenset(
    "about after again all also and any are been before being both but can could did does doing down each "
    "even ever every few for from further had has have having here how into its itself just like made make "
    "many may might more most much must need needs never not now off once one only other our ours out over "
    "own same shall she should since some still such than that the their them then there these they this "
    "those through too under until upon very was way we were what when where which while who whom why will "
    "with would yes yet you your yours".split()
)
# Russian function words, so filler does not count as topic in a Russian reply: "Что там было, они сказали,
# когда." passed with three "content" words (там, было, когда) all absent from the chat. The floor matches exact
# tokens, so inflected forms are listed where they are common (был/была/было, ещё/еще).
RUSSIAN_STOPWORDS = frozenset(
    "а без бы был была были было быть в вам вас весь во вот все всё всегда всего всех вы где да даже для до "
    "его её ей еще ещё если есть же за здесь и из или им их к как какая какие когда кто куда ли либо мне "
    "может мы на надо наш не него нее неё нет ни них но ну о об однако он она они оно от очень по под при "
    "про раз с со так также такой там те тем то того тоже той только том ты у уже хотя чего чей чем через "
    "что чтобы чье чья эта эти это этого этой этом этот я "
    # relative pronouns and adverbs, conjunctions, particles, fillers: added after an evaluator xfail
    "ведь который которая которое которые которого которой которому которым которых тогда потом тут значит просто "
    "ну вот вообще же ли бы мол типа короче давай пожалуйста плиз".split()
)
STOPWORDS = ENGLISH_STOPWORDS | RUSSIAN_STOPWORDS
# Share of a reply's word bigrams found in the chat above which an on-topic pass mostly reflects reused text.
# On the eight stored reply sets at min 1, on topic is 323 of 323 at or above it against 216 of 381 below.
REUSE_SHARE = 0.5

# Twelve synthetic chats. Kinds: question, follow_up (refers back to turn N-2), hold (stays on one topic),
# short (who/where/why, one word or two). Written for the tests; no real data.
SCRIPTS: list[dict[str, Any]] = [
    {"name": "s01-plans", "kind": "question", "turns": [
        "Are we still meeting on Thursday?", "What time did you say?", "Can you make it at seven instead?"]},
    {"name": "s02-train", "kind": "question", "turns": [
        "Which train goes to the lake today?", "Does it stop at the old station too?", "How long is the ride?"]},
    {"name": "s03-book", "kind": "follow_up", "turns": [
        "I finished the book about the sea.", "It was longer than I expected.", "Would you read the second part?",
        "Which one did I say I liked more?"]},
    {"name": "s04-cake", "kind": "follow_up", "turns": [
        "I want to bake a lemon cake for Sunday.", "My oven runs hot, so be careful.",
        "Should I add more sugar?", "And the lemon, how many?"]},
    {"name": "s05-hold-bike", "kind": "hold", "turns": [
        "My bike chain keeps slipping.", "I already cleaned it yesterday.", "Maybe the gears are bent?",
        "Could be. What would you check first?"]},
    {"name": "s06-hold-flat", "kind": "hold", "turns": [
        "The tyre on the front wheel is flat again.", "I patched it last week.",
        "Do you think the valve is the problem?"]},
    {"name": "s07-who", "kind": "short", "turns": [
        "Who wrote that email?", "Who else was copied?", "Who should I answer first?"]},
    {"name": "s08-where", "kind": "short", "turns": [
        "Where are the keys?", "Where did you put the bag?", "Where?"]},
    {"name": "s09-why", "kind": "short", "turns": [
        "Why did the bus leave early?", "Why though?", "And why was nobody told?"]},
    {"name": "s10-ru-plans", "kind": "question", "turns": [
        "Ты придёшь завтра на встречу?", "Во сколько она начинается?", "Может, перенесём на вечер?"]},
    {"name": "s11-ru-follow", "kind": "follow_up", "turns": [
        "Я купил новую кружку для чая.", "Она очень тяжёлая, честно.", "Где ты её купил?",
        "А прошлую куда я дел?"]},
    {"name": "s12-ru-hold", "kind": "hold", "turns": [
        "Фильм про космос оказался скучным.", "Мне больше понравился тот, где были роботы.",
        "Какой фильм стоит посмотреть на выходных?"]},
]

# One long chat: fifty turns of about sixty words each, the window the bot keeps in full. Its prompt is about
# 3.1k tokens, under the reply room (MAX_POSITIONS - MAX_NEW_TOKENS), so the wall and the chat template head
# must survive; a reply that loses its last turns or its template is what this chat catches. Synthetic.
_LONG_WORDS = ("the bike chain slipped again after the ride to the lake and we checked gears wheels brakes "
               "tyres valve pump oil cable bolt spring").split()
LONG_SCRIPT: dict[str, Any] = {"name": "s13-long-bike", "kind": "hold", "turns": [
    f"Message {i}: " + " ".join(_LONG_WORDS[(i + k) % len(_LONG_WORDS)] for k in range(60)) + "."
    for i in range(50)]}


def load_dialogues(path: Path) -> list[dict[str, Any]]:
    """Read dialogues of the same shape as SCRIPTS from a JSON file (the private variant, held-out owner chats)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("dialogues file must hold a JSON list")
    for d in data:
        if not isinstance(d, dict) or not isinstance(d.get("name"), str) or not isinstance(d.get("turns"), list):
            raise ValueError("each dialogue needs a string name and a list of turns")
        if not all(isinstance(t, str) for t in d["turns"]):
            raise ValueError("every turn must be a string")
    return data


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def content_words(text: str) -> set[str]:
    return {t for t in tokens(text) if len(t) >= CONTENT_MIN_LEN}


def reuse_share(reply: str, recent: list[str]) -> float | None:
    """Share of the reply's word bigrams that also occur in the chat so far; None when the reply has no bigram.

    A reply near 1.0 is mostly the chat's own words in the chat's own order (a copy or a rearrangement), so its
    on-topic pass is weak evidence that it answered. `on_topic` alone cannot tell that: it is a bag-of-words
    overlap. On the eight stored reply sets at min 1, 323 replies are at or above the 0.5 split and all 323 are on
    topic, against 216 of 381 below it, so a pooled on-topic rate read without this is mostly a reuse rate."""
    rep = tokens(reply)
    if len(rep) < 2:
        return None
    chat = tokens(" ".join(recent))
    seen = {tuple(chat[i:i + 2]) for i in range(len(chat) - 1)}
    grams = [tuple(rep[i:i + 2]) for i in range(len(rep) - 1)]
    return sum(1 for g in grams if g in seen) / len(grams)


def dominant_script(text: str) -> str | None:
    """The dominant script family of `text` by letter count, None when it has no letters.

    Each character is read through its compatibility decomposition first (NFKC), so a fullwidth or
    halfwidth form of a letter is the same script as the plain letter ("Ｗ" is latin, not "fullwidth"),
    and a letter followed by a combining accent is latin like the precomposed one. A family is the first
    word of a character's Unicode name, lowercased ("GREEK SMALL LETTER ALPHA" is "greek"), so Greek and
    Arabic are told apart instead of both being "other". Han, hiragana and katakana share the family "cjk":
    a Japanese sentence mixes them, and calling that a script mismatch would be wrong. So do the marks
    that stand in for them and are named neither: the prolonged sound mark (KATAKANA-HIRAGANA), the
    iteration marks 々 and 〆 (IDEOGRAPHIC), ゝ and ヽ (kana, already), and the vertical kana repeats
    (VERTICAL, which repeat the kana above them). Any character whose name words include IDEOGRAPHIC or
    KANA is cjk. Without this 人々 (one Han, one mark) or コーヒー (two katakana, one mark) would be read
    as another script from 人 or from ﾊﾛｰ. A character that draws nothing after the decomposition (a lone
    combining mark) is skipped; one with no name is "other". A tie breaks by the larger family name,
    never by text order.
    """

    counts: dict[str, int] = {}
    for ch in unicodedata.normalize("NFKC", text):
        if not ch.isalpha():
            continue
        try:
            name = unicodedata.name(ch)
        except ValueError:
            name = "OTHER"
        words = name.split()
        key = words[0].lower()
        if key in ("cjk", "hiragana", "katakana", "katakana-hiragana") or {"IDEOGRAPHIC", "KANA"} & set(words):
            key = "cjk"
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return None
    return max(counts, key=lambda k: (counts[k], k))


# Fixed llama.cpp sampling seed for eval replies: two runs with the same adapter and window compare, not sampling noise.
EVAL_LLAMA_SEED = 0


def shuffled_context(messages: list[dict[str, str]], seed: int) -> list[dict[str, str]] | None:
    """A deterministic permutation of the turn contents, keeping every system turn and every role in place and
    the last turn last.

    Only the contents of the non-system turns move, and they move among the non-system turns: a system turn
    (the template head, or the summary wall the bot puts before the verbatim turns) keeps its index, the role
    sequence is unchanged, and the last turn is untouched, so the margin measures the reply's dependence on
    which content came where, not on a malformed prompt (assistant first, two user turns in a row, a wall
    moved into the head). None if the contents cannot differ."""
    movable = [i for i, m in enumerate(messages[:-1]) if m["role"] != "system"]
    if len(messages) < 3 or len({messages[i]["content"] for i in movable}) < 2:
        return None
    contents = [messages[i]["content"] for i in movable]
    rng = random.Random(seed)  # noqa: S311 -- a fixed shuffle for an evaluation, not security
    for _ in range(20):
        rng.shuffle(contents)
        if contents != [messages[i]["content"] for i in movable]:
            out = list(messages)
            for i, c in zip(movable, contents, strict=True):
                out[i] = dict(messages[i], content=c)
            return out
    return None


def template_head_kept(messages: list[dict[str, str]], rendered: str, default_head: str) -> bool | None:
    """Whether a rendered prompt kept the chat template's head.

    The head is the chat's own system turn when the chat starts with one, otherwise the template's default
    preamble. Truncation that cuts the prompt's start can remove it, and then the reply is judged on a prompt the
    bot never sends. `rendered` is the prompt text the reply model received. A head found anywhere is not
    enough: a turn can quote its words (a user writing "you are a helpful assistant" made a cut prompt pass), so
    the head must occur before the first turn's text. A turn whose own start was cut cannot be found in
    `rendered` at all, and the head quoted inside it would then pass: undecided (None) when no turn is found,
    since the prompt's start is not known to be intact. None when there is no head to compare against."""
    head = (messages[0]["content"] if messages and messages[0].get("role") == "system" else default_head).strip()
    if not head:
        return None
    at = rendered.find(head)
    if at < 0:
        return False
    first_turn = min((i for m in messages[1:] if m.get("content") and (i := rendered.find(m["content"])) >= 0),
                     default=None)
    if first_turn is None:
        return None
    return at < first_turn


def prompt_head_kept(tokenizer: Any, messages: list[dict[str, str]], room: int) -> bool | None:
    """Whether the prompt the bot would send for `messages` within `room` positions keeps its template head.

    Renders the prompt with finest_tunes.bot.prompt_ids (the bot's own truncation) and checks that the head comes
    before every turn, so the check runs in a real run, not only in a test that hands it a prompt. A chat with its
    own system turn is judged by the wall's position (a turn may quote its words). Without one the head is the
    template preamble, compared on token ids: the base's slow LlamaTokenizer does not round-trip (decoding then
    re-encoding changes tokens), so a decoded-text comparison called every prompt cut. Undecided (None) when no
    turn after the first is present whole, since then the prompt's start is not known to be intact."""
    from finest_tunes.bot import prompt_ids

    kept = prompt_ids(tokenizer, messages, room)
    rendered = tokenizer.decode(kept)

    def find(m: dict[str, str]) -> int | None:
        at = rendered.find(m.get("content") or "")
        return at if at >= 0 else None

    if not any(find(m) is not None for m in messages[1:] if m.get("content")):
        return None
    if messages and messages[0].get("role") == "system":
        if not messages[0].get("content", "").strip():
            return True
        at = find(messages[0])
        if at is None:
            return False
        return at < min(i for m in messages[1:] if (i := find(m)) is not None)

    def encode(turns: list[dict[str, str]]) -> list[int]:
        text = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        return list(tokenizer.encode(text, add_special_tokens=False))

    a, b = encode([{"role": "user", "content": "x"}]), encode([{"role": "assistant", "content": "x"}])
    head_len = next((i for i, (p, q) in enumerate(zip(a, b, strict=False)) if p != q), min(len(a), len(b)))
    full = encode(messages)
    common = next((i for i, (p, q) in enumerate(zip(kept, full, strict=False)) if p != q),
                  min(len(kept), len(full)))
    return common >= head_len


def check_reply(reply: str, incoming: str, recent: list[str],
                min_content_words: int = MIN_CONTENT_WORDS) -> dict[str, bool | None]:
    """Deterministic checks for one reply. `incoming` is the message it answers; `recent` what the user said so
    far, oldest first (the last item is the message just answered), so the topic floor is not satisfied by the
    model's own earlier replies; `min_content_words` is the shortest reply judged on topic, and below it
    on_topic is None and the reply leaves the bar's denominator."""
    non_empty = _has_visible(reply)
    script_in, script_out = dominant_script(incoming), dominant_script(reply)
    same_script = None if script_in is None or script_out is None else script_in == script_out
    norm_reply = " ".join(tokens(reply))
    in_words = tokens(incoming)
    norm_in = " ".join(in_words)
    # Whole-word runs only: a token substring ("is a test" in "tester") is not the incoming repeated.
    occurrences = len(re.findall(rf"(?<!\w){re.escape(norm_in)}(?!\w)", norm_reply)) if norm_in else 0
    covered = occurrences * len(in_words)
    # A reordered echo has the incoming's words in another order, so no run matches: count the reply words
    # the incoming also has, but only when that fully covers the incoming (an answer quoting it does not).
    reply_counts, incoming_counts = Counter(norm_reply.split()), Counter(in_words)
    shared = sum(min(n, incoming_counts[w]) for w, n in reply_counts.items())
    if shared >= len(in_words):
        covered = max(covered, shared)
    # A reply that has every incoming word and no content word the incoming lacks is the incoming
    # repeated with filler ("Why not" for "Why?"), whatever the share: on a one-word incoming the share
    # alone passes it. An answer that brings a new content word is judged by the share below.
    extra_content = [w for w in (reply_counts - incoming_counts) if w not in STOPWORDS]
    repeats = bool(in_words) and shared >= len(in_words) and not extra_content
    not_echo = norm_reply != norm_in and not repeats and covered / (len(norm_reply.split()) or 1) <= ECHO_SHARE
    words = content_words(reply) - STOPWORDS
    if not non_empty:
        on_topic: bool | None = False  # a blank (or invisible-only) reply is a failure, never an undecided reply
    elif len(words) >= min_content_words and recent:
        ctx_words = set().union(*(content_words(t) for t in recent)) - STOPWORDS
        on_topic = (len(words & ctx_words) / len(words)) >= TOPIC_FLOOR
    else:
        on_topic = None
    return {"non_empty": non_empty, "same_script": same_script, "not_echo": not_echo, "on_topic": on_topic}


def context_margin(loglik: LogLikFn, messages: list[dict[str, str]], reply: str, seed: int,
                   shuffles: int = MARGIN_SHUFFLES) -> tuple[float, int] | None:
    """(margin, beats): the mean per-token advantage of the real context over shuffled ones, and how many of the
    shuffles it beat. None when not applicable.

    One shuffle is a single random draw, and the margin is real minus that draw, so its pass count moves with the
    shuffle seed: a one-turn stand-in reader passed 20 to 31 of 77 replies over eight seeds (25 on the run's own
    seed). Averaging `shuffles` draws removes most of that noise (the same reader: 61 of 77 at 20 draws, against 25
    at one, and stable to +-1 between seed strides). Still deterministic: the draws are seeded from `seed`.

    The mean is the lenient aggregation, so `beats` comes with it: a mean of signed deltas lets a few large wins
    carry a reply that lost most of its draws. `beats` counts the draws the real context won (ties count
    against), and the cut is a share of the draws, not an absolute count: gate with `rank_passes(beats, shuffles)`
    when you passed `shuffles`, never `beats >= RANK_BEATS`. On the stored reply sets at 20 draws a first-turn
    stand-in clears the 0.02-nat mean bar on 366 replies but the rank cut on 19 (docs/acceptance.md, row 3.7).
    A margin needs at least one draw: with `shuffles=0` there is no mean to take and no draw to win, so it is
    None rather than a ZeroDivisionError (found by evaluator).
    """
    real_lp, real_n = loglik(messages, reply)
    if real_n <= 0:
        return None
    real = real_lp / real_n
    deltas = []
    beats = 0
    if shuffles < 1:
        return None
    for k in range(shuffles):
        shuffled = shuffled_context(messages, seed + k * 7919)
        if shuffled is None:
            return None
        fake_lp, fake_n = loglik(shuffled, reply)
        if fake_n <= 0:
            return None
        delta = real - fake_lp / fake_n
        deltas.append(delta)
        beats += delta > 0
    return sum(deltas) / len(deltas), beats


def rank_passes(beats: int, shuffles: int = MARGIN_SHUFFLES) -> bool:
    """Whether `beats` won draws clear the rank cut at `shuffles`: the same 90% share as 18 of 20, compared in
    exact integers so a caller that passed another `shuffles` to `context_margin` gets the same cut instead of
    an absolute 18 (a perfect 10 of 10 passes; 18 of 40, worse than a coin flip, does not)."""
    # No draws is not a pass: 0 wins out of 0 would otherwise satisfy 0 >= 0.
    return shuffles > 0 and beats * MARGIN_SHUFFLES >= RANK_BEATS * shuffles


def seeded_reply(reply_fn: ReplyFn, seed: int) -> ReplyFn:
    """Seed torch before each transformers reply, from the chat and the context length, so two runs with the same
    adapter and window sample the same tokens (the transformers path is otherwise unseeded). Imports torch lazily."""
    def call(chat_id: int, history: list[dict[str, str]]) -> str | tuple[str, dict[str, Any]]:
        import torch

        torch.manual_seed(seed * 1_000_003 + chat_id * 1000 + len(history))
        return reply_fn(chat_id, history)
    return call


def run_dialogues(dialogues: list[dict[str, Any]], reply_fn: ReplyFn, loglik: LogLikFn | None = None,
                  memory_window: int = 50, min_content_words: int = MIN_CONTENT_WORDS,
                  tokenizer: Any = None, summarize: SummarizeFn | None = None) -> list[dict[str, Any]]:
    """Play every dialogue through the bot's ChatContext and score each reply. Returns one record per turn.

    A reply may be a plain string, or a finest_tunes.bot.Reply that also says how generation ended ("stop", "cap",
    "time"); a reply ended by the time wall is flagged `cut_by_time` in its record, so a run can tell a truncation
    from a short answer instead of counting both alike.

    With a `tokenizer` the prompt the reply model receives is rendered the way the bot renders it
    (finest_tunes.bot.prompt_ids, room MAX_POSITIONS - MAX_NEW_TOKENS) and the head check runs per turn:
    `template_head_kept` in the record's checks, so a prompt that lost its template head at the start shows up in a
    real run instead of only in a test. Without one, the check is left out (an injected fake reply has no prompt).
    With a `summarize` function the context is the bot's walled one: evicted turns are folded into the summary
    wall every SUMMARY_EVERY messages and sent as a system turn, as finest_tunes.bot.ChatContext does in the bot.
    Without one the evicted turns are dropped, as before.
    """
    from finest_tunes.bot import MAX_NEW_TOKENS, MAX_POSITIONS

    records: list[dict[str, Any]] = []
    for chat_id, dialogue in enumerate(dialogues):
        ctx = ChatContext(memory_window, summarize=summarize)
        for turn, incoming in enumerate(dialogue["turns"]):
            ctx.add(chat_id, "user", incoming)
            history = ctx.messages(chat_id)
            got = reply_fn(chat_id, history)
            reply, ended = str(got), getattr(got, "ended", None)
            # On topic is judged against what the user said, not the model's own earlier replies: a
            # repeated off-topic line would otherwise share its words with itself and read on topic.
            recent = [m["content"] for m in history if m["role"] == "user"]
            checks = check_reply(reply, incoming, recent, min_content_words=min_content_words)
            if tokenizer is not None:
                checks["template_head_kept"] = prompt_head_kept(tokenizer, history, MAX_POSITIONS - MAX_NEW_TOKENS)
            record = {"dialogue": dialogue["name"], "turn": turn, "script": dominant_script(incoming),
                      "checks": checks, "margin": None, "margin_beats": None, "cut_by_time": ended == "time",
                      "reuse_share": reuse_share(reply, recent)}
            if loglik is not None:
                margin = context_margin(loglik, history, reply, seed=chat_id * 1000 + turn)
                # Both readings: the mean bar alone lets a few large wins carry a reply that lost most draws.
                checks["context_sensitive"] = (None if margin is None
                                               else margin[0] >= MARGIN and rank_passes(margin[1]))
                record["margin"], record["margin_beats"] = margin if margin is not None else (None, None)
            records.append(record)
            ctx.add(chat_id, "assistant", reply)
            if summarize is not None:
                ctx.fold(chat_id)
    return records


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and pass rates per check. No text.

    `rate` counts applicable replies only; `rate_if_undecided_failed` counts every undecided reply as a
    failure, so a check whose `None` replies are silently skipped cannot read as cleared on the subset alone.
    A `rate` is a point estimate over replies, not independent samples: a reply's turns share its chat's
    history and style, and in the fifty-turn chat one chat is 400 of 720 stored replies, so the pooled
    on-topic rate's spread is far wider than a binomial interval on the same count (stored sets: 75.8%
    pooled, 95% Wilson 72.5-78.8%, chat-cluster bootstrap 42.5-88.6%). Read a bar against the worst chat,
    not only the pooled count.
    `on_topic_by_script` splits on topic by the script of the message answered: the stopword list is
    English plus Russian and exact-match only, so it still misses Russian inflections and the floor is
    harder on Russian; a pooled rate can hide that."""
    out: dict[str, Any] = {"replies": len(records), "cut_by_time": sum(1 for r in records if r.get("cut_by_time"))}
    names = sorted({k for r in records for k in r["checks"]})
    for name in names:
        vals = [r["checks"][name] for r in records if r["checks"].get(name) is not None]
        passed = sum(1 for v in vals if v)
        out[name] = {"applicable": len(vals), "passed": passed,
                     "rate": round(passed / len(vals), 3) if vals else None,
                     "rate_if_undecided_failed": round(passed / len(records), 3) if records else None}
    by_script: dict[str, dict[str, int]] = {}
    for r in records:
        script, judged = r.get("script") or "none", r["checks"].get("on_topic")
        if judged is None:
            continue
        row = by_script.setdefault(script, {"applicable": 0, "passed": 0})
        row["applicable"] += 1
        row["passed"] += bool(judged)
    for row in by_script.values():
        row["rate"] = round(row["passed"] / row["applicable"], 3)
    out["on_topic_by_script"] = dict(sorted(by_script.items()))
    reuse: dict[str, dict[str, int]] = {}
    for r in records:
        judged, share = r["checks"].get("on_topic"), r.get("reuse_share")
        if judged is None or share is None:
            continue
        row = reuse.setdefault("mostly_reused" if share >= REUSE_SHARE else "mostly_new", {"applicable": 0, "passed": 0})
        row["applicable"] += 1
        row["passed"] += bool(judged)
    for row in reuse.values():
        row["rate"] = round(row["passed"] / row["applicable"], 3)
    out["on_topic_by_reuse"] = dict(sorted(reuse.items()))
    # Per chat, because the pooled rate is carried by the fifty-turn chat: at the default min 3 the long chat
    # is 382 of 391 on topic and ten of the twelve short chats are below the 70% bar (docs/acceptance.md, 3.7).
    # Counted the way the bar reads it: undecided replies count as failures, so a chat whose replies were
    # mostly undecided cannot read as a clean chat (19 of 100 passing, 81 undecided, is 0.19, not 1.0).
    # context_sensitive gets the same treatment: a pooled pass can hide a chat that never reads its context.
    for name in WORST_CHAT_CHECKS:
        if name not in names:
            continue
        by_chat: dict[str, dict[str, int]] = {}
        for r in records:
            row = by_chat.setdefault(str(r.get("dialogue") or "none"),
                                     {"applicable": 0, "passed": 0, "replies": 0})
            row["replies"] += 1
            judged = r["checks"].get(name)
            if judged is None:
                continue
            row["applicable"] += 1
            row["passed"] += bool(judged)
        for row in by_chat.values():
            row["rate"] = round(row["passed"] / row["applicable"], 3) if row["applicable"] else None
            row["rate_if_undecided_failed"] = round(row["passed"] / row["replies"], 3)
        out[f"{name}_by_chat"] = dict(sorted(by_chat.items()))
    margins = [r["margin"] for r in records if r["margin"] is not None]
    out["mean_margin_nats_per_token"] = round(sum(margins) / len(margins), 4) if margins else None
    beats = [r["margin_beats"] for r in records if r.get("margin_beats") is not None]
    out["mean_margin_beats"] = round(sum(beats) / len(beats), 2) if beats else None
    return out


def _clears(passed: int, total: int, bar: float) -> bool:
    """Whether `passed` of `total` reaches `bar`, compared as exact counts.

    The displayed rates are rounded to three places, so a count just under a bar can read as clearing it
    (113 of 119 is 0.9496 and prints 0.95). The bar is on the ratio itself, written exactly from its decimal
    text (0.95 is 19/20), so 19 of 20 clears it and 113 of 119 does not."""
    if total <= 0:
        return False
    return Fraction(passed, total) >= Fraction(str(bar))


def bar_verdict(summary: dict[str, Any]) -> dict[str, Any]:
    """Each check's rate against its bar, read conservatively: undecided replies count as failures.

    For checks where a pooled rate is not the whole reading (on_topic is carried by the fifty-turn chat;
    context_sensitive can also clear pooled while a short chat fails), the verdict also names the worst
    chat's rate and fails when a chat is below the bar even if the pool clears it (every chat has replies,
    so every chat is judged). A check with no applicable reply is undecided, never passed. `passed` is true
    only when every check clears. A `rate` is rounded for display; `pass` is read from the exact counts, so
    a chat at 0.95 displayed can fail a 95% bar when its count is under it. The template head is a condition
    of the run, not one of the row's five scores, but the row requires it: a run that lost it fails even when
    every rate clears. It is read on the prompts that could be judged (turn 0 is undecided by design), and a
    run that never checked it is undecided on it."""

    out: dict[str, Any] = {}
    replies = summary.get("replies") or 0
    for name, bar in BARS.items():
        row = summary.get(name)
        entry: dict[str, Any]
        if not row or row.get("rate_if_undecided_failed") is None:
            entry = {"bar": bar, "rate": None, "pass": None}
        else:
            rate = row["rate_if_undecided_failed"]
            # The rate is passed over every record; when the counts are there they are exact and also say
            # whether any reply was judged at all (a run of all-undecided replies is not a 0% failure).
            cleared = (_clears(row["passed"], replies, bar) if replies and row.get("applicable")
                       and "passed" in row else rate >= bar)
            entry = {"bar": bar, "rate": rate, "pass": cleared}
        if name in WORST_CHAT_CHECKS:
            per_chat = summary.get(f"{name}_by_chat") or {}
            if per_chat:
                # A chat row from before `replies` and `rate_if_undecided_failed` were kept (2026-12-20) has
                # only `applicable`, `passed` and `rate`. Read it the way the pooled row is read: `passed` of
                # `replies` when both are there, its displayed rate otherwise, and never a crash. A chat
                # with no reply judged at all (every reply undecided) has 0 of 0: it sorts as the worst
                # chat, at 0.0 (the conservative rate's reading), not as a division by zero.
                def _replies(r: dict[str, Any]) -> int:
                    return r.get("replies", r.get("applicable", 0))

                def _conservative(r: dict[str, Any]) -> Fraction:
                    n = _replies(r)
                    return Fraction(r.get("passed", 0), n) if n else Fraction(0)

                worst = min(per_chat, key=lambda k: _conservative(per_chat[k]))
                row = per_chat[worst]
                worst_clears = (_clears(row.get("passed", 0), _replies(row), bar)
                                if _replies(row) else False)
                entry["worst_chat"] = {"chat": worst,
                                       "rate": (row.get("rate_if_undecided_failed", row.get("rate"))
                                                if _replies(row) else 0.0),
                                       "pass": worst_clears}
                # A chat under the bar fails the check even when the pooled row is missing (a stored
                # summary without its counts still has the per-chat rows): `None and False` is
                # `None`, so it is folded by hand. A chat that clears leaves the pool's verdict, and
                # undecided when there is none.
                entry["pass"] = False if not worst_clears or entry["pass"] is False else entry["pass"]
        out[name] = entry
    # The head check has no entry in BARS (it is not one of the five scores) but the row requires it,
    # so it is read here too. Not on the conservative rate: turn 0 of every chat is undecided by design
    # (one turn of history), so a 100% bar there could never pass a real run. Every prompt that could be
    # judged must keep its head, and a run that judged none is undecided. Limit: a run that judged one
    # prompt and could not judge the rest would read as a pass; such a prompt is the oversized one, and
    # its other checks fail long before this one.
    head = summary.get("template_head_kept")
    if not head or not head.get("applicable"):
        out["template_head_kept"] = {"bar": 1.0, "rate": None, "pass": None}
    else:
        out["template_head_kept"] = {"bar": 1.0, "rate": head["rate"],
                                     "rate_if_undecided_failed": head["rate_if_undecided_failed"],
                                     "pass": _clears(head["passed"], head["applicable"], 1.0)}
    out["passed"] = all(v["pass"] for v in out.values())
    return out


def make_loglik(tokenizer: Any, model: Any) -> LogLikFn:
    """loglik(messages, reply) -> (sum of reply-token logprobs, reply tokens) for a loaded transformers model.

    The prompt is rendered the way the bot renders it (finest_tunes.bot.prompt_ids), the reply is appended, and
    only the reply positions are scored. Needs torch; the driver imports it only when no loglik is injected."""
    import torch

    from finest_tunes.bot import MAX_POSITIONS, prompt_ids

    def loglik(messages: list[dict[str, str]], reply: str) -> tuple[float, int]:
        reply_ids = list(tokenizer.encode(reply, add_special_tokens=False))
        if not reply_ids:
            return 0.0, 0
        prompt = prompt_ids(tokenizer, messages, MAX_POSITIONS - len(reply_ids))
        ids = torch.tensor([prompt + reply_ids], device=next(model.parameters()).device)
        with torch.no_grad():
            logits = model(ids).logits[0].float()
        logp = torch.log_softmax(logits[len(prompt) - 1: -1], dim=-1)
        picked = logp.gather(1, torch.tensor(reply_ids, device=logp.device).unsqueeze(1)).squeeze(1)
        return float(picked.sum()), len(reply_ids)

    return loglik


def main(argv: list[str] | None = None, *, reply_fn: ReplyFn | None = None,
         loglik: LogLikFn | None = None, tokenizer: Any = None) -> int:
    """Driver: play the synthetic chats (and any --dialogues file) through the bot's memory window and print the
    counts and rates as JSON. Never prints message or reply text. reply_fn and loglik may be injected (tests);
    otherwise they come from the adapter at --base/--adapter (needs torch and a GPU)."""
    import argparse

    from finest_tunes.bot import DEFAULT_CONTEXT_MESSAGES

    p = argparse.ArgumentParser(description=(__doc__ or "").strip().split("\n")[0])
    p.add_argument("--base", type=Path, help="base model directory (with --adapter, for the real model)")
    p.add_argument("--adapter", type=Path, help="adapter directory from a training run")
    p.add_argument("--memory-window", type=int, default=DEFAULT_CONTEXT_MESSAGES,
                   help="verbatim messages in the bot's window (8 = ChatContext(max_messages=8))")
    p.add_argument("--min-content-words", type=int, default=MIN_CONTENT_WORDS,
                   help="shortest reply judged on topic; below it the reply is left out of the rate "
                        "(MIN_CONTENT_WORDS by default)")
    p.add_argument("--dialogues", type=Path, help="private dialogues file (load_dialogues shape), optional")
    p.add_argument("--llama-url", help="URL of a llama.cpp server with the adapter loaded (the bot's --llama-url "
                                       "path); replies come from it. Needs --base for the tokenizer; no loglik then")
    p.add_argument("--no-loglik", action="store_true", help="skip the context-sensitivity check")
    p.add_argument("--out", type=Path, help="also write the summary JSON here")
    p.add_argument("--summarize-wall", action="store_true",
                   help="fold evicted turns into the bot's conversation wall (needs the loaded model; "
                        "the wall is written by the base model with the adapter switched off)")
    args = p.parse_args(argv)

    model = None

    tok = tokenizer
    if args.llama_url:
        # The same HTTP reply path the clone bot uses; the server owns the weights, this process needs no GPU.
        if args.base is None:
            p.error("--base (the tokenizer directory) is required with --llama-url")
        from transformers import AutoTokenizer

        from finest_tunes.bot import make_llama_reply
        tok = tok or AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, use_fast=False)
        reply_fn = reply_fn or make_llama_reply(tok, args.llama_url, seed=EVAL_LLAMA_SEED)
        args.no_loglik = True  # the llama.cpp path returns no per-token likelihood of the real context
    elif reply_fn is None or (loglik is None and not args.no_loglik):
        if args.base is None or args.adapter is None:
            p.error("--base and --adapter are required unless --llama-url or injected reply_fn and loglik are given")
        from finest_tunes.bot import load_model, make_reply
        loaded_tok, model = load_model(args.base, args.adapter)
        tok = tok or loaded_tok
        reply_fn = reply_fn or seeded_reply(make_reply(tok, model), EVAL_LLAMA_SEED)
        if loglik is None and not args.no_loglik:
            loglik = make_loglik(tok, model)

    dialogues = list(SCRIPTS) + [LONG_SCRIPT]
    if args.dialogues is not None:
        # A private dialogue's "name" can be a real chat title or person, and the summary prints per-chat
        # keys, so the private ones are labelled by position instead.
        dialogues += [dict(d, name=f"private-{n}") for n, d in enumerate(load_dialogues(args.dialogues), 1)]
    summarize = None
    if args.summarize_wall:
        if model is None:
            p.error("--summarize-wall needs the loaded model (not --llama-url)")
        from finest_tunes.bot import make_summarizer
        summarize = make_summarizer(tok, model)
    records = run_dialogues(dialogues, reply_fn, None if args.no_loglik else loglik,
                            memory_window=args.memory_window, min_content_words=args.min_content_words,
                            tokenizer=tok, summarize=summarize)
    summary = summarise(records)
    summary["chats"] = len(dialogues)
    summary["summarize_wall"] = args.summarize_wall
    summary["memory_window"] = args.memory_window
    summary["min_content_words"] = args.min_content_words
    summary["bar"] = bar_verdict(summary)
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
