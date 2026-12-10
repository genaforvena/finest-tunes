"""Conversation coherence for the clone (acceptance row 3.7).

Runs scripted multi-turn chats through the bot's own context path (finest_tunes.bot.ChatContext, the same memory
window the bot uses) and scores each reply with deterministic checks and one likelihood check.

Checks per reply (a check is "not applicable" when it cannot be decided, and is then left out of its rate):
  non_empty      the reply has a non-space character
  same_script    the reply's dominant letter script equals the script of the message it answers
  not_echo       the reply is not the message it answers (or that message repeated back)
  on_topic       the reply shares content words with the last two turns (a coarse topic-switch floor)
  context_sensitive  the reply is likelier in its real context than in a shuffled one, by a margin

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
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finest_tunes.bot import ChatContext  # noqa: E402  -- the same memory the bot keeps per chat

ReplyFn = Callable[[int, list[dict[str, str]]], str]
LogLikFn = Callable[[list[dict[str, str]], str], tuple[float, int]]

CONTENT_MIN_LEN = 4
TOPIC_FLOOR = 0.1  # share of a reply's content words that must appear in the last two turns
MARGIN = 0.02  # nats per token the real context must win by over a shuffled one
MIN_CONTENT_WORDS = 3  # a shorter reply is too short to judge topic on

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


def dominant_script(text: str) -> str | None:
    """'cyrillic' or 'latin' by letter count, 'other' for other letters, None when there are no letters."""
    import unicodedata

    counts: dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        try:
            name = unicodedata.name(ch)
        except ValueError:
            name = "OTHER"
        key = "cyrillic" if name.startswith("CYRILLIC") else "latin" if name.startswith("LATIN") else "other"
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return None
    return max(counts, key=lambda k: counts[k])


def shuffled_context(messages: list[dict[str, str]], seed: int) -> list[dict[str, str]] | None:
    """A deterministic permutation of the turns, keeping the last turn last. None if it cannot differ."""
    if len(messages) < 3 or len({m["content"] for m in messages[:-1]}) < 2:
        return None
    head = list(messages[:-1])
    rng = random.Random(seed)  # noqa: S311 -- a fixed shuffle for an evaluation, not security
    for _ in range(20):
        rng.shuffle(head)
        if [m["content"] for m in head] != [m["content"] for m in messages[:-1]]:
            return head + [messages[-1]]
    return None


def check_reply(reply: str, incoming: str, recent: list[str]) -> dict[str, bool | None]:
    """Deterministic checks for one reply. `incoming` is the message it answers; `recent` the last two turns."""
    non_empty = bool(reply.strip())
    script_in, script_out = dominant_script(incoming), dominant_script(reply)
    same_script = None if script_in is None or script_out is None else script_in == script_out
    norm_reply = " ".join(tokens(reply))
    norm_in = " ".join(tokens(incoming))
    not_echo = norm_reply != norm_in and not (len(norm_in) >= 10 and norm_in in norm_reply)
    words = content_words(reply)
    if len(words) >= MIN_CONTENT_WORDS and recent:
        ctx_words = set().union(*(content_words(t) for t in recent))
        on_topic: bool | None = (len(words & ctx_words) / len(words)) >= TOPIC_FLOOR
    else:
        on_topic = None
    return {"non_empty": non_empty, "same_script": same_script, "not_echo": not_echo, "on_topic": on_topic}


def context_margin(loglik: LogLikFn, messages: list[dict[str, str]], reply: str, seed: int) -> float | None:
    """Per-token log-likelihood of the reply in its real context minus in a shuffled one. None when not applicable."""
    shuffled = shuffled_context(messages, seed)
    if shuffled is None:
        return None
    real_lp, real_n = loglik(messages, reply)
    fake_lp, fake_n = loglik(shuffled, reply)
    if real_n <= 0 or fake_n <= 0:
        return None
    return real_lp / real_n - fake_lp / fake_n


def run_dialogues(dialogues: list[dict[str, Any]], reply_fn: ReplyFn, loglik: LogLikFn | None = None,
                  memory_window: int = 50) -> list[dict[str, Any]]:
    """Play every dialogue through the bot's ChatContext and score each reply. Returns one record per turn."""
    records: list[dict[str, Any]] = []
    for chat_id, dialogue in enumerate(dialogues):
        ctx = ChatContext(memory_window)
        for turn, incoming in enumerate(dialogue["turns"]):
            ctx.add(chat_id, "user", incoming)
            history = ctx.messages(chat_id)
            reply = reply_fn(chat_id, history)
            recent = [m["content"] for m in history[-4:]]  # the last two exchanges, user and assistant turns
            checks = check_reply(reply, incoming, recent)
            if loglik is not None:
                margin = context_margin(loglik, history, reply, seed=chat_id * 1000 + turn)
                checks["context_sensitive"] = None if margin is None else margin >= MARGIN
                records.append({"dialogue": dialogue["name"], "turn": turn, "checks": checks, "margin": margin})
            else:
                records.append({"dialogue": dialogue["name"], "turn": turn, "checks": checks, "margin": None})
            ctx.add(chat_id, "assistant", reply)
    return records


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts and pass rates per check (applicable replies only). No text."""
    out: dict[str, Any] = {"replies": len(records)}
    names = sorted({k for r in records for k in r["checks"]})
    for name in names:
        vals = [r["checks"][name] for r in records if r["checks"].get(name) is not None]
        out[name] = {"applicable": len(vals), "passed": sum(1 for v in vals if v),
                     "rate": round(sum(1 for v in vals if v) / len(vals), 3) if vals else None}
    margins = [r["margin"] for r in records if r["margin"] is not None]
    out["mean_margin_nats_per_token"] = round(sum(margins) / len(margins), 4) if margins else None
    return out
