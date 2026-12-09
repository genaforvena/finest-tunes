"""Split examples into train and held-out: by time within each chat, plus a few whole chats held out.

For each chat that is not held out whole, the last part of its messages (by date) sets a cut time. An example
whose target starts at or after the cut is held out. An example whose span (context start to last target
message) crosses the cut is dropped, so no training example reaches into the held-out period. Chats held out
whole contribute only held-out examples. The choice of whole chats is drawn from a seed, so the same export
and seed always give the same split.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime

from finest_tunes.builder import Example
from finest_tunes.reader import Chat


@dataclass(frozen=True)
class Split:
    train: tuple[Example, ...]
    held_out: tuple[Example, ...]
    dropped_straddling: int
    held_out_chat_ids: tuple[int, ...]


def _cut(chat: Chat, fraction: float) -> datetime | None:
    """The time from which the chat's last `fraction` of texted messages is held out, or None if too short.

    Held-out messages are those at or after the cut. With tied times the cut never falls inside a tie, so the
    held share does not exceed `fraction` (it can be smaller, or the chat can stay in train).
    """
    times = sorted(datetime.fromisoformat(m.date) for m in chat.messages if m.text.strip())
    if len(times) < 2 or fraction == 0:
        return None
    n_hold = min(max(1, round(len(times) * fraction)), len(times) - 1)
    cut = times[len(times) - n_hold]
    if times[len(times) - n_hold - 1] == cut:
        # Tied timestamps: every message at the cut time would be held out, which can exceed the requested
        # share. Move the cut past the tie; if nothing is later, the chat stays whole in train.
        later = [t for t in times if t > cut]
        return later[0] if later else None
    return cut


def split_examples(
    chats: list[Chat],
    examples: list[Example],
    seed: int,
    held_out_fraction: float = 0.1,
    held_out_chat_fraction: float = 0.1,
) -> Split:
    """Return the train and held-out examples. Deterministic for a given seed and input."""
    for name, value in (("held_out_fraction", held_out_fraction), ("held_out_chat_fraction", held_out_chat_fraction)):
        if not 0 <= value < 1:
            raise ValueError(f"{name} must be in [0, 1)")

    chat_ids = sorted({c.id for c in chats})
    n_whole = min(round(len(chat_ids) * held_out_chat_fraction), max(0, len(chat_ids) - 1))
    # A seeded choice of chats for reproducible splits, not a secret: S311 does not apply.
    whole = frozenset(random.Random(seed).sample(chat_ids, n_whole))  # noqa: S311

    cuts = {c.id: _cut(c, held_out_fraction) for c in chats}
    train: list[Example] = []
    held: list[Example] = []
    dropped = 0
    for e in examples:
        if e.chat_id in whole:
            held.append(e)
            continue
        cut = cuts.get(e.chat_id)
        if cut is None or e.last < cut:
            train.append(e)
        elif e.first >= cut:
            held.append(e)
        else:
            dropped += 1
    return Split(tuple(train), tuple(held), dropped, tuple(sorted(whole)))
