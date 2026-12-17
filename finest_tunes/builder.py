"""Turn per-chat message streams into training examples: a context of earlier turns and a target run.

A target is a maximal run of consecutive messages by the owner within one conversation. The context is
the last `context_turns` messages before the run in the same conversation, whoever sent them. A conversation
ends where the gap to the next message is longer than `max_gap_seconds`, except that an owner message
following someone else's stays in it however long the silence (a reply keeps the message it answers), so no
context or target crosses a gap between other speakers or between two owner messages.
Speakers are renamed: the owner is `me`, every other speaker is `P1`, `P2`, ... in order of first appearance
in that chat. Messages without text (media only, stickers) are left out before anything else is decided.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from finest_tunes.reader import Chat, Message

OWNER = "me"


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str


@dataclass(frozen=True)
class Example:
    chat_id: int
    context: tuple[Turn, ...]
    target: tuple[str, ...]
    first: datetime  # when the context starts (or the target, if there is no context)
    last: datetime  # when the last target message was sent
    lead_seconds: float | None = None  # gap from the message just before the target to its first message; None without one


def _when(message: Message) -> datetime:
    return datetime.fromisoformat(message.date)


def conversations(messages: list[Message], max_gap_seconds: float, owner_id: str | None = None) -> list[list[Message]]:
    """Split a time-ordered list of messages where the gap to the next one exceeds `max_gap_seconds`.

    With `owner_id`, a long silence never separates an owner reply from the message just before it: an answer
    sent hours after a question still belongs to the exchange that prompted it. Every other gap, including one
    between the owner's own consecutive messages, still splits.
    """
    out: list[list[Message]] = []
    for m in messages:
        keep = False
        if out:
            prev = out[-1][-1]
            within = (_when(m) - _when(prev)).total_seconds() <= max_gap_seconds
            replies_to_other = owner_id is not None and _is_owner(m, owner_id) and not _is_owner(prev, owner_id)
            keep = within or replies_to_other
        if keep:
            out[-1].append(m)
        else:
            out.append([m])
    return out


def _is_owner(message: Message, owner_id: str) -> bool:
    # Owner by id only: a peer whose display name is `me` must not become an owner target.
    return message.sender_id == owner_id


def _label(message: Message, owner_id: str, labels: dict[str, str]) -> str:
    """`me` for the owner; other speakers get `P1`, `P2`, ... in order of first appearance in the chat."""
    if _is_owner(message, owner_id):
        return OWNER
    key = message.sender_id or message.sender
    if key not in labels:
        labels[key] = f"P{len(labels) + 1}"
    return labels[key]


def build_examples(
    chats: list[Chat],
    owner_id: str,
    context_turns: int = 8,
    max_gap_seconds: float = 6 * 3600,
    max_lead_seconds: float | None = None,
) -> list[Example]:
    """Return every example from every chat, in chat order and then time order. Deterministic.

    With `max_lead_seconds` only the replies that follow a message from someone else within that many seconds are
    kept: the pairs the bot is asked to produce (a question or remark, then the owner's answer). Without it every
    target is kept, as before.
    """
    if context_turns < 1:
        raise ValueError("context_turns must be at least 1")
    if max_lead_seconds is not None and max_lead_seconds <= 0:
        raise ValueError("max_lead_seconds must be positive")
    examples: list[Example] = []
    for chat in chats:
        texted = [m for m in chat.messages if m.text.strip()]
        texted.sort(key=lambda m: (_when(m), m.id))
        labels: dict[str, str] = {}
        for conv in conversations(texted, max_gap_seconds, owner_id):
            i = 0
            while i < len(conv):
                if not _is_owner(conv[i], owner_id):
                    i += 1
                    continue
                j = i
                while j < len(conv) and _is_owner(conv[j], owner_id):
                    j += 1
                before = conv[max(0, i - context_turns) : i]
                lead = (_when(conv[i]) - _when(conv[i - 1])).total_seconds() if i > 0 else None
                if max_lead_seconds is not None and (lead is None or lead > max_lead_seconds):
                    i = j
                    continue
                examples.append(
                    Example(
                        chat_id=chat.id,
                        context=tuple(Turn(_label(m, owner_id, labels), m.text) for m in before),
                        target=tuple(m.text for m in conv[i:j]),
                        first=_when(before[0] if before else conv[i]),
                        last=_when(conv[j - 1]),
                        lead_seconds=lead,
                    )
                )
                i = j
    return examples
