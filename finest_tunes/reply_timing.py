"""Row 7.2 (owner rule, message #327): when the clone replies to unanswered messages.

In a chat that the owner enabled and that has a disclosure on record, the clone replies to an incoming message
that the owner has left unanswered for one hour. Rules, as the owner stated them:

- a hand reply from the owner within the hour cancels the pending reply;
- one reply per burst of unanswered messages, not one per message;
- messages that arrived before the chat was enabled and disclosed never get a reply;
- the gate is checked again when the hour is up, so `/clone off`, a stop or a disclosure removal silences it.

This module only decides *when* and *for which chat* a reply is due. It never sends, never reads message text and
never stores it. The caller passes times in (a fake clock in tests) and sends through `send_from_owner_account`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

HOLD_SECONDS = 3600.0


@dataclass
class _Burst:
    first_ts: float
    message_ids: list[int] = field(default_factory=list)


class ReplyTimer:
    """Tracks, per chat, the burst of incoming messages the owner has not answered yet."""

    def __init__(self, hold_seconds: float = HOLD_SECONDS):
        self._hold = hold_seconds
        self._bursts: dict[int, _Burst] = {}

    def pending(self, chat_id: int) -> bool:
        return chat_id in self._bursts

    def incoming(self, chat_id: int, message_id: int, ts: float, opened_at: float) -> bool:
        """Record one incoming message. True when it joins or starts a burst, False when it is ignored.

        `opened_at` is when the chat was enabled and disclosed. A message that arrived before that is ignored.
        """
        if ts < opened_at:
            return False
        burst = self._bursts.get(chat_id)
        if burst is None:
            self._bursts[chat_id] = _Burst(first_ts=ts, message_ids=[message_id])
        else:
            burst.message_ids.append(message_id)
        return True

    def owner_reply(self, chat_id: int) -> bool:
        """The owner answered by hand. True when this cancelled a pending reply."""
        return self._bursts.pop(chat_id, None) is not None

    def silence(self, chat_id: int) -> None:
        """Drop any pending reply for this chat (stop, `/clone off`, disclosure removed)."""
        self._bursts.pop(chat_id, None)

    def due(self, now: float, still_open: Callable[[int], bool]) -> list[int]:
        """Chats whose hour is up. Each burst is closed as it is returned, so one burst gets one reply.

        `still_open` is the gate, checked at fire time: a chat that is no longer enabled and disclosed is dropped
        without a reply.
        """
        fire: list[int] = []
        for chat_id in sorted(self._bursts):
            burst = self._bursts[chat_id]
            if now - burst.first_ts < self._hold:
                continue
            del self._bursts[chat_id]
            if still_open(chat_id):
                fire.append(chat_id)
        return fire
