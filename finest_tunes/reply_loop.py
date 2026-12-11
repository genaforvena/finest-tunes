"""Row 7.2: the reply loop that connects the account listener to the clone's replies.

The listener (row 7.4) only reads. Its `on_message` callback here queues each new message; `drain` then runs the
reply path for each one. A contact's `stop` silences the chat (row 7.5) and is never answered. Every reply goes
through `reply_to_incoming`, which asks the owner's gate before it generates anything and sends only through the one
send function (row 7.3).

`OwnerGate` is the ChatGate the send path reads: enabled from the owner's allowlist (row 7.1), disclosed from the
disclosure record (row 7.2), silenced from the silence state (row 7.5).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from finest_tunes.account import reply_to_incoming
from finest_tunes.disclosure import DisclosureRecord
from finest_tunes.silence import Silence


class OwnerGate:
    """The send path's view of one owner's state. Reads each gate on every call; holds no copies."""

    def __init__(self, allowlist: Any, record: DisclosureRecord, silence: Silence):
        self._allowlist = allowlist
        self._record = record
        self._silence = silence

    def enabled(self, chat_id: int) -> bool:
        return chat_id in self._allowlist

    def disclosed(self, chat_id: int) -> bool:
        return self._record.disclosed(chat_id)

    def silenced(self, chat_id: int) -> bool:
        return self._silence.silenced(chat_id)


class ReplyLoop:
    """Turns listener callbacks into replies. `on_message` only queues; `drain` does the async work."""

    def __init__(self, client: Any, gate: OwnerGate, silence: Silence, make_reply: Callable[[int, str], str]):
        self._client = client
        self._gate = gate
        self._silence = silence
        self._make_reply = make_reply
        self._queue: list[tuple[int, str]] = []

    def on_message(self, chat_id: int, message: Any) -> None:
        """The listener's callback. Records the text of a contact's message; the reply happens in `drain`.

        Messages the owner's account sent (`out`), including the disclosure and the clone's own replies, are never
        queued: answering them would loop the clone against itself.
        """
        if getattr(message, "out", False):
            return
        self._queue.append((chat_id, getattr(message, "text", "") or ""))

    async def drain(self) -> int:
        """Handle every queued message in order. Returns how many replies were sent."""
        sent = 0
        pending, self._queue = self._queue, []
        for chat_id, text in pending:
            if self._silence.contact_wrote(chat_id, text):
                continue  # a stop word: silence the chat, never answer it
            if await reply_to_incoming(self._client, self._gate, chat_id, lambda c=chat_id, t=text: self._make_reply(c, t)):
                sent += 1
        return sent
