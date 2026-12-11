"""Row 7.5: when the clone must stay quiet in a chat.

Three things silence the clone, and none of them is a send:

- a contact who writes `stop` or `стоп` silences that chat permanently;
- the owner's own hand reply in a chat pauses the clone there for 6 hours;
- `/clone off` stops the clone everywhere, and only an explicit `/clone on` brings it back.

`Silence.allowed(chat_id)` is the check the reply path asks before it generates or sends anything. The clock is
injected, so the tests use fixed times. Nothing here touches Telegram.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

HAND_REPLY_PAUSE = timedelta(hours=6)
STOP_WORDS = frozenset({"stop", "стоп"})
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")


def is_stop_text(text: str) -> bool:
    """True when a contact's whole message is the stop word, ignoring case, spaces and surrounding punctuation."""
    word = _EDGE_PUNCT.sub("", text.strip().casefold())
    return word in STOP_WORDS


class Silence:
    """Per-chat silence state for the clone. Holds only chat ids and timestamps, never message text."""

    def __init__(self, now: Callable[[], datetime] | None = None):
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._stopped: set[int] = set()
        self._paused_until: dict[int, datetime] = {}
        self._all_off = False

    def contact_wrote(self, chat_id: int, text: str) -> bool:
        """Record a contact's message. A stop word silences the chat for good. Returns True when it stopped."""
        if is_stop_text(text):
            self._stopped.add(chat_id)
            return True
        return False

    def owner_hand_reply(self, chat_id: int) -> None:
        """The owner typed a reply by hand in this chat: pause the clone there for six hours from now."""
        self._paused_until[chat_id] = self._now() + HAND_REPLY_PAUSE

    def clone_off(self) -> None:
        """`/clone off`: stop everywhere until `clone_on`."""
        self._all_off = True

    def clone_on(self) -> None:
        """`/clone on`: lift the global stop. Chats that were stopped by a contact stay stopped."""
        self._all_off = False

    def allowed(self, chat_id: int) -> bool:
        """True only when no stop, pause or global off applies to this chat right now."""
        if self._all_off or chat_id in self._stopped:
            return False
        until = self._paused_until.get(chat_id)
        return until is None or self._now() >= until

    def silenced(self, chat_id: int) -> bool:
        """The send-path form of `allowed`: True when a stop, pause or global off applies. The send gate asks this."""
        return not self.allowed(chat_id)
