"""Row 7.4: the account listener reads incoming messages and does nothing else on the owner's account.

The listener polls a chat's recent messages through read-side client calls only. It never marks a chat read, never
reacts, never types, and never calls the helper verbs `mark-read`, `send`, `reply` or `send-file`. Whatever it
learns is handed to the `on_message` callback, which decides elsewhere (row 7.2) whether to speak; the listener
itself has no path to a send.

Wiring this listener to a real account is row 7.7, which waits for the owner. Nothing here connects to Telegram.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

# The only client methods the listener may call. Anything else on the client is off limits.
READ_METHODS = frozenset({"get_messages", "get_me"})


class AccountListener:
    """Polls one or more chats for messages newer than those already seen, read-side only."""

    def __init__(self, client: Any, on_message: Callable[[int, Any], None], limit: int = 20):
        self._client = client
        self._on_message = on_message
        self._limit = limit
        self._last_seen: dict[int, int] = {}

    async def poll(self, chat_id: int) -> int:
        """Fetch recent messages in `chat_id`, pass each unseen one to `on_message` oldest first.

        Returns the number of new messages delivered. The first poll of a chat only records the newest id, so a
        restart does not replay history into the callback.
        """
        messages = await self._client.get_messages(chat_id, limit=self._limit)
        ids = [m.id for m in messages]
        if not ids:
            return 0
        newest = max(ids)
        if chat_id not in self._last_seen:
            self._last_seen[chat_id] = newest
            return 0
        fresh = sorted((m for m in messages if m.id > self._last_seen[chat_id]), key=lambda m: m.id)
        for message in fresh:
            self._on_message(chat_id, message)
        self._last_seen[chat_id] = newest
        return len(fresh)
