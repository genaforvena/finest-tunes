"""Row 7.3: the one function that sends from the owner's account.

`send_from_owner_account` is the only place in the repository that calls a send method on the account client
(Telethon's `client.send_message`). It sends only when both gates hold for the chat:

- the owner enabled the chat by bot command (the allowlist, row 7.1), and
- a fixed disclosure is on record for that chat (delivered and confirmed before any clone reply, row 7.2).

There is no per-reply approval, no timeout, no auto-enable and no batch path. A refusal raises; nothing is queued.

Nothing calls this function yet. Wiring the account listener to it is row 7.7, which waits for the owner.
"""
from __future__ import annotations

from typing import Any, Protocol


class ChatGate(Protocol):
    """What the send needs to know about a chat before it may speak from the owner's account."""

    def enabled(self, chat_id: int) -> bool:
        """True only when the owner enabled this chat by bot command."""

    def disclosed(self, chat_id: int) -> bool:
        """True only when the fixed disclosure for this chat was delivered and confirmed."""


class SendRefused(PermissionError):
    """The chat failed a gate; nothing was sent."""


async def send_from_owner_account(client: Any, gate: ChatGate, chat_id: int, text: str) -> None:
    """Send `text` to `chat_id` from the owner's account, once, only if the chat is enabled and disclosed."""
    if not gate.enabled(chat_id):
        raise SendRefused("chat is not enabled by the owner")
    if not gate.disclosed(chat_id):
        raise SendRefused("no disclosure on record for this chat")
    if not text.strip():
        raise ValueError("refusing to send empty text")
    await client.send_message(chat_id, text)
