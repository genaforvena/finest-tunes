"""Row 7.3: the one function that sends from the owner's account.

`send_from_owner_account` is the only place in the repository that calls a send method on the account client
(Telethon's `client.send_message`). It sends only when both gates hold for the chat:

- the owner enabled the chat by bot command (the allowlist, row 7.1), and
- a fixed disclosure is on record for that chat (delivered and confirmed before any clone reply, row 7.2).

There is no per-reply approval, no timeout, no auto-enable and no batch path. A refusal raises; nothing is queued.

Nothing calls this function yet. Wiring the account listener to it is row 7.7, which waits for the owner.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from finest_tunes.disclosure import DisclosureNotice, DisclosureRecord


class ChatGate(Protocol):
    """What the send needs to know about a chat before it may speak from the owner's account."""

    def enabled(self, chat_id: int) -> bool:
        """True only when the owner enabled this chat by bot command."""

    def disclosed(self, chat_id: int) -> bool:
        """True only when the fixed disclosure for this chat was delivered and confirmed."""

    def silenced(self, chat_id: int) -> bool:
        """True when a contact's stop, the owner's hand-reply pause or `/clone off` applies (row 7.5)."""


class SendRefused(PermissionError):
    """The chat failed a gate; nothing was sent."""


async def send_from_owner_account(client: Any, gate: ChatGate, chat_id: int, text: str,
                                  notice: DisclosureNotice | None = None) -> Any:
    """Send `text` to `chat_id` from the owner's account, once, only if the chat is enabled and not silenced.

    Ordinary replies also need a disclosure on record. The disclosure itself (row 7.2) goes out with a `notice`
    from the owner's enable command, which covers only its own chat and its own constant text. Returns the client's
    result (the delivered message), so a confirmed delivery can be recorded.
    """
    if not gate.enabled(chat_id):
        raise SendRefused("chat is not enabled by the owner")
    if notice is None:
        if not gate.disclosed(chat_id):
            raise SendRefused("no disclosure on record for this chat")
    elif not notice.covers(chat_id, text):
        raise SendRefused("the disclosure notice does not cover this chat or text")
    if gate.silenced(chat_id):
        raise SendRefused("chat is silenced (stop, hand-reply pause or /clone off)")
    if not text.strip():
        raise ValueError("refusing to send empty text")
    return await client.send_message(chat_id, text)


async def deliver_disclosure(client: Any, gate: ChatGate, record: DisclosureRecord, notice: DisclosureNotice) -> bool:
    """Send the notice's fixed disclosure and, only if the delivery returns a real message id, record it.

    Returns True when the record was written. An unconfirmed delivery (no message id) leaves the chat's reply gate shut.
    """
    sent = await send_from_owner_account(client, gate, notice.chat_id, notice.text, notice=notice)
    message_id = getattr(sent, "id", sent)
    if not isinstance(message_id, int) or isinstance(message_id, bool) or message_id <= 0:
        return False  # sent but not confirmed: nothing is recorded and the reply gate stays shut
    return record.confirm(notice.chat_id, message_id)


async def reply_to_incoming(client: Any, gate: ChatGate, chat_id: int, make_reply: Callable[[], str]) -> bool:
    """Row 7.2: answer one incoming message from the owner's account, only in an open chat.

    A closed gate returns False before `make_reply` runs, so no model work and no send happen for an unenabled chat,
    a chat with no disclosure on record, or a silenced chat. An open gate generates one reply and sends it through
    `send_from_owner_account`, which checks the gates again. Returns True only when a send happened.
    """
    if gate.silenced(chat_id) or not (gate.enabled(chat_id) and gate.disclosed(chat_id)):
        return False
    await send_from_owner_account(client, gate, chat_id, make_reply())
    return True
