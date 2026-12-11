"""Row 7.3: the one function that sends from the owner's account, and only on the owner's approval.

`send_from_owner_account` is the only place in the repository that calls a send method on the account client
(Telethon's `client.send_message`). It takes an `OwnerApproval`, which can be made in one way only: by
`bot.DraftBook.take_approval` after the owner tapped send on a draft (the text is the draft as it stands, so an
edit followed by a tap sends the owner's edited text). There is no timeout, no auto mode and no batch path: a
draft is sent once, when the owner taps, and the approval is consumed by the send.

Nothing calls this function yet. Wiring the account listener to it is row 7.7, which the owner approves.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OwnerApproval:
    """The owner's approval of one draft: the chat it is for and the exact text the owner tapped send on."""

    draft_id: int
    chat_id: int
    text: str


async def send_from_owner_account(client: Any, approval: OwnerApproval) -> None:
    """Send `approval.text` to `approval.chat_id` from the owner's account. Called once per approval."""
    if not isinstance(approval, OwnerApproval):
        raise TypeError("send_from_owner_account needs an OwnerApproval from a tapped send")
    if not approval.text.strip():
        raise ValueError("refusing to send empty approved text")
    await client.send_message(approval.chat_id, approval.text)
