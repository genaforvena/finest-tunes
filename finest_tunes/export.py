"""Fetch your own one-to-one chats with Telethon and write them in the simple dialogs format.

The output is what `reader.read_dialogs` reads: `owner_id`, `owner_name`, and `chats` with `peer`, `peer_id`
and messages with `id`, `from`, `out`, `text`, `ts`. Times are written as naive UTC ISO strings.

The API id and hash come from a `telegram.env` file under `$FT_HOME` (lines `TG_API_ID=...` and
`TG_API_HASH=...`), never from the repository. Telethon is imported only when the real client is started;
`export_dialogs` takes any client with the same methods, so tests use a fake one.
"""
from __future__ import annotations

import json
import os
from datetime import timezone
from pathlib import Path
from typing import Any


def read_env(path: str | Path) -> tuple[int, str]:
    """Return (api_id, api_hash) from a `telegram.env` file. Fails loudly if either is missing."""
    values: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip("\"'")
    try:
        return int(values["TG_API_ID"]), values["TG_API_HASH"]
    except (KeyError, ValueError) as exc:
        raise ValueError("telegram.env needs TG_API_ID (integer) and TG_API_HASH") from exc


def _ts(when: Any) -> str:
    """Telethon gives aware datetimes; the reader and builder compare naive ones, so store naive UTC."""
    return when.astimezone(timezone.utc).replace(tzinfo=None).isoformat()


async def _messages(client: Any, entity: Any) -> list[dict]:
    out = []
    async for m in client.iter_messages(entity, limit=None):
        out.append({
            "id": int(m.id),
            "from": str(m.sender_id if not m.out else "me"),
            "out": bool(m.out),
            "text": m.message or "",
            "ts": _ts(m.date),
        })
    out.reverse()  # Telethon yields newest first; the reader wants time order
    return out


async def export_dialogs(client: Any) -> dict:
    """Return the simple dialogs document for the account behind `client`. Only one-to-one chats are kept:
    groups and channels would dominate the mix and are not the owner's own conversations."""
    me = await client.get_me()
    owner_id = int(me.id)
    chats = []
    async for dialog in client.iter_dialogs():
        if not getattr(dialog, "is_user", False) or getattr(dialog.entity, "bot", False):
            continue  # bots (BotFather and the like) are users in Telethon, but not the owner's conversations
        chats.append({
            "peer": str(dialog.name or ""),
            "peer_id": int(dialog.id),
            "messages": await _messages(client, dialog.entity),
        })
    return {"owner_id": owner_id, "owner_name": str(me.first_name or ""), "chats": chats}


def write_dialogs(data: dict, path: str | Path) -> None:
    """Write the document as JSON, readable by the owner only (0600), also when the file already existed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)  # os.open keeps the mode of an existing file; set it explicitly
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)


async def fetch_to_file(session: str | Path, env_file: str | Path, out: str | Path) -> dict:
    """Start a Telethon client on `session` with the keys in `env_file` and write the dialogs to `out`.
    Returns counts only (chats and messages), never text."""
    from telethon import TelegramClient  # imported here: only the real export needs Telethon

    api_id, api_hash = read_env(env_file)
    async with TelegramClient(str(session), api_id, api_hash) as client:
        data = await export_dialogs(client)
    write_dialogs(data, out)
    return {"chats": len(data["chats"]), "messages": sum(len(c["messages"]) for c in data["chats"])}
