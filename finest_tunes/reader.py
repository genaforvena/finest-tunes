"""Read a Telegram Desktop JSON export into per-chat message streams.

Accepts the all-chats `result.json` (top level `chats.list`) and the single-chat file (top level
`messages`). Service messages are skipped. Formatted text parts are flattened to plain text. Media and
forwards are marked, not dropped. A shape it does not know raises `ExportShapeError`: it never guesses.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class ExportShapeError(ValueError):
    """The file is not a Telegram Desktop export shape this reader knows."""


@dataclass(frozen=True)
class Message:
    id: int
    date: str
    sender: str
    sender_id: str
    text: str
    media: str | None
    forwarded: bool


@dataclass(frozen=True)
class Chat:
    id: int
    name: str
    kind: str
    messages: tuple[Message, ...]


def flatten_text(text: object) -> str:
    """Telegram stores text either as a string or as a list of strings and {"type", "text"} parts."""
    if isinstance(text, str):
        return text
    if isinstance(text, list):
        out = []
        for part in text:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                out.append(part["text"])
            else:
                raise ExportShapeError("unknown text part")
        return "".join(out)
    raise ExportShapeError("unknown text type")


def _media(raw: dict) -> str | None:
    if "media_type" in raw:
        return str(raw["media_type"])
    for key in ("photo", "file"):
        if key in raw:
            return key
    return None


def _message(raw: dict) -> Message:
    return Message(
        id=int(raw["id"]),
        date=str(raw.get("date", "")),
        sender=str(raw.get("from", "")),
        sender_id=str(raw.get("from_id", "")),
        text=flatten_text(raw.get("text", "")),
        media=_media(raw),
        forwarded="forwarded_from" in raw,
    )


def _chat(raw: dict) -> Chat:
    if not isinstance(raw.get("messages"), list):
        raise ExportShapeError("chat without a messages list")
    msgs = tuple(_message(m) for m in raw["messages"] if m.get("type") != "service")
    return Chat(id=int(raw["id"]), name=str(raw.get("name", "")), kind=str(raw.get("type", "")), messages=msgs)


def read_export(data: dict) -> list[Chat]:
    """Return one Chat per chat in an export object, in file order."""
    if isinstance(data.get("chats"), dict) and isinstance(data["chats"].get("list"), list):
        return [_chat(c) for c in data["chats"]["list"]]
    if isinstance(data.get("messages"), list) and "id" in data:
        return [_chat(data)]
    raise ExportShapeError("not an all-chats or single-chat Telegram Desktop export")


def read_export_file(path: str | Path) -> list[Chat]:
    with open(path, encoding="utf-8") as fh:
        return read_export(json.load(fh))
