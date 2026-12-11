"""Row 7.2: the disclosure record that opens the clone's reply gate for a chat.

A chat has a disclosure on record only after the fixed disclosure text was delivered and the delivery was confirmed.
The record holds chat ids and the Telegram message id of that delivery, never message text, names or tokens. It is
stored under the drafts dir (mode 600). `confirm` refuses anything but a real message id, so a record cannot be
made by guessing. A corrupt file starts empty rather than trusting its contents.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

DISCLOSURE_FILE = "disclosures.json"


class DisclosureRecord:
    """Chat id to the message id of its confirmed disclosure delivery."""

    def __init__(self, state_dir: Path | None = None):
        self._path = state_dir / DISCLOSURE_FILE if state_dir is not None else None
        self._delivered: dict[int, int] = {}
        self._load()

    def disclosed(self, chat_id: int) -> bool:
        return chat_id in self._delivered

    def __contains__(self, chat_id: int) -> bool:
        return self.disclosed(chat_id)

    def list(self) -> list[int]:
        return sorted(self._delivered)

    def confirm(self, chat_id: int, delivered_message_id: int) -> bool:
        """Record one confirmed disclosure delivery. True when newly recorded, False when already on record."""
        if not _is_int(chat_id):
            raise ValueError("chat id must be an integer")
        if not _is_int(delivered_message_id) or delivered_message_id <= 0:
            raise ValueError("refusing a disclosure record without a real delivered message id")
        if chat_id in self._delivered:
            return False
        self._delivered[chat_id] = delivered_message_id
        self._save()
        return True

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self._path.with_name(self._path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"delivered": {str(c): m for c, m in sorted(self._delivered.items())}}, f)
        os.replace(tmp, self._path)

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            items = raw["delivered"]
            if not isinstance(items, dict):
                raise ValueError("disclosure record is not a mapping")
            loaded = {int(c): int(m) for c, m in items.items()}
            if not all(m > 0 for m in loaded.values()):
                raise ValueError("disclosure record holds a bad message id")
            self._delivered = loaded
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            print("bot: saved disclosure record unreadable; starting empty", file=sys.stderr)
            self._delivered = {}


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# Row 7.2: the fixed disclosure text, one per language. The text is a constant; nothing else can be sent under it.
DISCLOSURE_TEXTS = {
    "ru": "Некоторые ответы здесь может писать ИИ-клон меня. Напиши «стоп», и он перестанет.",
    "en": 'Some replies here may be written by an AI clone of me. Write "stop" and it will stop.',
}

_ENABLE_TOKEN = object()  # held only by `enable_chat`; a notice cannot be built without it


class DisclosureNotice:
    """Permission to send one fixed disclosure to one chat from the owner's account. Built only by `enable_chat`.

    It carries the chat id and the constant text for that chat's language. It covers nothing else: a notice for
    chat 77 does not cover chat 78 or any other text.
    """

    def __init__(self, token: object, chat_id: int, language: str):
        if token is not _ENABLE_TOKEN:
            raise PermissionError("a disclosure notice is issued only by the owner's enable command")
        if not _is_int(chat_id):
            raise ValueError("chat id must be an integer")
        if language not in DISCLOSURE_TEXTS:
            raise ValueError(f"no disclosure text for language {language!r}")
        self._chat_id = chat_id
        self._text = DISCLOSURE_TEXTS[language]

    @property
    def chat_id(self) -> int:
        return self._chat_id

    @property
    def text(self) -> str:
        return self._text

    def covers(self, chat_id: int, text: str) -> bool:
        return chat_id == self._chat_id and text == self._text


def enable_chat(chat_id: int, language: str) -> DisclosureNotice:
    """The owner's enable command for one chat: issue the notice that lets the disclosure go out there."""
    return DisclosureNotice(_ENABLE_TOKEN, chat_id, language)
