"""Long-polling Telegram bot that answers through base plus adapter (acceptance row 4.1).

By default only the owner's account gets a reply; every other sender gets nothing at all (no reply, no error text).
The Telegram API is reached through `TelegramAPI`, whose base URL can point at a fake server in tests. The reply
function is injected, so the tests can use the stand-in model; `make_reply` builds the real one from a tokenizer,
a base model and an adapter directory.

    python3 -m finest_tunes.bot --token-file TOKEN --owner-id ID --base BASE_DIR --adapter ADAPTER_DIR

The token is read from a file, never from the command line, and message text is never logged.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from finest_tunes.prepare import PRIVATE_PEER_LABEL, speaker_content

API_ROOT = "https://api.telegram.org"


class TelegramAPI:
    def __init__(self, token: str, api_root: str = API_ROOT, timeout: float = 60.0):
        self._base = f"{api_root}/bot{token}"
        self._timeout = timeout

    def _call(self, method: str, params: dict[str, Any]) -> Any:
        data = urllib.parse.urlencode(params).encode("utf-8")
        url = f"{self._base}/{method}"  # the API root is a fixed https address, never user input
        with urllib.request.urlopen(url, data=data, timeout=self._timeout) as resp:  # noqa: S310
            raw = resp.read()
        # Every malformed reply is a RuntimeError, the one type run_polling retries on. The text is never included.
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError(f"telegram {method} sent a non-JSON reply") from exc
        if not isinstance(body, dict) or not body.get("ok") or "result" not in body:
            raise RuntimeError(f"telegram {method} failed")  # the description may echo request data: not included
        return body["result"]

    def get_updates(self, offset: int, poll_seconds: int = 25) -> list[dict[str, Any]]:
        updates = self._call("getUpdates", {"offset": offset, "timeout": poll_seconds})
        if not isinstance(updates, list):  # a number or null result is malformed: the poller retries, never iterates it
            raise RuntimeError("telegram getUpdates sent a result that is not a list")
        return updates

    def send_message(self, chat_id: int, text: str, reply_markup: dict[str, Any] | None = None) -> None:
        chunks = split_for_telegram(text)
        for i, chunk in enumerate(chunks):
            params: dict[str, Any] = {"chat_id": chat_id, "text": chunk}
            if reply_markup is not None and i == len(chunks) - 1:  # buttons ride the last chunk only
                params["reply_markup"] = json.dumps(reply_markup)
            self._call("sendMessage", params)

    def edit_message_text(self, chat_id: int, message_id: int, text: str) -> None:
        self._call("editMessageText", {"chat_id": chat_id, "message_id": message_id, "text": text})

    def answer_callback_query(self, callback_id: str, text: str = "") -> None:
        params: dict[str, Any] = {"callback_query_id": callback_id}
        if text:
            params["text"] = text
        self._call("answerCallbackQuery", params)

    def send_chat_action(self, chat_id: int, action: str = "typing") -> None:
        self._call("sendChatAction", {"chat_id": chat_id, "action": action})


TELEGRAM_CHUNK = 4000  # Telegram refuses a message over 4096 characters; the margin covers UTF-16 surrogate pairs


def split_for_telegram(text: str, limit: int = TELEGRAM_CHUNK) -> list[str]:
    """Cut a reply into messages of at most `limit` characters, at the last newline or space when there is one."""
    chunks = []
    rest = text
    while len(rest) > limit:
        cut = max(rest.rfind("\n", 0, limit + 1), rest.rfind(" ", 0, limit + 1))
        if cut <= 0:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks.append(rest)
    return chunks


RESET_COMMANDS = ("/reset", "/clear")  # both wipe one chat: its verbatim turns and its conversation wall
WALL_COMMAND = "/wall"  # shows the conversation wall of this chat
DEFAULT_CONTEXT_MESSAGES = 50  # verbatim turns per chat, owner and bot turns alike (operator #146)
SUMMARY_EVERY = 10  # evicted turns folded into the conversation wall at a time
SUMMARY_WORDS = 250  # the conversation wall is kept at most this long
SUMMARY_MAX_TOKENS = 400
STATE_FILE = "conversation.json"  # under the state dir; mode 600; holds the message text, so never logged
SUMMARY_HEAD = "Summary of the earlier conversation with this person (written by you, for you):\n"
PROBE_COMMAND = "/probe"  # start or resume the mirror probe (row 3.8); "/probe done" ends it
SKIP_COMMAND = "/skip"  # skip the pending probe prompt without generating
PROBE_FILE = "probe.json"  # under the probe dir; mode 600; holds pool prompts and clone replies, so never logged
DRAFTS_COMMAND = "/drafts"  # owner-only allowlist commands (row 7.1): /drafts add|remove|list <chat id>
DRAFTS_FILE = "drafts-allowlist.json"  # under the drafts dir; mode 600; chat ids only, never message text


class DraftAllowlist:
    """Drafts allowlist (row 7.1): chat ids the owner opted in for draft generation.

    Starts empty. Changed only by `add`/`remove`, which the bot calls only for the owner's `/drafts`
    commands (handle_update rejects every other sender before reaching them). Stored as chat ids only
    under the drafts dir (mode 600): no message text, names or tokens are ever written. With no
    state_dir the set is in memory only. A corrupt file starts empty rather than trusting its contents.
    """

    def __init__(self, state_dir: Path | None = None):
        self._path = state_dir / DRAFTS_FILE if state_dir is not None else None
        self._chat_ids: set[int] = set()
        self._load()

    def __contains__(self, chat_id: int) -> bool:
        return chat_id in self._chat_ids

    def list(self) -> list[int]:
        return sorted(self._chat_ids)

    def add(self, chat_id: int) -> bool:
        """Allowlist one chat id. True when newly added, False when already listed."""
        if chat_id in self._chat_ids:
            return False
        self._chat_ids.add(chat_id)
        self._save()
        return True

    def remove(self, chat_id: int) -> bool:
        """Drop one chat id. True when it was listed."""
        if chat_id not in self._chat_ids:
            return False
        self._chat_ids.discard(chat_id)
        self._save()
        return True

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self._path.with_name(self._path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"chat_ids": sorted(self._chat_ids)}, f)
        os.replace(tmp, self._path)

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            ids = raw["chat_ids"]
            if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
                raise ValueError("allowlist is not a list of chat ids")
            self._chat_ids = set(ids)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            print("bot: saved drafts allowlist unreadable; starting empty", file=sys.stderr)
            self._chat_ids = set()


def maybe_draft(allowlist: DraftAllowlist, chat_id: int, messages: list[dict[str, str]],
                reply: ReplyFn) -> str | None:
    """The row 7.1 gate: one draft from `reply` for a listed chat, else None without calling `reply`.

    Unlisted chats never produce a draft (and never invoke generation). The listener and draft UI
    (rows 7.2/7.4) call this; nothing sends the result from here.
    """
    if chat_id not in allowlist:
        return None
    incoming = messages[-1]["content"] if messages else ""
    return clean_reply(reply(chat_id, messages), incoming)


DRAFT_CALLBACK_PREFIX = "draft:"  # inline-button callback data: draft:<send|edit|skip>:<id>



class DraftBook:
    """Pending drafts awaiting the owner's tap (row 7.2).

    In-memory only: a draft is shown to the owner in the clone bot and, until the owner taps
    send/edit/skip, nothing leaves this process. Tapping send records the owner's approval
    for that exact draft text (nothing sends from the owner's account here). Edit marks the
    draft awaiting the owner's next message, whose text replaces the draft. Skip drops it.
    Draft text is never logged.
    """

    def __init__(self):
        self._next = 1
        self._drafts: dict[int, dict[str, Any]] = {}

    def add(self, chat_id: int, text: str) -> int:
        draft_id = self._next
        self._next += 1
        self._drafts[draft_id] = {"chat_id": chat_id, "text": text, "state": "pending"}
        return draft_id

    def get(self, draft_id: int) -> dict[str, Any] | None:
        return self._drafts.get(draft_id)

    def awaiting_edit(self, chat_id: int = 0) -> int | None:
        """The draft awaiting the owner's edited text, if any.

        The editing state is set only by the owner-only callback handler, and handle_update
        reaches this only in the owner's private chat. The draft's own chat_id is the source
        chat, not the owner chat the edited text arrives in, so matching is by state.
        """
        for draft_id, draft in self._drafts.items():
            if draft["state"] == "editing":
                return draft_id
        return None

    def apply_edit(self, draft_id: int, text: str) -> bool:
        draft = self._drafts.get(draft_id)
        if draft is None:
            return False
        draft["text"] = text
        draft["state"] = "pending"
        return True

    def approve(self, draft_id: int) -> dict[str, Any] | None:
        """Mark send tapped: returns the draft's (chat_id, text), else None. Sends nothing by itself."""
        draft = self._drafts.get(draft_id)
        if draft is None:
            return None
        draft["state"] = "approved"
        return draft

    def drop(self, draft_id: int) -> bool:
        return self._drafts.pop(draft_id, None) is not None

    def __len__(self) -> int:
        return len(self._drafts)


def draft_keyboard(draft_id: int) -> dict[str, Any]:
    """Inline buttons send/edit/skip carrying only the draft id, never draft text."""
    return {"inline_keyboard": [[
        {"text": "send", "callback_data": f"{DRAFT_CALLBACK_PREFIX}send:{draft_id}"},
        {"text": "edit", "callback_data": f"{DRAFT_CALLBACK_PREFIX}edit:{draft_id}"},
        {"text": "skip", "callback_data": f"{DRAFT_CALLBACK_PREFIX}skip:{draft_id}"},
    ]]}


def present_draft(api: TelegramAPI, owner_id: int, book: DraftBook, chat_id: int, text: str) -> int:
    """Show one draft to the owner chat only, with send/edit/skip buttons. Returns the draft id."""
    draft_id = book.add(chat_id, text)
    shown = f"draft for chat {chat_id}:\n{text}"
    api.send_message(owner_id, shown, reply_markup=draft_keyboard(draft_id))
    return draft_id


def present_draft_for_incoming(api: TelegramAPI, owner_id: int, book: DraftBook,
                               allowlist: DraftAllowlist, chat_id: int,
                               messages: list[dict[str, str]], reply: ReplyFn) -> int | None:
    """Row 7.2: one draft from `maybe_draft`, shown only to the owner; None (no generation, no send) if unlisted/empty."""
    text = maybe_draft(allowlist, chat_id, messages, reply)
    if not text:
        return None
    return present_draft(api, owner_id, book, chat_id, text)



class Reply(str):
    """Reply text that also records how generation ended: "stop" (chat end), "cap" (token bound) or "time" (the
    reply wall). It is a plain str everywhere the bot uses it, so callers need not know."""

    ended: str = "stop"

    def __new__(cls, text: str, ended: str) -> Reply:
        obj = super().__new__(cls, text)
        obj.ended = ended
        return obj


# A reply function gets the chat id and the messages so far (role/content dicts, the newest last) and returns text
# (a Reply when the caller needs to know how generation ended).
ReplyFn = Callable[[int, list[dict[str, str]]], str]
# A summarize function gets the chat id, the conversation wall so far and the evicted turns; it returns the new wall.
SummarizeFn = Callable[[int, str, list[dict[str, str]]], str]


class ChatContext:
    """Per chat: the last `max_messages` turns verbatim, and a conversation wall that holds the older turns.

    A turn that falls out of the verbatim window waits in `pending`; every SUMMARY_EVERY of them the summarize
    function folds them into the wall (a rolling summary, at most SUMMARY_WORDS words). Without a summarize function
    the evicted turns are dropped, as before. With a state_dir the whole state is saved there (mode 600) after each
    change, so a restart keeps the thread. `reset` clears one chat.
    """

    def __init__(self, max_messages: int = DEFAULT_CONTEXT_MESSAGES, *, summarize: SummarizeFn | None = None,
                 state_dir: Path | None = None):
        self._max = max(0, max_messages)  # a negative window would pop from an empty list in add()
        self._summarize = summarize
        self._path = state_dir / STATE_FILE if state_dir is not None else None
        self._chats: dict[int, dict[str, Any]] = {}
        self._load()

    def _chat(self, chat_id: int) -> dict[str, Any]:
        return self._chats.setdefault(chat_id, {"wall": "", "pending": [], "recent": []})

    def messages(self, chat_id: int) -> list[dict[str, str]]:
        """The prompt history: the conversation wall (as a system turn), the pending turns, the verbatim turns."""
        c = self._chats.get(chat_id)
        if c is None:
            return []
        head = [{"role": "system", "content": SUMMARY_HEAD + c["wall"]}] if c["wall"] else []
        return head + [dict(m) for m in c["pending"] + c["recent"]]

    def wall(self, chat_id: int) -> str:
        c = self._chats.get(chat_id)
        return c["wall"] if c else ""

    def add(self, chat_id: int, role: str, text: str) -> None:
        c = self._chat(chat_id)
        c["recent"].append({"role": role, "content": text})
        while len(c["recent"]) > self._max:
            evicted = c["recent"].pop(0)
            if self._summarize is not None:
                c["pending"].append(evicted)
        self._save()

    def fold(self, chat_id: int) -> bool:
        """Fold the pending turns into the conversation wall once SUMMARY_EVERY of them wait. True when it did."""
        c = self._chats.get(chat_id)
        if self._summarize is None or c is None or len(c["pending"]) < SUMMARY_EVERY:
            return False
        batch = [dict(m) for m in c["pending"]]
        new_wall = self._summarize(chat_id, c["wall"], batch)  # a failure leaves the pending turns for the next try
        c["wall"] = new_wall
        del c["pending"][:len(batch)]
        self._save()
        return True

    def reset(self, chat_id: int) -> None:
        self._chats.pop(chat_id, None)
        self._save()

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self._path.with_name(self._path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in self._chats.items()}, f, ensure_ascii=False)
        os.replace(tmp, self._path)

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            chats = {int(k): v for k, v in raw.items()}
            for c in chats.values():  # a hand-edited or half-written file must not crash the first prompt
                if not (isinstance(c, dict) and isinstance(c.get("wall"), str)
                        and all(isinstance(c.get(k), list) for k in ("pending", "recent"))
                        and all(isinstance(m, dict) and isinstance(m.get("role"), str)
                                and isinstance(m.get("content"), str)
                                for k in ("pending", "recent") for m in c[k])):
                    raise ValueError("saved chat entry has the wrong shape")
            self._chats = chats
        except (OSError, ValueError, TypeError, AttributeError):
            print("bot: saved conversation state unreadable; starting empty", file=sys.stderr)
            self._chats = {}


class ProbeSession:
    """Mirror probe (row 3.8): pool prompts sent one at a time to the owner, clone replies recorded.

    Opt-in: a session exists only when the bot is started with a prompt pool. `/probe` sends the next pending
    prompt; the owner's next message (its text is only the trigger) generates a clone reply to that prompt
    alone, with no ChatContext read or write, so a probe run cannot pollute the real conversation. `/skip`
    records the pending prompt as skipped without generating. `/probe done` ends the run. Records are saved
    under the probe dir (mode 600) after each step, so a restart resumes at the pending prompt.
    """

    def __init__(self, prompts: list[str], state_dir: Path | None = None):
        self._prompts = [p for p in prompts if isinstance(p, str) and p.strip()]
        self._path = state_dir / PROBE_FILE if state_dir is not None else None
        self._index = 0  # prompts before this index are recorded (answered or skipped)
        self._pending: str | None = None
        self._active = False
        self._records: list[dict[str, Any]] = []
        self._load()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def pending(self) -> str | None:
        return self._pending

    @property
    def records(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._records]

    @property
    def total(self) -> int:
        return len(self._prompts)

    @property
    def answered(self) -> int:
        return sum(1 for r in self._records if not r["skipped"])

    @property
    def skipped(self) -> int:
        return sum(1 for r in self._records if r["skipped"])

    def _ensure_pending(self) -> None:
        if self._pending is None and self._index < len(self._prompts):
            self._pending = self._prompts[self._index]

    def start(self) -> str | None:
        """Activate the probe and return the pending prompt, or None when the pool is exhausted."""
        self._active = True
        self._ensure_pending()
        self._save()
        return self._pending

    def finish(self) -> None:
        self._active = False
        self._save()

    def _advance(self, reply: str | None) -> str | None:
        prompt = self._pending
        if prompt is None:
            return None
        self._records.append({"prompt": prompt, "reply": reply, "skipped": reply is None})
        self._index += 1
        self._pending = None
        self._ensure_pending()
        self._save()
        return self._pending

    def record_reply(self, reply: str) -> str | None:
        """Record the clone reply to the pending prompt; return the next prompt, or None at the end."""
        return self._advance(reply)

    def record_skip(self) -> str | None:
        """Record the pending prompt as skipped (no generation); return the next prompt, or None at the end."""
        return self._advance(None)

    def summary(self) -> str:
        return f"probe finished: {self.answered} answered, {self.skipped} skipped of {self.total}"

    def _save(self) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self._path.with_name(self._path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"index": self._index, "pending": self._pending, "active": self._active,
                       "records": self._records}, f, ensure_ascii=False)
        os.replace(tmp, self._path)

    def _load(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            index = raw["index"]
            if not isinstance(index, int) or isinstance(index, bool):
                raise ValueError("probe index is not a count")
            pending = raw["pending"]
            records = list(raw["records"])
            if not (0 <= index <= len(self._prompts)) or len(records) != index:
                raise ValueError("probe records do not match its index")
            if pending is not None and (not isinstance(pending, str) or index >= len(self._prompts)
                                         or pending != self._prompts[index]):
                raise ValueError("probe pending prompt is not the next pool prompt")
            for record in records:
                if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
                    raise ValueError("probe record has no prompt")
                skipped = record.get("skipped")
                if not isinstance(skipped, bool) or skipped != (record.get("reply") is None):
                    raise ValueError("probe record does not agree on skipped")
                if record.get("reply") is not None and not isinstance(record["reply"], str):
                    raise ValueError("probe reply is not text")
            self._index = index
            self._pending = pending
            active = raw["active"]
            if not isinstance(active, bool):
                raise ValueError("probe active is not a flag")
            self._active = active
            self._records = records
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            print("bot: saved probe state unreadable; starting empty", file=sys.stderr)
            self._index, self._pending, self._active, self._records = 0, None, False, []


def _while_typing(api: TelegramAPI, chat_id: int, work: Callable[[], str]) -> str:
    """Run work() while the chat shows 'typing' every few seconds, so the owner sees the bot is alive.

    A failed typing action is ignored: it only changes what the owner sees, never the reply.
    """
    done = threading.Event()

    def ping() -> None:
        while True:
            with contextlib.suppress(Exception):  # cosmetic only: nothing to log, nothing to retry
                api.send_chat_action(chat_id, "typing")
            if done.wait(TYPING_INTERVAL_SECONDS):
                return

    thread = threading.Thread(target=ping, daemon=True)
    thread.start()
    try:
        return work()
    finally:
        done.set()
        thread.join(timeout=5)


def _probe_reply(api: TelegramAPI, chat_id: int, probe: ProbeSession, reply: ReplyFn, prompt: str) -> bool:
    """Generate the clone reply to one probe prompt, record it, send it and the next prompt. Never touches
    ChatContext. A failed or empty generation leaves the prompt pending, so the owner's next message retries it.
    The pending prompt (public pool text) is the only input: the trigger message text is never used."""
    incoming = speaker_content(PRIVATE_PEER_LABEL, prompt)
    try:
        answer = _while_typing(api, chat_id, lambda: reply(chat_id, [{"role": "user", "content": incoming}]))
    except Exception as exc:  # the bot keeps running; the failure is reported by type only
        print(f"bot: probe generation failed ({type(exc).__name__})", file=sys.stderr)
        return False
    answer = clean_reply(answer, prompt)
    if not answer:
        return False
    nxt = probe.record_reply(answer)
    api.send_message(chat_id, answer)
    if nxt is None:
        probe.finish()
        api.send_message(chat_id, probe.summary())
    else:
        api.send_message(chat_id, nxt)
    return True


def _handle_drafts_command(api: TelegramAPI, chat_id: int, drafts: DraftAllowlist, stripped: str) -> None:
    """Owner-only `/drafts` (row 7.1): add/remove/list chat ids on the allowlist.

    Only reachable past handle_update's owner check, so non-owners can never change (or list) it.
    Replies carry chat ids only, never message text.
    """
    parts = stripped.split()
    usage = "usage: /drafts add|remove <chat id>, /drafts list"
    if len(parts) == 2 and parts[1] == "list":
        ids = drafts.list()
        api.send_message(chat_id, "drafts allowlist: " + (", ".join(str(i) for i in ids) if ids else "(empty)"))
        return
    if len(parts) == 3 and parts[1] in ("add", "remove"):
        try:
            target = int(parts[2])
        except ValueError:
            api.send_message(chat_id, usage)
            return
        if parts[1] == "add":
            api.send_message(chat_id, f"drafts: {target} added" if drafts.add(target) else f"drafts: {target} already listed")
        else:
            api.send_message(chat_id, f"drafts: {target} removed" if drafts.remove(target) else f"drafts: {target} not listed")
        return
    api.send_message(chat_id, usage)


def handle_callback_query(update: dict[str, Any], owner_id: int, api: TelegramAPI,
                          draft_book: DraftBook) -> bool:
    """Row 7.2 buttons: owner-only send/edit/skip for one pending draft.

    Non-owners get nothing (no answer, no state change), so a stranger can neither see nor
    act on a draft. send only records approval for that exact draft (row 7.3 sends from the
    owner's account); edit waits for the owner's next message; skip drops the draft.
    No draft text is logged; the callback answer carries fixed words only.
    """
    query = update.get("callback_query") or {}
    sender = (query.get("from") or {}).get("id")
    callback_id = query.get("id")
    data = query.get("data")
    chat_id = ((query.get("message") or {}).get("chat") or {}).get("id")
    if sender != owner_id or not isinstance(callback_id, str) or not isinstance(data, str):
        return False
    if chat_id != owner_id:  # drafts are presented in the owner's own chat only
        return False
    parts = data.split(":")
    if len(parts) != 3 or parts[0] != "draft" or parts[1] not in ("send", "edit", "skip"):
        api.answer_callback_query(callback_id, "unknown draft action")
        return False
    try:
        draft_id = int(parts[2])
    except ValueError:
        api.answer_callback_query(callback_id, "unknown draft")
        return False
    draft = draft_book.get(draft_id)
    if draft is None:
        api.answer_callback_query(callback_id, "draft no longer pending")
        return False
    if parts[1] == "skip":
        draft_book.drop(draft_id)
        api.answer_callback_query(callback_id, "draft skipped")
    elif parts[1] == "edit":
        draft["state"] = "editing"
        api.answer_callback_query(callback_id, "send your edited text next")
        api.send_message(owner_id, "send the edited text as your next message")
    else:  # send
        draft_book.approve(draft_id)
        api.answer_callback_query(callback_id, "draft approved")
    return True


def handle_update(update: dict[str, Any], owner_id: int, api: TelegramAPI, reply: ReplyFn,
                  context: ChatContext | None = None, probe: ProbeSession | None = None,
                  drafts: DraftAllowlist | None = None, draft_book: DraftBook | None = None) -> bool:
    """Answer one update if it is a text message from the owner. Returns True when a reply was sent.

    A failed generation sends nothing and stores nothing, so the next message starts from the same context. Only
    the exception's type name goes to stderr: never the message text.
    """
    context = context if context is not None else ChatContext()
    message = update.get("message") or {}
    sender = (message.get("from") or {}).get("id")
    text = message.get("text")
    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    # Private chat only: a reply in a group would show generated text to everyone in it.
    if sender != owner_id or chat.get("type") != "private" or not isinstance(chat_id, int):
        return False
    if not isinstance(text, str) or not text.strip():
        return False
    if text.strip() in RESET_COMMANDS:
        context.reset(chat_id)
        api.send_message(chat_id, "context cleared")
        return True
    if text.strip() == WALL_COMMAND:
        api.send_message(chat_id, context.wall(chat_id) or "no conversation wall yet")
        return True
    if drafts is not None:
        stripped = text.strip()
        if stripped == DRAFTS_COMMAND or stripped.startswith(f"{DRAFTS_COMMAND} "):
            _handle_drafts_command(api, chat_id, drafts, stripped)
            return True
    if draft_book is not None:
        editing = draft_book.awaiting_edit(chat_id)
        if editing is not None:
            draft_book.apply_edit(editing, text.strip())
            draft = draft_book.get(editing)
            api.send_message(chat_id, f"draft for chat {draft['chat_id']}:\n{draft['text']}",
                             reply_markup=draft_keyboard(editing))
            return True
    if probe is not None:
        stripped = text.strip()
        if stripped == SKIP_COMMAND:
            if not probe.active or probe.pending is None:
                api.send_message(chat_id, "no probe prompt pending")
                return True
            nxt = probe.record_skip()
            if nxt is None:
                probe.finish()
                api.send_message(chat_id, probe.summary())
            else:
                api.send_message(chat_id, nxt)
            return True
        if stripped == PROBE_COMMAND or stripped == f"{PROBE_COMMAND} done":
            if stripped.endswith(" done"):
                probe.finish()
                api.send_message(chat_id, probe.summary())
                return True
            nxt = probe.start()
            api.send_message(chat_id, nxt if nxt is not None else probe.summary())
            return True
        if probe.active and probe.pending is not None:
            return _probe_reply(api, chat_id, probe, reply, probe.pending)
    incoming = speaker_content(PRIVATE_PEER_LABEL, text)  # rendered as training renders the other party's turns
    prompt = context.messages(chat_id) + [{"role": "user", "content": incoming}]
    try:
        answer = _while_typing(api, chat_id, lambda: reply(chat_id, prompt))
    except Exception as exc:  # the bot keeps running; the failure is reported by type only
        print(f"bot: generation failed ({type(exc).__name__})", file=sys.stderr)
        return False
    answer = clean_reply(answer, text)
    if not answer:
        return False
    context.add(chat_id, "user", incoming)
    context.add(chat_id, "assistant", answer)
    api.send_message(chat_id, answer)
    try:  # after the reply is sent, so the owner never waits for the summary
        context.fold(chat_id)
    except Exception as exc:  # the thread keeps its pending turns; the failure is reported by type only
        print(f"bot: conversation wall not updated ({type(exc).__name__})", file=sys.stderr)
    return True


def run_polling(api: TelegramAPI, owner_id: int, reply: ReplyFn, *, max_rounds: int | None = None,
                context: ChatContext | None = None, probe: ProbeSession | None = None,
                drafts: DraftAllowlist | None = None, draft_book: DraftBook | None = None) -> int:
    """Poll for updates and answer the owner. Returns the number of replies sent. A failed round is retried."""
    context = context if context is not None else ChatContext()
    offset = 0
    sent = 0
    rounds = 0
    while max_rounds is None or rounds < max_rounds:
        rounds += 1
        try:
            updates = api.get_updates(offset)
        except (OSError, RuntimeError):
            time.sleep(5)  # network or API error: poll again; nothing is logged that could carry message text
            continue
        for update in updates:
            update_id = update.get("update_id") if isinstance(update, dict) else None
            if not isinstance(update_id, int):
                continue  # a malformed update is skipped, never allowed to stop the poller
            offset = max(offset, update_id + 1)
            try:
                if draft_book is not None and isinstance(update, dict) and "callback_query" in update:
                    handled = handle_callback_query(update, owner_id, api, draft_book)
                else:
                    handled = handle_update(update, owner_id, api, reply, context, probe, drafts, draft_book)
                if handled:
                    sent += 1
            except (OSError, RuntimeError, KeyError, ValueError, TypeError, AttributeError):
                continue
    return sent


# Sampling for replies (row 4.4). The same 4-bit load as training (train_qlora.run, eval_likelihood).
# Setting C of the 2026-12-09 sampling A/B: repetition control removes loops, not length or craziness.
SAMPLE_TEMPERATURE = 0.7
SAMPLE_TOP_P = 0.9
SAMPLE_TOP_K = 40
SAMPLE_REPETITION_PENALTY = 1.1
SAMPLE_NO_REPEAT_NGRAM = 3
# A high cap: a reply ends when the model produces the chat-end token, never because of this number. A reply that
# reaches it is sent cut (the cap is a safety bound for the GPU, not a style setting).
MAX_NEW_TOKENS = 512
REPLY_WALL_SECONDS = 150  # a reply stops generating at this wall-clock time and sends what exists (nothing if empty)
TYPING_INTERVAL_SECONDS = 4
# The remote RoPE code builds a cos/sin table of config.max_position_embeddings (524288 for this base) in every
# layer at load time: minutes of CPU stall. Positions below the table size get identical values from a shorter
# table, so the bot loads with this size and keeps every prompt inside it (the oldest tokens are dropped first).
MAX_POSITIONS = 8192
CHAT_END = "<|im_end|>"  # the token that ends an assistant turn in this base's chat template
READY_TEXT = "clone ready: 4-bit Nanbeige + adapter, say something"  # fixed text: no corpus text, no token
_LEADING_EMPTY_THINK = re.compile(r"^\s*<think>\s*</think>\s*")
_LEADING_LABELS = re.compile(r"^\s*(?:P\d+\s*:\s*)+")  # "P1: " speaker labels the model sometimes copies into a reply


def clean_reply(answer: str, incoming: str) -> str:
    """Drop speaker labels and an echo of the incoming text from the front of a reply.

    The model sometimes opens its reply by repeating the label and the text it was given (operator #126). Only the
    leading copy is removed; the rest of the reply is kept. A reply that is nothing but the echo becomes empty, and
    an empty reply is not sent.
    """
    text = _LEADING_LABELS.sub("", answer, count=1)
    words = incoming.split()
    if words:
        echo = r"^\s*" + r"\s+".join(re.escape(w) for w in words) + r"(?:[\s.!?,;:\-]+|$)"
        text = re.sub(echo, "", text, count=1, flags=re.IGNORECASE)
    return text.strip()


def prompt_ids(tokenizer: Any, messages: list[dict[str, str]], room: int) -> list[int]:
    """The prompt token ids within `room` positions. Too long: the oldest whole turns go first, the wall (system
    turn) and the chat template head stay. Only when one turn alone is still too long is the head cut, as before."""
    def render(turns: list[dict[str, str]]) -> list[int]:
        prompt = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        return list(tokenizer.encode(prompt, add_special_tokens=False))

    kept = list(messages)
    ids = render(kept)
    while len(ids) > room and len(kept) > 1:
        drop = next((i for i, m in enumerate(kept) if m.get("role") != "system"), None)
        if drop is None:
            break
        del kept[drop]
        ids = render(kept)
    return ids[-room:]  # last resort: a single turn longer than the window loses its start


def load_model(base: Path, adapter: Path) -> tuple[Any, Any]:
    """Load the tokenizer, the 4-bit base on cuda and the adapter on top, as train_qlora.run does."""
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=False)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    config = AutoConfig.from_pretrained(base, trust_remote_code=True)
    config.max_position_embeddings = MAX_POSITIONS
    base_model = AutoModelForCausalLM.from_pretrained(base, config=config, trust_remote_code=True,
                                                      quantization_config=bnb, torch_dtype=torch.bfloat16,
                                                      device_map={"": 0}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base_model, adapter)
    model.eval()
    return tok, model


def _stop_ids(tokenizer: Any) -> list[int]:
    ids = {getattr(tokenizer, "eos_token_id", None)}
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if convert is not None:
        chat_end = convert(CHAT_END)
        if isinstance(chat_end, int) and chat_end != getattr(tokenizer, "unk_token_id", None):
            ids.add(chat_end)
    return sorted(i for i in ids if isinstance(i, int))


def make_reply(tokenizer: Any, model: Any, max_new_tokens: int = MAX_NEW_TOKENS) -> ReplyFn:
    """A sampling reply function for a loaded model (base plus adapter), using the KV cache via generate().

    Context per message is the chat so far. Only the reply's length and timing are logged, never its text.
    Generation runs without the KV cache for now (see load_model's note); it is correct, only slower.
    """
    import torch

    stop = _stop_ids(tokenizer)
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = stop[0]

    def reply(chat_id: int, messages: list[dict[str, str]]) -> str:  # noqa: ARG001 -- the context is per chat
        deadline = time.monotonic() + REPLY_WALL_SECONDS

        def out_of_time(input_ids: Any, scores: Any, **kwargs: Any) -> Any:  # noqa: ARG001
            return torch.full((input_ids.shape[0],), time.monotonic() > deadline, dtype=torch.bool,
                              device=input_ids.device)

        ids = prompt_ids(tokenizer, messages, MAX_POSITIONS - max_new_tokens)  # oldest whole turns go first
        device = next(model.parameters()).device
        x = torch.tensor([ids], dtype=torch.long, device=device)
        started = time.monotonic()
        with torch.no_grad():
            # use_cache=False: the base's remote code breaks on transformers 4.57's cache objects (open: KV cache).
            out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True,
                                 temperature=SAMPLE_TEMPERATURE, top_p=SAMPLE_TOP_P, top_k=SAMPLE_TOP_K,
                                 repetition_penalty=SAMPLE_REPETITION_PENALTY,
                                 no_repeat_ngram_size=SAMPLE_NO_REPEAT_NGRAM,
                                 max_new_tokens=max_new_tokens, eos_token_id=stop, pad_token_id=pad,
                                 use_cache=False, stopping_criteria=[out_of_time])
        new = [int(t) for t in out[0, x.shape[1]:].tolist()]
        ended = "cap"  # the turn did not end inside the budget unless a stop id is found
        for i, t in enumerate(new):
            if t in stop:
                new = new[:i]
                ended = "stop"
                break
        if ended == "cap" and time.monotonic() > deadline and len(new) < max_new_tokens:
            ended = "time"
        text = tokenizer.decode(new, skip_special_tokens=False)
        text = _LEADING_EMPTY_THINK.sub("", text).strip()
        took = time.monotonic() - started
        print(f"bot: reply of {len(new)} tokens, ended by {ended}, in {took:.2f} s", file=sys.stderr)
        return Reply(text, ended)

    return reply


def make_llama_reply(tokenizer: Any, server_url: str, max_new_tokens: int = MAX_NEW_TOKENS,
                     seed: int | None = None) -> ReplyFn:
    """A reply function that asks a llama.cpp server (base plus LoRA, row 4.3 serving) for the reply.

    The prompt is the same token ids make_reply feeds the model, so both paths see identical input. The server
    streams tokens; the reply ends at the chat end, at the server's cap, or at REPLY_WALL_SECONDS. Closing the
    connection stops the server's generation. Only the reply's length and timing are logged, never its text.
    Differences from make_reply: llama.cpp's repeat penalty looks at a window of recent tokens, and it has no
    no-repeat-ngram rule, so replies are not bit-identical to the transformers path.
    """
    url = server_url.rstrip("/") + "/completion"

    def reply(chat_id: int, messages: list[dict[str, str]]) -> str:  # noqa: ARG001 -- the context is per chat
        deadline = time.monotonic() + REPLY_WALL_SECONDS
        ids = prompt_ids(tokenizer, messages, MAX_POSITIONS - max_new_tokens)  # the same bound as make_reply
        body = {"prompt": ids, "stream": True, "n_predict": max_new_tokens, "cache_prompt": True,
                "temperature": SAMPLE_TEMPERATURE, "top_p": SAMPLE_TOP_P, "top_k": SAMPLE_TOP_K,
                "repeat_penalty": SAMPLE_REPETITION_PENALTY, "stop": [CHAT_END]}
        if seed is not None:  # the evaluator's fixed seed, so two eval runs compare; the bot passes none and samples
            body["seed"] = seed
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),  # noqa: S310 -- the server URL is the operator's own, given on the command line
                                     headers={"Content-Type": "application/json"}, method="POST")
        pieces: list[str] = []
        ended, predicted = "cap", None
        started = time.monotonic()
        # The socket timeout is the reply's remaining wall clock (at least a second), so a stalled server ends the reply too.
        with urllib.request.urlopen(req, timeout=max(1.0, deadline - time.monotonic())) as resp:  # noqa: S310
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[len("data:"):])
                pieces.append(str(event.get("content", "")))
                if event.get("stop"):
                    predicted = event.get("tokens_predicted")
                    # llama-server b12723+ reports stop_type: eos | word | limit (older builds sent stopped_eos/stopped_word).
                    ended = "stop" if event.get("stop_type") in ("eos", "word") else "cap"
                    break
                if time.monotonic() > deadline:
                    ended = "time"
                    break
        text = "".join(pieces)
        if CHAT_END in text:  # a server that returns the stop text itself
            text = text.split(CHAT_END, 1)[0]
            ended = "stop"
        text = _LEADING_EMPTY_THINK.sub("", text).strip()
        took = time.monotonic() - started
        n = predicted if isinstance(predicted, int) else len(pieces)
        print(f"bot: reply of {n} tokens, ended by {ended}, in {took:.2f} s (llama server)", file=sys.stderr)
        return Reply(text, ended)

    return reply


def summary_messages(prior: str, batch: list[dict[str, str]]) -> list[dict[str, str]]:
    """The prompt that asks the base model for the new conversation wall. The owner's turns are the other person's."""
    lines = [f"{'them' if m['role'] == 'user' else 'me'}: {m['content']}" for m in batch]
    ask = (f"Summarise the conversation above in at most {SUMMARY_WORDS} words, in the language the conversation "
           "is in. Keep facts, names of things, decisions, plans and open questions; drop greetings. "
           "Reply with the summary only.")
    body = "\n".join(lines) + "\n\n" + ask
    if prior:
        return [{"role": "system", "content": "Earlier summary: " + prior}, {"role": "user", "content": body}]
    return [{"role": "user", "content": body}]


def make_summarizer(tokenizer: Any, model: Any) -> SummarizeFn:
    """A summarize function on the loaded model with the adapter switched off (the base model writes the wall).

    It runs in the bot's own process: no second copy of the weights. Only the length of the summary is logged.
    """
    import torch

    stop = _stop_ids(tokenizer)
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = stop[0]

    def summarize(chat_id: int, prior: str, batch: list[dict[str, str]]) -> str:  # noqa: ARG001 -- one chat per call
        prompt = tokenizer.apply_chat_template(summary_messages(prior, batch), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        ids = ids[-(MAX_POSITIONS - SUMMARY_MAX_TOKENS):]
        device = next(model.parameters()).device
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad(), model.disable_adapter():
            out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                                 max_new_tokens=SUMMARY_MAX_TOKENS, eos_token_id=stop, pad_token_id=pad,
                                 use_cache=False)
        new = [int(t) for t in out[0, x.shape[1]:].tolist()]
        for i, t in enumerate(new):
            if t in stop:
                new = new[:i]
                break
        text = _LEADING_EMPTY_THINK.sub("", tokenizer.decode(new, skip_special_tokens=True)).strip()
        words = text.split()[:SUMMARY_WORDS]
        print(f"bot: conversation wall updated, {len(words)} words from {len(batch)} turns", file=sys.stderr)
        return " ".join(words)

    return summarize


def announce_ready(api: TelegramAPI, owner_id: int) -> bool:
    """Tell the owner the clone is loaded and about to poll. Fixed text; a failure logs its HTTP status or type only."""
    try:
        api.send_message(owner_id, READY_TEXT)
    except urllib.error.HTTPError as exc:
        print(f"bot: ready message not sent (HTTP {exc.code})", file=sys.stderr)
        return False
    except (OSError, RuntimeError) as exc:
        print(f"bot: ready message not sent ({type(exc).__name__})", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--token-file", type=Path, help="file holding the bot token (default: FT_HOME/bot/token)")
    p.add_argument("--owner-id", required=True, type=int)
    p.add_argument("--base", required=True, type=Path, help="directory with the base model and tokenizer")
    p.add_argument("--adapter", type=Path, help="adapter directory from a training run (transformers path)")
    p.add_argument("--llama-url", help="URL of a llama.cpp server with the adapter loaded; replies come from it")
    p.add_argument("--context-messages", type=int, default=DEFAULT_CONTEXT_MESSAGES)
    p.add_argument("--state-dir", type=Path, help="where the conversation state is saved (default FT_HOME/bot/state)")
    p.add_argument("--no-ready-message", action="store_true", help="do not tell the owner the clone is ready")
    p.add_argument("--api-root", default=API_ROOT, help="Telegram API root (a fake server in the smoke run)")
    p.add_argument("--probe-prompts", type=Path, help="synthetic prompt pool JSON; enables /probe and /skip (row 3.8)")
    p.add_argument("--probe-dir", type=Path, help="where probe records are saved (default FT_HOME/probe)")
    p.add_argument("--drafts-dir", type=Path, help="where the drafts allowlist is saved (default FT_HOME/drafts)")
    a = p.parse_args(argv)
    token_file = a.token_file or Path(os.environ.get("FT_HOME", "~/finest-tunes-private")).expanduser() / "bot" / "token"
    token = os.environ.get("FT_BOT_TOKEN", "").strip()
    if not token and token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
    if not token:
        p.error(f"no token: set FT_BOT_TOKEN or put it in {token_file} (mode 600)")
    if not a.llama_url and a.adapter is None:
        p.error("--adapter is required unless --llama-url is given")
    summarize = None  # the llama.cpp path keeps the last turns only: its server has no adapter-off switch here
    if a.llama_url:
        # The llama.cpp path: the tokenizer comes from the base directory, the weights live in the server.
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True, use_fast=False)
        reply = make_llama_reply(tok, a.llama_url)
    else:
        import torch

        tok, model = load_model(a.base, a.adapter)
        reply = make_reply(tok, model)
        summarize = make_summarizer(tok, model)
    # One warm-up generation on a fixed prompt, before the owner is told the clone is ready. A failure here stops
    # the bot before it polls, so a broken model never answers anyone.
    reply(0, [{"role": "user", "content": "hi"}])
    if not a.llama_url:
        mib = 1024 * 1024
        alloc, reserved = torch.cuda.max_memory_allocated() // mib, torch.cuda.max_memory_reserved() // mib
        print(f"bot: warm-up done, peak GPU MiB allocated {alloc}, reserved {reserved}", file=sys.stderr)
    else:
        print("bot: warm-up done, replies come from the llama server", file=sys.stderr)
    api = TelegramAPI(token, api_root=a.api_root)
    if not a.no_ready_message:
        announce_ready(api, a.owner_id)
    state_dir = a.state_dir or Path(os.environ.get("FT_HOME", "~/finest-tunes-private")).expanduser() / "bot" / "state"
    context = ChatContext(a.context_messages, summarize=summarize, state_dir=state_dir)
    probe = None
    if a.probe_prompts is not None:
        prompts = json.loads(a.probe_prompts.read_text(encoding="utf-8"))
        if not isinstance(prompts, list):
            p.error("--probe-prompts must hold a JSON list of prompt strings")
        probe_dir = a.probe_dir or Path(os.environ.get("FT_HOME", "~/finest-tunes-private")).expanduser() / "probe"
        probe = ProbeSession(prompts, state_dir=probe_dir)
    drafts_dir = a.drafts_dir or Path(os.environ.get("FT_HOME", "~/finest-tunes-private")).expanduser() / "drafts"
    drafts = DraftAllowlist(state_dir=drafts_dir)
    draft_book = DraftBook()
    run_polling(api, a.owner_id, reply, context=context, probe=probe, drafts=drafts, draft_book=draft_book)
    return 0


if __name__ == "__main__":
    sys.exit(main())
