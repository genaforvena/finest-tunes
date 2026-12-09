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
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from collections import deque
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

    def send_message(self, chat_id: int, text: str) -> None:
        self._call("sendMessage", {"chat_id": chat_id, "text": text})


RESET_COMMAND = "/reset"
DEFAULT_CONTEXT_MESSAGES = 16  # the last messages of a chat that the reply sees, owner and bot turns alike

# A reply function gets the chat id and the messages so far (role/content dicts, the newest last) and returns text.
ReplyFn = Callable[[int, list[dict[str, str]]], str]


class ChatContext:
    """A bounded history per chat. Old turns fall out; `/reset` clears one chat only."""

    def __init__(self, max_messages: int = DEFAULT_CONTEXT_MESSAGES):
        self._max = max_messages
        self._chats: dict[int, deque[dict[str, str]]] = {}

    def messages(self, chat_id: int) -> list[dict[str, str]]:
        return list(self._chats.get(chat_id, ()))

    def add(self, chat_id: int, role: str, text: str) -> None:
        self._chats.setdefault(chat_id, deque(maxlen=self._max)).append({"role": role, "content": text})

    def reset(self, chat_id: int) -> None:
        self._chats.pop(chat_id, None)


def handle_update(update: dict[str, Any], owner_id: int, api: TelegramAPI, reply: ReplyFn,
                  context: ChatContext | None = None) -> bool:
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
    if text.strip() == RESET_COMMAND:
        context.reset(chat_id)
        api.send_message(chat_id, "context cleared")
        return True
    incoming = speaker_content(PRIVATE_PEER_LABEL, text)  # rendered as training renders the other party's turns
    prompt = context.messages(chat_id) + [{"role": "user", "content": incoming}]
    try:
        answer = reply(chat_id, prompt)
    except Exception as exc:  # the bot keeps running; the failure is reported by type only
        print(f"bot: generation failed ({type(exc).__name__})", file=sys.stderr)
        return False
    if not answer.strip():
        return False
    context.add(chat_id, "user", incoming)
    context.add(chat_id, "assistant", answer)
    api.send_message(chat_id, answer)
    return True


def run_polling(api: TelegramAPI, owner_id: int, reply: ReplyFn, *, max_rounds: int | None = None,
                context: ChatContext | None = None) -> int:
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
                if handle_update(update, owner_id, api, reply, context):
                    sent += 1
            except (OSError, RuntimeError, KeyError, ValueError, TypeError, AttributeError):
                continue
    return sent


def make_reply(tokenizer: Any, model: Any, max_new_tokens: int = 64) -> ReplyFn:
    """A reply function for a loaded model (base plus adapter). Context per message is the single incoming text."""
    import torch

    def reply(chat_id: int, messages: list[dict[str, str]]) -> str:  # noqa: ARG001 -- the context is per chat
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        out: list[int] = []
        model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(input_ids=torch.tensor([ids + out], dtype=torch.long)).logits[0, -1]
                nxt = int(torch.argmax(logits))
                if nxt == getattr(tokenizer, "eos_token_id", None):
                    break
                out.append(nxt)
        return tokenizer.decode(out)

    return reply


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--token-file", type=Path, help="file holding the bot token (default: FT_HOME/bot-token)")
    p.add_argument("--owner-id", required=True, type=int)
    p.add_argument("--base", required=True, type=Path, help="directory with the base model and tokenizer")
    p.add_argument("--adapter", required=True, type=Path, help="adapter directory from a training run")
    p.add_argument("--context-messages", type=int, default=DEFAULT_CONTEXT_MESSAGES)
    a = p.parse_args(argv)
    token_file = a.token_file or Path(os.environ.get("FT_HOME", "~/finest-tunes-private")).expanduser() / "bot-token"
    token = os.environ.get("FT_BOT_TOKEN", "").strip()
    if not token and token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
    if not token:
        p.error(f"no token: set FT_BOT_TOKEN or put it in {token_file.name} under FT_HOME")
    # Heavy imports only on the real path, so the tests and the gate do not need torch.
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.base)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.base), a.adapter)
    run_polling(TelegramAPI(token), a.owner_id, make_reply(tok, model),
                context=ChatContext(a.context_messages))
    return 0


if __name__ == "__main__":
    sys.exit(main())
