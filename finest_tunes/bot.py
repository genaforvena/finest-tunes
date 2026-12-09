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
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

API_ROOT = "https://api.telegram.org"


class TelegramAPI:
    def __init__(self, token: str, api_root: str = API_ROOT, timeout: float = 60.0):
        self._base = f"{api_root}/bot{token}"
        self._timeout = timeout

    def _call(self, method: str, params: dict[str, Any]) -> Any:
        data = urllib.parse.urlencode(params).encode("utf-8")
        url = f"{self._base}/{method}"  # the API root is a fixed https address, never user input
        with urllib.request.urlopen(url, data=data, timeout=self._timeout) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
        if not body.get("ok"):
            raise RuntimeError(f"telegram {method} failed")  # the description may echo request data: not included
        return body["result"]

    def get_updates(self, offset: int, poll_seconds: int = 25) -> list[dict[str, Any]]:
        return self._call("getUpdates", {"offset": offset, "timeout": poll_seconds})

    def send_message(self, chat_id: int, text: str) -> None:
        self._call("sendMessage", {"chat_id": chat_id, "text": text})


ReplyFn = Callable[[int, str], str]


def handle_update(update: dict[str, Any], owner_id: int, api: TelegramAPI, reply: ReplyFn) -> bool:
    """Answer one update if it is a text message from the owner. Returns True when a reply was sent."""
    message = update.get("message") or {}
    sender = (message.get("from") or {}).get("id")
    text = message.get("text")
    if sender != owner_id or not isinstance(text, str) or not text.strip():
        return False
    chat_id = message["chat"]["id"]
    answer = reply(chat_id, text)
    if not answer.strip():
        return False
    api.send_message(chat_id, answer)
    return True


def run_polling(api: TelegramAPI, owner_id: int, reply: ReplyFn, *, max_rounds: int | None = None) -> int:
    """Poll for updates and answer the owner. Returns the number of replies sent. A failed round is retried."""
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
            offset = max(offset, int(update["update_id"]) + 1)
            try:
                if handle_update(update, owner_id, api, reply):
                    sent += 1
            except (OSError, RuntimeError):
                continue
    return sent


def make_reply(tokenizer: Any, model: Any, max_new_tokens: int = 64) -> ReplyFn:
    """A reply function for a loaded model (base plus adapter). Context per message is the single incoming text."""
    import torch

    def reply(chat_id: int, text: str) -> str:  # noqa: ARG001 -- one context per message for now
        messages = [{"role": "user", "content": text}]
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
    p.add_argument("--token-file", required=True, type=Path)
    p.add_argument("--owner-id", required=True, type=int)
    p.add_argument("--base", required=True, type=Path, help="directory with the base model and tokenizer")
    p.add_argument("--adapter", required=True, type=Path, help="adapter directory from a training run")
    a = p.parse_args(argv)
    token = a.token_file.read_text(encoding="utf-8").strip()
    # Heavy imports only on the real path, so the tests and the gate do not need torch.
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.base)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.base), a.adapter)
    run_polling(TelegramAPI(token), a.owner_id, make_reply(tok, model))
    return 0


if __name__ == "__main__":
    sys.exit(main())
