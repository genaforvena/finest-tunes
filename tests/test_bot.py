"""Row 4.1: the bot answers the owner through base plus adapter, and nobody else gets anything.

A fake Telegram API server on localhost serves queued updates and records every sendMessage. The reply function is
a stand-in, so these tests need no model. The torch test at the end runs the real reply path on a tiny model.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from finest_tunes import bot

TOKEN = "123:synthetic-token"  # noqa: S105 -- a made-up token for the fake server
OWNER = 1000
OTHER = 2000


class FakeTelegram:
    def __init__(self, updates):
        self.pending = list(updates)
        self.sent = []  # (chat_id, text) pairs
        self.calls = []  # method names seen, in order
        self.offsets = []  # the offset sent with each getUpdates
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the test output free of request data
                pass

            def _reply(self, payload):
                body = json.dumps({"ok": True, "result": payload}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                params = {k: v[0] for k, v in parse_qs(self.rfile.read(length).decode("utf-8")).items()}
                method = urlparse(self.path).path.rsplit("/", 1)[-1]
                fake.calls.append(method)
                if method == "getUpdates":
                    fake.offsets.append(int(params["offset"]))
                    result, fake.pending = fake.pending, []
                    self._reply(result)
                elif method == "sendMessage":
                    fake.sent.append((int(params["chat_id"]), params["text"]))
                    self._reply({"message_id": 1})
                else:
                    self.send_response(404)
                    self.end_headers()

            do_GET = do_POST

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.root = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def update(update_id, sender, text, chat=None):
    return {"update_id": update_id,
            "message": {"message_id": update_id, "from": {"id": sender}, "chat": {"id": chat or sender},
                        "text": text}}


def stand_in(chat_id, text):
    return f"answer to {len(text)} characters"


def test_the_owner_gets_a_reply_through_the_reply_function():
    with FakeTelegram([update(1, OWNER, "are you coming tonight")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert sent == 1
    assert fake.sent == [(OWNER, "answer to 22 characters")]  # the text is 22 characters long


def test_other_accounts_get_nothing_at_all():
    with FakeTelegram([update(1, OTHER, "hello there"), update(2, OTHER, "/start")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert sent == 0
    assert fake.sent == []


def test_non_text_updates_from_the_owner_are_ignored():
    sticker = {"update_id": 3, "message": {"from": {"id": OWNER}, "chat": {"id": OWNER}, "sticker": {}}}
    with FakeTelegram([sticker]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.run_polling(api, OWNER, stand_in, max_rounds=2) == 0
    assert fake.sent == []


def test_a_group_message_from_the_owner_is_answered_in_that_chat():
    group = -5000
    with FakeTelegram([update(4, OWNER, "ok", chat=group)]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert fake.sent == [(group, "answer to 2 characters")]


def test_an_empty_answer_is_not_sent():
    with FakeTelegram([update(5, OWNER, "hi")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.run_polling(api, OWNER, lambda c, t: "  ", max_rounds=2) == 0
    assert fake.sent == []


def test_the_bot_polls_with_the_next_offset_after_an_update():
    with FakeTelegram([update(7, OWNER, "a")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert fake.offsets == [0, 8]  # the second poll asks for updates after update 7


def test_the_token_is_not_in_the_bot_module_source_or_logs():
    source = open(bot.__file__, encoding="utf-8").read()
    assert "print(" not in source.split("def main")[0]  # the request path never prints
    assert TOKEN not in source


def test_the_real_reply_path_runs_base_plus_adapter_on_a_tiny_model(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from finest_tunes import train

    class Chars:
        eos_token_id = 0

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
            return "".join(m["content"] for m in messages) + "|"

        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 60 + 1 for c in text]

        def decode(self, ids):
            return "".join(chr(97 + i % 26) for i in ids)

    model = train.tiny_model(64, seed=1)
    reply = bot.make_reply(Chars(), model, max_new_tokens=5)
    answer = reply(OWNER, "hello")
    assert isinstance(answer, str) and len(answer) <= 5
