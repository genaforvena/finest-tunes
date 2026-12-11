"""Row 7.2: the clone replies on its own, only in an enabled chat with a disclosure on record, over HTTP.

A fake Telegram server runs on 127.0.0.1 and records every POST it receives. The test client below is the only
sender and it lives in this test file, not in production code. The read side is a fake listener client with
synthetic messages. Every case checks the server's log: a closed gate must leave the log empty.
"""
import asyncio
import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from finest_tunes import bot
from finest_tunes.account import SendRefused, deliver_disclosure, send_from_owner_account
from finest_tunes.disclosure import DISCLOSURE_TEXTS, DisclosureNotice, DisclosureRecord, enable_chat
from finest_tunes.listener import AccountListener
from finest_tunes.reply_loop import OwnerGate, ReplyLoop
from finest_tunes.silence import Silence


class FakeTelegramServer:
    """Answers sendMessage with a fresh message id, or with no id when `mute` is set. Logs every request."""

    def __init__(self):
        self.log = []  # (chat_id, text) per POST
        self.mute = False
        self.on_send = None  # called with (chat_id, text, message_id) after each POST, to echo it back as a read
        self._next_id = 9000
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.log.append((body["chat_id"], body["text"]))
                outer._next_id += 1
                result = {} if outer.mute else {"message_id": outer._next_id}
                if outer.on_send and not outer.mute:
                    outer.on_send(body["chat_id"], body["text"], outer._next_id)
                data = json.dumps({"ok": True, "result": result}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):  # keep test output quiet
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()


class HttpAccountClient:
    """Test-side stand-in for the owner's account client: `send_message` POSTs to the fake server on 127.0.0.1."""

    def __init__(self, port):
        self._port = port

    async def send_message(self, chat_id, text):
        def post():
            conn = http.client.HTTPConnection("127.0.0.1", self._port, timeout=5)
            data = json.dumps({"chat_id": chat_id, "text": text})
            conn.request("POST", "/sendMessage", body=data, headers={"Content-Type": "application/json"})
            body = json.loads(conn.getresponse().read())
            conn.close()
            return SimpleNamespace(id=body["result"].get("message_id"))
        return await asyncio.to_thread(post)


class FakeReadClient:
    """Read-side only: the listener's `get_messages`. Messages are fed by the test."""

    def __init__(self):
        self.messages = []
        self.next_id = 1

    async def get_messages(self, chat_id, limit=20):
        return [m for m in self.messages if m.chat_id == chat_id][-limit:]


def msg(chat_id, mid, text):
    return SimpleNamespace(chat_id=chat_id, id=mid, text=text, out=False)


def run(coro):
    return asyncio.run(coro)


def build(tmp_path, port, enabled=(), make_reply=None):
    allowlist = bot.DraftAllowlist()
    for chat in enabled:
        allowlist.add(chat)
    record = DisclosureRecord(tmp_path)
    silence = Silence()
    gate = OwnerGate(allowlist, record, silence)
    client = HttpAccountClient(port)
    loop = ReplyLoop(client, gate, silence, make_reply or (lambda c, t: f"synthetic reply to {t}"))
    return SimpleNamespace(allowlist=allowlist, record=record, silence=silence, gate=gate, client=client, loop=loop)


def incoming(env, read, chat_id, texts):
    """Feed synthetic messages through the real listener into the reply loop, then drain them."""
    listener = AccountListener(read, env.loop.on_message)
    async def go():
        if not read.messages:  # a history message, so the first poll has an id to record
            read.messages.append(msg(chat_id, 1, "history"))
        await listener.poll(chat_id)  # first poll only records the newest id, so history is not replayed
        for text in texts:
            read.next_id += 1
            read.messages.append(msg(chat_id, read.next_id, text))
        await listener.poll(chat_id)
        return await env.loop.drain()
    return run(go())


def test_disclosure_is_delivered_recorded_and_then_the_clone_replies(tmp_path):
    with FakeTelegramServer() as server:
        env = build(tmp_path, server.port, enabled={77})
        notice = enable_chat(77, "en")
        assert run(deliver_disclosure(env.client, env.gate, env.record, notice)) is True
        assert server.log == [(77, DISCLOSURE_TEXTS["en"])]
        assert env.record.disclosed(77) and env.record.list() == [77]
        assert incoming(env, FakeReadClient(), 77, ["hello"]) == 1
        assert server.log[-1] == (77, "synthetic reply to hello")


def test_message_from_an_unenabled_chat_with_a_disclosure_is_not_answered(tmp_path):
    with FakeTelegramServer() as server:
        env = build(tmp_path, server.port, enabled={77})
        with pytest.raises(SendRefused):
            run(deliver_disclosure(env.client, env.gate, env.record, enable_chat(78, "en")))  # 78 is not enabled
        assert server.log == [] and not env.record.disclosed(78)
        assert incoming(env, FakeReadClient(), 78, ["hello"]) == 0
        assert server.log == []


def test_enabled_chat_with_no_disclosure_on_record_gets_no_reply(tmp_path):
    with FakeTelegramServer() as server:
        env = build(tmp_path, server.port, enabled={77})
        ran = []
        assert incoming(env, FakeReadClient(), 77, ["hello"]) == 0
        assert server.log == []
        assert env.record.list() == []
        assert not ran


def test_unconfirmed_disclosure_delivery_keeps_the_gate_shut(tmp_path):
    with FakeTelegramServer() as server:
        server.mute = True  # the server returns no message id
        env = build(tmp_path, server.port, enabled={77})
        assert run(deliver_disclosure(env.client, env.gate, env.record, enable_chat(77, "en"))) is False
        assert server.log == [(77, DISCLOSURE_TEXTS["en"])]  # it was sent, but not confirmed
        assert not env.record.disclosed(77)
        assert incoming(env, FakeReadClient(), 77, ["hello"]) == 0
        assert len(server.log) == 1


def test_a_disclosure_notice_covers_only_its_chat_and_its_text(tmp_path):
    with FakeTelegramServer() as server:
        env = build(tmp_path, server.port, enabled={77, 78})
        notice = enable_chat(77, "en")
        assert not notice.covers(78, DISCLOSURE_TEXTS["en"])
        assert not notice.covers(77, "other text")
        with pytest.raises(SendRefused):
            run(send_from_owner_account(env.client, env.gate, 78, DISCLOSURE_TEXTS["en"], notice=notice))
        with pytest.raises(SendRefused):
            run(send_from_owner_account(env.client, env.gate, 77, "other text", notice=notice))
        assert server.log == []


def test_a_notice_cannot_be_built_outside_the_enable_command():
    with pytest.raises(PermissionError):
        DisclosureNotice(object(), 77, "en")


def test_disclosure_text_is_constant_per_language():
    assert enable_chat(77, "ru").text == DISCLOSURE_TEXTS["ru"]
    assert enable_chat(77, "en").text == DISCLOSURE_TEXTS["en"]
    with pytest.raises(ValueError):
        enable_chat(77, "de")


def test_a_contact_stop_word_is_never_answered(tmp_path):
    with FakeTelegramServer() as server:
        env = build(tmp_path, server.port, enabled={77})
        run(deliver_disclosure(env.client, env.gate, env.record, enable_chat(77, "ru")))
        read = FakeReadClient()
        assert incoming(env, read, 77, ["стоп"]) == 0
        assert incoming(env, read, 77, ["are you there?"]) == 0  # silenced for good
        assert server.log == [(77, DISCLOSURE_TEXTS["ru"])]


def test_the_owners_own_messages_are_never_answered_even_when_echoed_back(tmp_path):
    """The disclosure and each clone reply come back from the listener as out=True messages. They must not be answered."""
    with FakeTelegramServer() as server:
        env = build(tmp_path, server.port, enabled={77})
        read = FakeReadClient()

        def echo(chat_id, text, message_id):
            read.messages.append(SimpleNamespace(chat_id=chat_id, id=message_id, text=text, out=True))

        server.on_send = echo
        listener = AccountListener(read, env.loop.on_message)

        async def go():
            read.messages.append(msg(77, 1, "history"))
            await listener.poll(77)
            assert await deliver_disclosure(env.client, env.gate, env.record, enable_chat(77, "en")) is True
            await listener.poll(77)  # the disclosure comes back as the owner's own message
            assert await env.loop.drain() == 0
            read.messages.append(msg(77, 20000, "hello"))
            await listener.poll(77)
            assert await env.loop.drain() == 1  # one reply to the contact
            await listener.poll(77)  # the clone's reply comes back as the owner's own message
            assert await env.loop.drain() == 0
            await listener.poll(77)
            assert await env.loop.drain() == 0

        run(go())
        assert server.log == [(77, DISCLOSURE_TEXTS["en"]), (77, "synthetic reply to hello")]
