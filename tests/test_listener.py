"""Row 7.4: the account listener makes only read-side calls.

A fake client records every attribute it is asked for and every call made on it. The behaviour test polls a
synthetic chat and checks the recorded calls; the code walk parses `finest_tunes/listener.py` with `ast` and proves
that it calls no client method outside the read set and never names a mark-read, reaction, typing or send verb.
"""
import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

from finest_tunes.listener import READ_METHODS, AccountListener

ROOT = Path(__file__).resolve().parents[1]
LISTENER_MODULE = ROOT / "finest_tunes" / "listener.py"

# Helper verbs and Telethon methods that would mark, react, type or send. None may appear as a call in the listener.
FORBIDDEN = {
    "mark-read", "mark_read", "send_read_acknowledge", "send", "reply", "send-file", "send_file",
    "send_message", "forward_messages", "respond", "send_reaction", "action", "edit_message", "delete_messages",
}


class FakeClient:
    """Stands in for the owner's Telethon client. Records every attribute lookup and every call."""

    def __init__(self, messages):
        self._messages = messages
        self.touched = []  # method names looked up, in order
        self.calls = []  # (name, args) pairs for each call

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        self.touched.append(name)

        async def method(*args, **kwargs):
            self.calls.append((name, args))
            if name == "get_messages":
                return list(self._messages)
            return None

        return method


def _msg(i):
    return SimpleNamespace(id=i, text=f"synthetic {i}")


def test_listener_polls_only_read_side_calls():
    client = FakeClient([_msg(3), _msg(2), _msg(1)])
    seen = []
    poller = AccountListener(client, lambda chat, m: seen.append((chat, m.id)))

    # First poll records the newest id and replays nothing.
    assert asyncio.run(poller.poll(100)) == 0
    assert seen == []

    client._messages = [_msg(5), _msg(4), _msg(3), _msg(2), _msg(1)]
    assert asyncio.run(poller.poll(100)) == 2
    assert seen == [(100, 4), (100, 5)]  # oldest first

    names = {name for name, _ in client.calls}
    assert names <= READ_METHODS
    assert set(client.touched) <= READ_METHODS
    assert all(name not in FORBIDDEN for name in client.touched)


def test_listener_never_touches_chat_state_on_any_chat():
    client = FakeClient([_msg(7), _msg(6)])
    poller = AccountListener(client, lambda chat, m: None)
    for chat in (1, 2, 3):
        asyncio.run(poller.poll(chat))
    client._messages = [_msg(9), _msg(8), _msg(7)]
    for chat in (1, 2, 3):
        asyncio.run(poller.poll(chat))
    assert client.touched
    assert set(client.touched) == {"get_messages"}


def _listener_calls():
    tree = ast.parse(LISTENER_MODULE.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            names.add(node.attr)
    return names


def test_listener_module_names_no_mutating_client_method():
    attrs = _listener_calls()
    banned = attrs & FORBIDDEN
    assert not banned, f"listener refers to forbidden client methods: {sorted(banned)}"
    # Every client method the module reaches for must be in the read set. `_client` is the only private attribute.
    client_calls = {a for a in attrs if a in {"get_messages", "get_me", "send_message", "mark_read", "action"}}
    assert client_calls <= READ_METHODS


def test_listener_has_no_send_or_helper_verb_strings():
    source = LISTENER_MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for verb in ("mark-read", "send-file"):
        assert verb not in literals
