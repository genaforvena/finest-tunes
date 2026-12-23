"""Row 7.3: exactly one function sends from the owner's account, and only when the chat is enabled and disclosed.

The behaviour tests use a fake account client that records every send, and fake gates. The code walk parses every
tracked Python file with `ast` and proves that no other path reaches a send method on the account, that the bot's
Bot API calls are the only other sends in the repository, that both gates are checked before the send in the
function, and that no timeout, auto-enable or per-reply approval exists in the account code.
"""
import ast
import asyncio
import re
import subprocess
from pathlib import Path

import pytest

from finest_tunes import account, bot
from finest_tunes.account import SendRefused, deliver_disclosure, send_from_owner_account
from finest_tunes.disclosure import DisclosureRecord, enable_chat

ROOT = Path(__file__).resolve().parents[1]
SEND_VERBS = {"send_message", "send_file", "forward_messages", "respond", "reply"}
ACCOUNT_MODULE = "finest_tunes/account.py"
ACCOUNT_FUNCTION = "send_from_owner_account"
BOT_MODULE = "finest_tunes/bot.py"


class FakeAccount:
    """Stands in for the owner's Telethon client: records every send, nothing else."""

    def __init__(self):
        self.sent = []  # (chat_id, text) pairs

    async def send_message(self, chat_id, text):
        self.sent.append((chat_id, text))


class FakeGate:
    """Enabled and disclosed are sets of chat ids, set by the test."""

    def __init__(self, enabled=(), disclosed=(), silenced=()):
        self._enabled = set(enabled)
        self._disclosed = set(disclosed)
        self._silenced = set(silenced)

    def enabled(self, chat_id):
        return chat_id in self._enabled

    def disclosed(self, chat_id):
        return chat_id in self._disclosed

    def silenced(self, chat_id):
        return chat_id in self._silenced


def run(coro):
    return asyncio.run(coro)


# --- behaviour ---------------------------------------------------------------------------------------------------


def test_enabled_and_disclosed_chat_gets_exactly_one_send():
    client = FakeAccount()
    run(send_from_owner_account(client, FakeGate(enabled={77}, disclosed={77}), 77, "synthetic reply"))
    assert client.sent == [(77, "synthetic reply")]


def test_not_enabled_chat_is_refused_even_with_a_disclosure():
    client = FakeAccount()
    with pytest.raises(SendRefused):
        run(send_from_owner_account(client, FakeGate(disclosed={77}), 77, "synthetic reply"))
    assert client.sent == []


def test_enabled_chat_without_a_disclosure_is_refused():
    client = FakeAccount()
    with pytest.raises(SendRefused):
        run(send_from_owner_account(client, FakeGate(enabled={77}), 77, "synthetic reply"))
    assert client.sent == []


def test_neither_gate_open_sends_nothing():
    client = FakeAccount()
    with pytest.raises(SendRefused):
        run(send_from_owner_account(client, FakeGate(), 77, "synthetic reply"))
    assert client.sent == []


def test_gates_are_read_on_every_call_so_a_closed_gate_stops_sends():
    client = FakeAccount()
    gate = FakeGate(enabled={77}, disclosed={77})
    run(send_from_owner_account(client, gate, 77, "first"))
    gate._enabled.discard(77)  # the owner turns the chat off, or /clone off
    with pytest.raises(SendRefused):
        run(send_from_owner_account(client, gate, 77, "second"))
    assert client.sent == [(77, "first")]


def test_gate_for_one_chat_does_not_open_another():
    client = FakeAccount()
    gate = FakeGate(enabled={77}, disclosed={77})
    with pytest.raises(SendRefused):
        run(send_from_owner_account(client, gate, 78, "other chat"))
    assert client.sent == []


def test_empty_text_is_refused_even_when_both_gates_are_open():
    client = FakeAccount()
    with pytest.raises(ValueError):
        run(send_from_owner_account(client, FakeGate(enabled={77}, disclosed={77}), 77, "   "))
    assert client.sent == []


def test_silenced_chat_is_refused_even_when_enabled_and_disclosed():
    client = FakeAccount()
    gate = FakeGate(enabled={77}, disclosed={77}, silenced={77})
    with pytest.raises(SendRefused):
        run(send_from_owner_account(client, gate, 77, "synthetic reply"))
    assert client.sent == []

def test_a_plain_message_id_from_the_client_still_confirms_the_disclosure():
    # Telethon returns a Message, but the account code accepts a bare id too (`getattr(sent, "id", sent)`).
    class IdOnlyAccount:
        async def send_message(self, chat_id, text):
            return 41

    record = DisclosureRecord()
    gate = FakeGate(enabled={77})
    assert run(deliver_disclosure(IdOnlyAccount(), gate, record, enable_chat(77, "en"))) is True
    assert record.disclosed(77)


def test_real_allowlist_from_row_7_1_is_the_enabled_gate():
    # The owner's allowlist (bot.DraftAllowlist, in memory here) is the enabled half of the gate.
    allowlist = bot.DraftAllowlist()
    allowlist.add(77)
    client = FakeAccount()
    disclosed = FakeGate(disclosed={77, 78})

    class Combined:
        def enabled(self, chat_id):
            return chat_id in allowlist

        def disclosed(self, chat_id):
            return disclosed.disclosed(chat_id)

        def silenced(self, chat_id):
            return False

    run(send_from_owner_account(client, Combined(), 77, "enabled and disclosed"))
    with pytest.raises(SendRefused):
        run(send_from_owner_account(client, Combined(), 78, "disclosed but not enabled"))
    assert client.sent == [(77, "enabled and disclosed")]


# --- code walk ---------------------------------------------------------------------------------------------------


def tracked_python_files():
    """Production code only: tests drive fakes and are not walked."""
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.py"], capture_output=True, text=True, check=True)
    return sorted(ROOT / line for line in out.stdout.splitlines() if line and not line.startswith("tests/"))


def rel(path):
    return path.relative_to(ROOT).as_posix()


def enclosing_functions(tree):
    """Map each node to the name of its innermost enclosing function (or '<module>')."""
    owner = {}

    def visit(node, name):
        for child in ast.iter_child_nodes(node):
            child_name = name
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                child_name = child.name
            owner[child] = child_name
            visit(child, child_name)

    visit(tree, "<module>")
    return owner


def receiver_name(attr_node):
    value = attr_node.value
    if isinstance(value, ast.Name):
        return value.id
    if isinstance(value, ast.Attribute):
        return value.attr
    return None


def send_sites():
    """Every attribute access to a send verb in tracked code: (file, function, receiver, verb, lineno)."""
    sites = []
    for path in tracked_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        owner = enclosing_functions(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in SEND_VERBS:
                sites.append((rel(path), owner.get(node, "<module>"), receiver_name(node), node.attr, node.lineno))
    return sites


def test_one_account_send_site_and_it_is_the_gated_function():
    account_sites = [s for s in send_sites() if s[2] == "client"]
    assert account_sites == [(ACCOUNT_MODULE, ACCOUNT_FUNCTION, "client", "send_message", account_sites[0][4])]


def test_both_gates_are_checked_before_the_send_in_the_function():
    tree = ast.parse((ROOT / ACCOUNT_MODULE).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == ACCOUNT_FUNCTION)
    gate_lines = sorted(
        n.lineno
        for n in ast.walk(fn)
        if isinstance(n, ast.Attribute) and n.attr in {"enabled", "disclosed", "silenced"}
    )
    send_line = next(
        n.lineno for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr == "send_message"
    )
    assert len(gate_lines) == 3, "the function must consult exactly the enabled, disclosed and silenced gates"
    assert all(line < send_line for line in gate_lines)
    # The send is the last statement: nothing can run between the gates and the send.
    last = fn.body[-1]
    assert isinstance(last, (ast.Expr, ast.Return)) and isinstance(last.value, ast.Await)  # row 7.2 returns the message


def test_no_other_file_reaches_a_send_verb():
    # Only the Bot API transport in bot.py sends (to the clone bot's own chats), and only through `api`/`self`.
    for file, function, receiver, verb, line in send_sites():
        if file == ACCOUNT_MODULE:
            assert function == ACCOUNT_FUNCTION, f"{file}:{line} sends from the account outside {ACCOUNT_FUNCTION}"
        elif file == BOT_MODULE:
            assert receiver in {"api", "self"}, f"{file}:{line} {verb} on {receiver!r}, not the Bot API transport"
        else:
            pytest.fail(f"{file}:{line} calls {verb} outside the account function and the bot transport")


def test_no_dynamic_lookup_of_send_verbs():
    # getattr(client, "send_message") would hide a send from the attribute walk above.
    for path in tracked_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"getattr", "setattr"}:
                for arg in node.args[1:2]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        assert arg.value not in SEND_VERBS, f"{rel(path)}:{node.lineno} looks up {arg.value}"


def test_only_the_account_function_calls_a_send_verb_inside_the_account_module():
    tree = ast.parse((ROOT / ACCOUNT_MODULE).read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    send_calls = [c for c in calls if isinstance(c.func, ast.Attribute) and c.func.attr in SEND_VERBS]
    assert len(send_calls) == 1


def test_no_timeout_auto_enable_or_per_reply_approval_in_the_account_code():
    """No identifier in the account module, and none in the DraftBook class, may name a timeout or auto send."""
    pattern = re.compile(r"auto|timeout|wait_for|schedule|later|batch|approv", re.IGNORECASE)
    tree = ast.parse((ROOT / ACCOUNT_MODULE).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.keyword) and node.arg:
            names.add(node.arg)
    assert [n for n in names if pattern.search(n)] == []


def test_account_send_is_not_referenced_outside_the_account_module():
    # Row 7.7 wires the listener; until the owner approves it, only the account module and tests name the send.
    # Docstrings may mention it; this walks identifiers and imports, not prose.
    for path in tracked_python_files():
        if rel(path) == ACCOUNT_MODULE:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Name):
                names.append(node.id)
            elif isinstance(node, ast.Attribute):
                names.append(node.attr)
            elif isinstance(node, ast.alias):
                names.append(node.name)
            assert ACCOUNT_FUNCTION not in names, f"{rel(path)}:{getattr(node, 'lineno', '?')} references the account send"
    assert account.send_from_owner_account is send_from_owner_account
