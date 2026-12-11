"""Row 7.3: exactly one function sends from the owner's account, and only on the owner's approval.

The behaviour tests use a fake account client that records every send. The code walk parses every tracked Python
file with `ast` and proves that no other path reaches a send method on the account, that the bot's Bot API calls
are the only other sends in the repository, and that no timeout or auto mode exists in the account code.
"""
import ast
import asyncio
import re
import subprocess
from pathlib import Path

import pytest

from finest_tunes import account, bot
from finest_tunes.account import OwnerApproval, send_from_owner_account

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


def run(coro):
    return asyncio.run(coro)


# --- behaviour ---------------------------------------------------------------------------------------------------


def test_one_approval_sends_exactly_once_to_the_draft_chat():
    client = FakeAccount()
    approval = OwnerApproval(draft_id=1, chat_id=77, text="synthetic reply")
    run(send_from_owner_account(client, approval))
    assert client.sent == [(77, "synthetic reply")]


def test_send_refuses_anything_but_an_owner_approval():
    client = FakeAccount()
    with pytest.raises(TypeError):
        run(send_from_owner_account(client, {"chat_id": 77, "text": "not an approval"}))
    with pytest.raises(TypeError):
        run(send_from_owner_account(client, "synthetic reply"))
    assert client.sent == []


def test_send_refuses_empty_text():
    client = FakeAccount()
    with pytest.raises(ValueError):
        run(send_from_owner_account(client, OwnerApproval(draft_id=1, chat_id=77, text="   ")))
    assert client.sent == []


def test_only_a_tapped_send_yields_an_approval_and_it_is_single_use():
    book = bot.DraftBook()
    draft_id = book.add(77, "synthetic draft")
    assert book.take_approval(draft_id) is None  # pending: nothing approved, nothing sent
    book.approve(draft_id)
    approval = book.take_approval(draft_id)
    assert approval == OwnerApproval(draft_id=draft_id, chat_id=77, text="synthetic draft")
    assert book.take_approval(draft_id) is None  # consumed: a second tap cannot send again
    assert book.get(draft_id) is None


def test_edited_text_is_what_gets_sent_after_the_tap():
    book = bot.DraftBook()
    draft_id = book.add(77, "draft as first shown")
    assert book.apply_edit(draft_id, "owner's edited text")
    book.approve(draft_id)
    approval = book.take_approval(draft_id)
    client = FakeAccount()
    run(send_from_owner_account(client, approval))
    assert client.sent == [(77, "owner's edited text")]


def test_editing_without_a_tap_never_approves():
    book = bot.DraftBook()
    draft_id = book.add(77, "draft")
    assert book.apply_edit(draft_id, "edited but not tapped")
    assert book.take_approval(draft_id) is None


def test_skipped_draft_cannot_be_approved_afterwards():
    book = bot.DraftBook()
    draft_id = book.add(77, "draft")
    book.drop(draft_id)
    assert book.approve(draft_id) is None
    assert book.take_approval(draft_id) is None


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


def test_one_account_send_site_and_it_is_the_approval_function():
    account_sites = [s for s in send_sites() if s[2] == "client"]
    assert account_sites == [(ACCOUNT_MODULE, ACCOUNT_FUNCTION, "client", "send_message", account_sites[0][4])]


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


def test_no_timeout_or_auto_mode_in_the_account_code():
    """No identifier in the account module, and none in the DraftBook class, may name a timeout or auto send."""
    pattern = re.compile(r"auto|timeout|wait_for|schedule|later|batch", re.IGNORECASE)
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

    bot_tree = ast.parse((ROOT / BOT_MODULE).read_text(encoding="utf-8"))
    book = next(n for n in bot_tree.body if isinstance(n, ast.ClassDef) and n.name == "DraftBook")
    book_names = {n.name for n in ast.walk(book) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert [n for n in book_names if pattern.search(n)] == []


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
