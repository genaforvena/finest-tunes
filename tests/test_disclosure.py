"""Row 7.2: the clone replies from the owner's account only in an enabled chat with a disclosure on record.

The fake Telegram server here is an in-memory stand-in for the owner's account: it receives incoming messages, and
it records every call the clone makes to it. A closed gate must produce no reply generation and no send.
"""
import asyncio
import json
import os
import stat

import pytest

from finest_tunes import bot
from finest_tunes.account import SendRefused, reply_to_incoming, send_from_owner_account
from finest_tunes.disclosure import DisclosureRecord


class FakeTelegramAccount:
    """Stands in for the owner's account: records every outgoing call; incoming messages are fed by the test."""

    def __init__(self):
        self.calls = []  # (method, chat_id, text) tuples

    async def send_message(self, chat_id, text):
        self.calls.append(("send_message", chat_id, text))


class Gate:
    """enabled comes from the owner's allowlist (row 7.1); disclosed comes from the disclosure record (row 7.2)."""

    def __init__(self, allowlist, record):
        self._allowlist = allowlist
        self._record = record

    def enabled(self, chat_id):
        return chat_id in self._allowlist

    def disclosed(self, chat_id):
        return self._record.disclosed(chat_id)

    def silenced(self, chat_id):
        return False


def run(coro):
    return asyncio.run(coro)


def open_chat(chat_id, tmp_path):
    allowlist = bot.DraftAllowlist()
    allowlist.add(chat_id)
    record = DisclosureRecord(tmp_path)
    record.confirm(chat_id, 9001)
    return allowlist, record


def test_enabled_disclosed_chat_gets_one_clone_reply(tmp_path):
    allowlist, record = open_chat(77, tmp_path)
    account = FakeTelegramAccount()
    replies = []

    def make_reply():
        replies.append("x")
        return "synthetic clone reply"

    sent = run(reply_to_incoming(account, Gate(allowlist, record), 77, make_reply))
    assert sent is True
    assert account.calls == [("send_message", 77, "synthetic clone reply")]
    assert len(replies) == 1


def test_unenabled_chat_with_disclosure_gets_no_reply_and_no_model_work(tmp_path):
    allowlist, record = open_chat(77, tmp_path)
    record.confirm(78, 9002)
    account = FakeTelegramAccount()
    ran = []

    def make_reply():
        ran.append(True)
        return "should never be generated"

    sent = run(reply_to_incoming(account, Gate(allowlist, record), 78, make_reply))
    assert sent is False
    assert account.calls == []
    assert ran == []


def test_enabled_chat_without_disclosure_gets_no_reply(tmp_path):
    allowlist = bot.DraftAllowlist()
    allowlist.add(77)
    record = DisclosureRecord(tmp_path)  # nothing confirmed
    account = FakeTelegramAccount()
    ran = []

    sent = run(reply_to_incoming(account, Gate(allowlist, record), 77, lambda: ran.append(True) or "x"))
    assert sent is False
    assert account.calls == []
    assert ran == []


def test_a_direct_send_still_refuses_without_the_disclosure(tmp_path):
    allowlist = bot.DraftAllowlist()
    allowlist.add(77)
    account = FakeTelegramAccount()
    with pytest.raises(SendRefused):
        run(send_from_owner_account(account, Gate(allowlist, DisclosureRecord(tmp_path)), 77, "text"))
    assert account.calls == []


def test_disclosure_record_is_only_made_from_a_real_delivered_message_id(tmp_path):
    record = DisclosureRecord(tmp_path)
    for bad in (None, 0, -1, True, "9001"):
        with pytest.raises(ValueError):
            record.confirm(77, bad)
    assert record.list() == []
    assert not record.disclosed(77)


def test_disclosure_record_persists_chat_ids_and_message_ids_only(tmp_path):
    record = DisclosureRecord(tmp_path)
    assert record.confirm(77, 9001) is True
    assert record.confirm(77, 9001) is False
    path = tmp_path / "disclosures.json"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"delivered": {"77": 9001}}
    reloaded = DisclosureRecord(tmp_path)
    assert reloaded.disclosed(77) and reloaded.list() == [77]


def test_corrupt_disclosure_record_starts_empty_and_opens_nothing(tmp_path, capsys):
    (tmp_path / "disclosures.json").write_text("not json", encoding="utf-8")
    record = DisclosureRecord(tmp_path)
    assert record.list() == []
    assert not record.disclosed(77)
    assert "unreadable" in capsys.readouterr().err


def test_confirm_rejects_a_non_integer_chat_id(tmp_path):
    record = DisclosureRecord(tmp_path)
    for bad in (None, "77", 77.0, True):
        with pytest.raises(ValueError):
            record.confirm(bad, 9001)
    assert record.list() == []


def test_the_list_of_disclosed_chats_is_sorted(tmp_path):
    record = DisclosureRecord(tmp_path)
    for chat in (9, 3, 77):
        record.confirm(chat, 9000 + chat)
    assert record.list() == [3, 9, 77]


def test_a_loaded_record_with_a_non_positive_message_id_opens_nothing(tmp_path, capsys):
    path = tmp_path / "disclosures.json"
    for bad in (0, -5):
        path.write_text(json.dumps({"delivered": {"77": bad}}), encoding="utf-8")
        record = DisclosureRecord(tmp_path)
        assert record.list() == []
        assert not record.disclosed(77)
        assert "unreadable" in capsys.readouterr().err


def test_a_loaded_record_whose_delivered_is_not_a_mapping_opens_nothing(tmp_path, capsys):
    (tmp_path / "disclosures.json").write_text(json.dumps({"delivered": [77]}), encoding="utf-8")
    record = DisclosureRecord(tmp_path)
    assert record.list() == []
    assert "unreadable" in capsys.readouterr().err


def test_no_saved_record_loads_quietly(tmp_path, capsys):
    record = DisclosureRecord(tmp_path)
    assert record.list() == []
    assert capsys.readouterr().err == ""


def test_the_saved_record_writes_chats_in_numeric_order(tmp_path):
    record = DisclosureRecord(tmp_path)
    record.confirm(9, 9009)
    record.confirm(3, 9003)
    text = (tmp_path / "disclosures.json").read_text(encoding="utf-8")
    assert text.index('"3"') < text.index('"9"')


def test_a_new_state_dir_is_private(tmp_path):
    state = tmp_path / "nested" / "drafts"
    before = os.umask(0o022)  # a permissive umask must not widen the state dir
    try:
        DisclosureRecord(state).confirm(77, 9001)
    finally:
        os.umask(before)
    assert stat.S_IMODE(os.stat(state).st_mode) == 0o700
