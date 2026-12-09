import asyncio
import os
import stat
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pytest

from finest_tunes import builder, export, reader

OWNER = 1000


@dataclass
class FakeMessage:
    id: int
    sender_id: int
    out: bool
    message: str
    date: datetime


@dataclass
class FakeEntity:
    id: int
    bot: bool = False


@dataclass
class FakeDialog:
    name: str
    id: int
    is_user: bool
    entity: FakeEntity
    messages: list = field(default_factory=list)


@dataclass
class FakeMe:
    id: int
    first_name: str


class FakeClient:
    """Stands in for TelegramClient: the same three async methods, newest-first messages like Telethon."""

    def __init__(self, dialogs):
        self._dialogs = dialogs

    async def get_me(self):
        return FakeMe(id=OWNER, first_name="Synthetic Owner")

    async def iter_dialogs(self):
        for d in self._dialogs:
            yield d

    async def iter_messages(self, entity, limit=None):
        for d in self._dialogs:
            if d.entity is entity:
                for m in sorted(d.messages, key=lambda m: m.id, reverse=True):
                    yield m


T0 = datetime(2026, 1, 10, 10, 0, tzinfo=timezone(timedelta(hours=2)))  # aware, not UTC


def _fake():
    peer = FakeEntity(id=2001)
    group = FakeEntity(id=3001)
    peer_msgs = [
        FakeMessage(1, 2001, False, "question", T0),
        FakeMessage(2, OWNER, True, "answer", T0 + timedelta(minutes=5)),
        FakeMessage(3, OWNER, True, "", T0 + timedelta(minutes=6)),  # media only
    ]
    group_msgs = [FakeMessage(9, 3002, False, "group chatter", T0)]
    return FakeClient([
        FakeDialog("Friend", 2001, True, peer, peer_msgs),
        FakeDialog("Group", 3001, False, group, group_msgs),
    ])


def test_export_keeps_one_to_one_chats_in_time_order_with_naive_utc_times():
    data = asyncio.run(export.export_dialogs(_fake()))
    assert data["owner_id"] == OWNER
    assert [c["peer_id"] for c in data["chats"]] == [2001]
    msgs = data["chats"][0]["messages"]
    assert [m["id"] for m in msgs] == [1, 2, 3]
    assert [m["out"] for m in msgs] == [False, True, True]
    assert msgs[0]["ts"] == "2026-01-10T08:00:00"  # 10:00 at +02:00 is 08:00 UTC, stored naive


def test_bot_chats_and_empty_chats_are_handled_as_documented():
    client = _fake()
    bot = FakeEntity(id=4001, bot=True)
    client._dialogs.append(FakeDialog("SomeBot", 4001, True, bot, [FakeMessage(1, 4001, False, "menu", T0)]))
    empty = FakeEntity(id=5001)
    client._dialogs.append(FakeDialog("Quiet", 5001, True, empty, []))
    data = asyncio.run(export.export_dialogs(client))
    assert [c["peer_id"] for c in data["chats"]] == [2001, 5001]  # bot dropped, empty chat kept
    assert data["chats"][1]["messages"] == []  # an empty chat is written with zero messages


def test_write_dialogs_sets_owner_only_mode_even_on_an_existing_file(tmp_path):
    out = tmp_path / "dialogs.json"
    out.write_text("{}", encoding="utf-8")
    os.chmod(out, 0o644)
    export.write_dialogs({"owner_id": 1, "owner_name": "", "chats": []}, out)
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600


def test_round_trip_through_the_reader_and_the_builder():
    data = asyncio.run(export.export_dialogs(_fake()))
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "dialogs.json")
        export.write_dialogs(data, out)
        assert stat.S_IMODE(os.stat(out).st_mode) == 0o600
        chats = reader.read_export_file(out)
        examples = builder.build_examples(chats, str(OWNER))
    [ex] = examples
    assert ex.target == ("answer",)
    assert ex.context == (builder.Turn("P1", "question"),)


def test_env_file_gives_id_and_hash_and_missing_keys_fail(tmp_path):
    good = tmp_path / "telegram.env"
    good.write_text("# comment\nTG_API_ID=12345\nTG_API_HASH='abcdef'\n", encoding="utf-8")
    assert export.read_env(good) == (12345, "abcdef")
    bad = tmp_path / "bad.env"
    bad.write_text("TG_API_ID=12345\n", encoding="utf-8")
    with pytest.raises(ValueError):
        export.read_env(bad)
