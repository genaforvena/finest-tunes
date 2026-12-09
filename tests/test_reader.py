import json
from pathlib import Path

import pytest

from finest_tunes import reader

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "examples/telegram_desktop/result.json"


def _export():
    return json.loads(EXPORT.read_text(encoding="utf-8"))


def test_all_chats_shape_gives_one_stream_per_chat_in_order():
    chats = reader.read_export_file(EXPORT)
    assert [c.id for c in chats] == [1001, 1002, 1003]
    assert all(len(c.messages) > 0 for c in chats)


def test_service_messages_are_skipped_and_counted_in_the_raw_export():
    raw = _export()["chats"]["list"][1]["messages"]
    assert any(m["type"] == "service" for m in raw)
    group = reader.read_export_file(EXPORT)[1]
    assert len(group.messages) == len(raw) - sum(m["type"] == "service" for m in raw)


def test_single_chat_shape_gives_the_same_stream_as_the_all_chats_shape():
    single = _export()["chats"]["list"][0]
    assert reader.read_export(single) == [reader.read_export(_export())[0]]


def test_formatted_text_parts_are_flattened_to_plain_text():
    chat = reader.read_export_file(EXPORT)[0]
    texts = [m.text for m in chat.messages]
    assert "see this link: example site" in texts


def test_media_and_forwards_are_marked():
    msgs = [m for c in reader.read_export_file(EXPORT) for m in c.messages]
    assert any(m.forwarded for m in msgs)
    assert any(m.media == "photo" for m in msgs)
    assert any(m.media == "sticker" for m in msgs)


def test_unknown_shape_fails_loudly():
    with pytest.raises(reader.ExportShapeError):
        reader.read_export({"something": "else"})


def test_unknown_text_part_fails_loudly():
    single = _export()["chats"]["list"][0]
    single["messages"][0]["text"] = [{"no_text": 1}]
    with pytest.raises(reader.ExportShapeError):
        reader.read_export(single)


def test_chat_without_messages_list_fails_loudly():
    with pytest.raises(reader.ExportShapeError):
        reader.read_export({"chats": {"list": [{"id": 1, "name": "x", "type": "personal_chat"}]}})
