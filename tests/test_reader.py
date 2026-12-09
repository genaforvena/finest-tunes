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


def _dialogs_from_export():
    """Build the simple dialogs shape from the all-chats example, so both shapes carry the same messages."""
    export = _export()
    dialogs = {"owner_id": 1000, "owner_name": "me", "chats": []}
    for chat in export["chats"]["list"]:
        msgs = []
        for m in chat["messages"]:
            if m.get("type") == "service":
                continue
            msgs.append({"id": m["id"], "from": m.get("from", ""), "out": m.get("from_id") == "user1000",
                         "text": m.get("text", ""), "ts": m.get("date", "")})
        dialogs["chats"].append({"peer": chat["name"], "peer_id": chat["id"], "messages": msgs})
    return dialogs


def test_dialogs_format_gives_the_same_message_text_and_ids_as_the_all_chats_shape(tmp_path):
    path = tmp_path / "dialogs.json"
    path.write_text(json.dumps(_dialogs_from_export()), encoding="utf-8")
    from_dialogs = reader.read_export_file(path)
    from_export = reader.read_export_file(EXPORT)
    assert [c.id for c in from_dialogs] == [c.id for c in from_export]
    for d, e in zip(from_dialogs, from_export, strict=True):
        assert [(m.id, m.text) for m in d.messages] == [(m.id, m.text) for m in e.messages]


def test_dialogs_owner_messages_are_sender_me(tmp_path):
    dialogs = _dialogs_from_export()
    dialogs["chats"][0]["messages"][0]["out"] = True
    chat = reader.read_dialogs(dialogs)[0]
    assert chat.messages[0].sender == "me"


def test_dialogs_message_without_out_flag_fails_loudly():
    dialogs = _dialogs_from_export()
    del dialogs["chats"][0]["messages"][0]["out"]
    with pytest.raises(reader.ExportShapeError):
        reader.read_dialogs(dialogs)


def test_dialogs_chat_without_peer_id_fails_loudly():
    dialogs = _dialogs_from_export()
    del dialogs["chats"][0]["peer_id"]
    with pytest.raises(reader.ExportShapeError):
        reader.read_dialogs(dialogs)
