from datetime import datetime, timedelta
from pathlib import Path

import pytest

from finest_tunes import builder, reader
from finest_tunes.reader import Chat, Message

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "examples/telegram_desktop/result.json"
OWNER_ID = "user1000"


def _chats():
    return reader.read_export_file(EXPORT)


def _msg(i, when, sender, sender_id, text="hi"):
    return Message(id=i, date=when.isoformat(), sender=sender, sender_id=sender_id, text=text,
                   media=None, forwarded=False)


T0 = datetime(2026, 1, 10, 10, 0, 0)


def test_owner_is_me_and_other_speakers_are_renamed_per_chat():
    examples = builder.build_examples(_chats(), OWNER_ID)
    speakers = {t.speaker for e in examples for t in e.context}
    assert "me" in speakers
    assert speakers <= {"me", "P1", "P2", "P3"}
    real_names = {m.sender for c in _chats() for m in c.messages if m.sender != "Synthetic Owner"}
    assert not any(name in " ".join(t.text for e in examples for t in e.context) for name in real_names)


def test_every_target_is_a_run_of_owner_messages_and_context_ends_before_it():
    chats = _chats()
    examples = builder.build_examples(chats, OWNER_ID, context_turns=8)
    owner_texts = {m.text for c in chats for m in c.messages if m.sender_id == OWNER_ID and m.text.strip()}
    assert examples
    for e in examples:
        assert e.target and all(t in owner_texts for t in e.target)
        assert len(e.context) <= 8


def test_a_run_of_consecutive_owner_messages_is_one_target():
    chat = Chat(id=1, name="c", kind="personal_chat", messages=(
        _msg(1, T0, "P", "user2", "q1"),
        _msg(2, T0 + timedelta(minutes=1), "me", OWNER_ID, "a1"),
        _msg(3, T0 + timedelta(minutes=2), "me", OWNER_ID, "a2"),
        _msg(4, T0 + timedelta(minutes=3), "me", OWNER_ID, "a3"),
    ))
    [ex] = builder.build_examples([chat], OWNER_ID)
    assert ex.target == ("a1", "a2", "a3")
    assert ex.context == (builder.Turn("P1", "q1"),)


def test_a_reply_keeps_the_message_it_answers_across_a_gap():
    chat = Chat(id=1, name="c", kind="personal_chat", messages=(
        _msg(1, T0, "P", "user2", "old"),
        _msg(2, T0 + timedelta(hours=10), "me", OWNER_ID, "after the gap"),
    ))
    [ex] = builder.build_examples([chat], OWNER_ID, max_gap_seconds=3600)
    assert ex.context == (builder.Turn("P1", "old"),)
    assert ex.target == ("after the gap",)
    assert ex.lead_seconds == 10 * 3600


def test_a_gap_between_the_owner_s_own_messages_still_starts_a_new_conversation():
    chat = Chat(id=1, name="c", kind="personal_chat", messages=(
        _msg(1, T0, "me", OWNER_ID, "old"),
        _msg(2, T0 + timedelta(hours=10), "me", OWNER_ID, "after the gap"),
    ))
    assert [e.target for e in builder.build_examples([chat], OWNER_ID, max_gap_seconds=3600)] == [
        ("old",), ("after the gap",)]


def test_a_gap_between_other_speakers_still_starts_a_new_conversation():
    chat = Chat(id=1, name="c", kind="personal_chat", messages=(
        _msg(1, T0, "P", "user2", "old"),
        _msg(2, T0 + timedelta(hours=10), "Q", "user3", "unrelated"),
        _msg(3, T0 + timedelta(hours=10, minutes=1), "me", OWNER_ID, "my reply"),
    ))
    examples = builder.build_examples([chat], OWNER_ID, max_gap_seconds=3600)
    assert [(e.context, e.target) for e in examples] == [((builder.Turn("P1", "unrelated"),), ("my reply",))]


def test_context_is_limited_to_the_last_k_turns():
    msgs = [_msg(i, T0 + timedelta(seconds=i), "P", "user2", f"p{i}") for i in range(1, 6)]
    msgs.append(_msg(9, T0 + timedelta(seconds=9), "me", OWNER_ID, "reply"))
    chat = Chat(id=1, name="c", kind="personal_chat", messages=tuple(msgs))
    [ex] = builder.build_examples([chat], OWNER_ID, context_turns=2)
    assert [t.text for t in ex.context] == ["p4", "p5"]


def test_messages_without_text_are_left_out():
    chat = Chat(id=1, name="c", kind="personal_chat", messages=(
        _msg(1, T0, "P", "user2", "question"),
        _msg(2, T0 + timedelta(seconds=1), "P", "user2", ""),
        _msg(3, T0 + timedelta(seconds=2), "me", OWNER_ID, "answer"),
    ))
    [ex] = builder.build_examples([chat], OWNER_ID)
    assert [t.text for t in ex.context] == ["question"]


def test_building_twice_gives_the_same_examples():
    assert builder.build_examples(_chats(), OWNER_ID) == builder.build_examples(_chats(), OWNER_ID)


def test_zero_context_turns_is_refused():
    with pytest.raises(ValueError):
        builder.build_examples(_chats(), OWNER_ID, context_turns=0)


def test_a_peer_named_me_is_not_the_owner():
    chat = Chat(id=1, name="c", kind="personal_chat", messages=(
        _msg(1, T0, "me", "user2", "peer says hi"),
        _msg(2, T0 + timedelta(minutes=1), "Synthetic Owner", OWNER_ID, "owner reply"),
    ))
    [ex] = builder.build_examples([chat], OWNER_ID)
    assert ex.target == ("owner reply",)
    assert ex.context == (builder.Turn("P1", "peer says hi"),)


def test_max_lead_keeps_only_replies_that_follow_a_message_closely():
    chat = Chat(id=1, name="c", kind="personal_chat", messages=(
        _msg(1, T0, "P", "user2", "q1"),
        _msg(2, T0 + timedelta(seconds=60), "me", OWNER_ID, "a1"),       # 60 s after q1: kept
        _msg(3, T0 + timedelta(hours=2), "P", "user2", "q2"),
        _msg(4, T0 + timedelta(hours=2, minutes=20), "me", OWNER_ID, "a2"),  # 20 min after q2: dropped at 5 min
        _msg(5, T0 + timedelta(hours=2, minutes=21), "P", "user2", "q3"),
        _msg(6, T0 + timedelta(hours=2, minutes=22), "me", OWNER_ID, "a3"),  # 1 min after q3: kept
    ))
    kept = builder.build_examples([chat], OWNER_ID, max_lead_seconds=300)
    assert [e.target for e in kept] == [("a1",), ("a3",)]
    assert all(e.context and e.context[-1].speaker != "me" for e in kept)
    assert [e.lead_seconds for e in kept] == [60.0, 60.0]


def test_max_lead_drops_a_reply_with_no_message_before_it():
    chat = Chat(id=1, name="c", kind="personal_chat", messages=(
        _msg(1, T0, "me", OWNER_ID, "opening"),
    ))
    assert builder.build_examples([chat], OWNER_ID) != []
    assert builder.build_examples([chat], OWNER_ID, max_lead_seconds=300) == []


def test_max_lead_must_be_positive():
    with pytest.raises(ValueError):
        builder.build_examples(_chats(), OWNER_ID, max_lead_seconds=0)
