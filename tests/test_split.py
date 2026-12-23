from pathlib import Path

import pytest

from finest_tunes import builder, reader, split

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "examples/telegram_desktop/result.json"
OWNER_ID = "user1000"


def _setup():
    chats = reader.read_export_file(EXPORT)
    examples = builder.build_examples(chats, OWNER_ID, context_turns=8, max_gap_seconds=6 * 3600)
    return chats, examples


def test_every_example_lands_in_exactly_one_place():
    chats, examples = _setup()
    s = split.split_examples(chats, examples, seed=1, held_out_fraction=0.6, held_out_chat_fraction=0.3)
    assert len(s.train) + len(s.held_out) + s.dropped_straddling == len(examples)
    assert s.train and s.held_out


def test_no_training_example_overlaps_a_held_out_example_in_time():
    chats, examples = _setup()
    s = split.split_examples(chats, examples, seed=1, held_out_fraction=0.6, held_out_chat_fraction=0.0)
    assert s.held_out
    for t in s.train:
        for h in s.held_out:
            if t.chat_id == h.chat_id:
                assert t.last < h.first, "a training example's span reaches into the held-out period"


def test_held_out_targets_come_after_the_cut_of_their_chat():
    chats, examples = _setup()
    s = split.split_examples(chats, examples, seed=1, held_out_fraction=0.6, held_out_chat_fraction=0.0)
    for c in chats:
        mine = [h for h in s.held_out if h.chat_id == c.id]
        if not mine:
            continue
        earliest_target = min(h.first for h in mine)
        earlier_train = [t for t in s.train if t.chat_id == c.id and t.last >= earliest_target]
        assert not earlier_train


def test_whole_held_out_chats_have_no_training_examples():
    chats, examples = _setup()
    s = split.split_examples(chats, examples, seed=3, held_out_fraction=0.0, held_out_chat_fraction=0.5)
    assert s.held_out_chat_ids
    assert not any(t.chat_id in s.held_out_chat_ids for t in s.train)
    assert all(h.chat_id in s.held_out_chat_ids for h in s.held_out)


def test_the_split_is_deterministic_from_the_seed():
    chats, examples = _setup()
    a = split.split_examples(chats, examples, seed=7, held_out_chat_fraction=0.5)
    b = split.split_examples(chats, examples, seed=7, held_out_chat_fraction=0.5)
    assert a == b


def test_the_seed_decides_which_chats_are_held_out():
    chats, examples = _setup()
    picks = {split.split_examples(chats, examples, seed=s, held_out_chat_fraction=0.5).held_out_chat_ids
             for s in range(20)}
    assert len(picks) > 1


def test_no_held_out_chat_gives_a_plain_time_split():
    chats, examples = _setup()
    s = split.split_examples(chats, examples, seed=1, held_out_fraction=0.2, held_out_chat_fraction=0.0)
    assert s.held_out_chat_ids == ()


@pytest.mark.parametrize("kwargs", [{"held_out_fraction": 1.0}, {"held_out_fraction": -0.1},
                                    {"held_out_chat_fraction": 1.0}])
def test_fractions_outside_the_range_are_refused(kwargs):
    chats, examples = _setup()
    with pytest.raises(ValueError):
        split.split_examples(chats, examples, seed=1, **kwargs)


def _chat_at(times):
    msgs = tuple(
        reader.Message(id=i + 1, date=d, sender="a", sender_id="user1", text="x", media=None, forwarded=False)
        for i, d in enumerate(times)
    )
    return reader.Chat(id=1, name="c", kind="personal_chat", messages=msgs)


def test_tied_timestamps_do_not_push_the_held_share_above_the_request():
    # 10 messages, 6 share one time: a cut at the tie would hold out all 10 for a request of 50%.
    tied = ["2026-01-01T10:00:00"] * 6 + [f"2026-01-01T11:0{i}:00" for i in range(4)]
    cut = split._cut(_chat_at(tied), 0.5)
    held = [t for t in tied if t >= cut.isoformat()]
    assert len(held) <= 5
    assert cut.isoformat() > "2026-01-01T10:00:00"


def test_a_chat_with_one_repeated_time_stays_whole_in_train():
    assert split._cut(_chat_at(["2026-01-01T10:00:00"] * 4), 0.5) is None


def test_a_zero_held_out_fraction_holds_nothing_out_by_time():
    chats, examples = _setup()
    s = split.split_examples(chats, examples, seed=1, held_out_fraction=0.0, held_out_chat_fraction=0.0)
    assert s.held_out == ()
    assert s.dropped_straddling == 0
    assert len(s.train) == len(examples)


def test_a_chat_keeps_a_message_in_train_even_at_a_near_whole_fraction():
    # The cut is never the chat's first message, so 0.99 holds out the last messages, not the whole chat.
    times = [f"2026-01-01T10:{i:02d}:00" for i in range(10)]
    cut = split._cut(_chat_at(times), 0.99)
    assert cut is not None
    assert any(t < cut.isoformat() for t in times)


def test_a_near_whole_chat_fraction_never_holds_out_every_chat():
    chats, examples = _setup()
    s = split.split_examples(chats, examples, seed=1, held_out_fraction=0.0, held_out_chat_fraction=0.99)
    assert len(s.held_out_chat_ids) < len({c.id for c in chats})
    assert s.train


def test_a_chat_with_one_texted_message_has_no_cut():
    assert split._cut(_chat_at(["2026-01-01T10:00:00"]), 0.5) is None


def test_a_tiny_fraction_still_holds_out_the_last_message():
    times = [f"2026-01-01T10:{i // 60:02d}:{i % 60:02d}" for i in range(100)]
    cut = split._cut(_chat_at(times), 0.001)
    assert cut.isoformat() == times[-1]


def test_a_chat_listed_twice_does_not_hold_out_its_only_chat():
    chat = _chat_at(["2026-01-01T10:00:00", "2026-01-01T11:00:00"])
    msgs = chat.messages
    example = builder.Example(chat_id=1, context=(), target=msgs[-1].text,
                             first=msgs[0].date, last=msgs[1].date)
    s = split.split_examples([chat, chat], [example], seed=1, held_out_fraction=0.0,
                             held_out_chat_fraction=0.99)
    assert s.held_out_chat_ids == ()
    assert s.train == (example,)
