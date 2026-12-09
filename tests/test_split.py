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
