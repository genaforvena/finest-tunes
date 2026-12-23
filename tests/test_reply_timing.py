"""Row 7.2 (owner rule #327): the clone replies once per unanswered burst, after one hour, on a fake clock.

No real clock, no Telegram: the test feeds timestamps and asks which chats are due.
"""
from finest_tunes.reply_timing import HOLD_SECONDS, ReplyTimer

HOUR = HOLD_SECONDS
OPEN_AT = 1000.0


def always_open(_chat):
    return True


def test_reply_due_one_hour_after_first_unanswered_message():
    t = ReplyTimer()
    assert t.incoming(7, 1, OPEN_AT + 10, OPEN_AT)
    assert t.due(OPEN_AT + 10 + HOUR - 1, always_open) == []
    assert t.due(OPEN_AT + 10 + HOUR, always_open) == [7]


def test_hand_reply_within_the_hour_cancels():
    t = ReplyTimer()
    t.incoming(7, 1, OPEN_AT + 10, OPEN_AT)
    assert t.owner_reply(7) is True
    assert t.due(OPEN_AT + 10 + 2 * HOUR, always_open) == []


def test_owner_reply_with_nothing_pending_is_a_no_op():
    t = ReplyTimer()
    assert t.owner_reply(7) is False


def test_one_reply_per_burst_not_per_message():
    t = ReplyTimer()
    t.incoming(7, 1, OPEN_AT + 10, OPEN_AT)
    t.incoming(7, 2, OPEN_AT + 20, OPEN_AT)
    t.incoming(7, 3, OPEN_AT + 900, OPEN_AT)
    assert t.due(OPEN_AT + 10 + HOUR, always_open) == [7]
    # the burst is closed once it fired: nothing more is due for the same messages
    assert t.due(OPEN_AT + 10 + 5 * HOUR, always_open) == []
    assert not t.pending(7)


def test_a_message_after_the_clone_reply_starts_a_new_burst_with_its_own_hour():
    t = ReplyTimer()
    t.incoming(7, 1, OPEN_AT + 10, OPEN_AT)
    assert t.due(OPEN_AT + 10 + HOUR, always_open) == [7]
    t.incoming(7, 4, OPEN_AT + 10 + HOUR + 5, OPEN_AT)
    assert t.due(OPEN_AT + 10 + HOUR + 5 + HOUR - 1, always_open) == []
    assert t.due(OPEN_AT + 10 + 2 * HOUR + 5, always_open) == [7]


def test_messages_before_enable_and_disclosure_never_get_a_reply():
    t = ReplyTimer()
    assert t.incoming(7, 1, OPEN_AT - 1, OPEN_AT) is False
    assert not t.pending(7)
    assert t.due(OPEN_AT + 10 * HOUR, always_open) == []


def test_a_closed_gate_at_fire_time_drops_the_reply():
    t = ReplyTimer()
    t.incoming(7, 1, OPEN_AT + 10, OPEN_AT)
    assert t.due(OPEN_AT + 10 + HOUR, lambda _chat: False) == []
    assert not t.pending(7)


def test_silence_drops_pending_reply_stop_or_clone_off():
    t = ReplyTimer()
    t.incoming(7, 1, OPEN_AT + 10, OPEN_AT)
    t.silence(7)
    assert t.due(OPEN_AT + 10 + HOUR, always_open) == []


def test_chats_are_independent():
    t = ReplyTimer()
    t.incoming(7, 1, OPEN_AT + 10, OPEN_AT)
    t.incoming(8, 2, OPEN_AT + 500, OPEN_AT)
    t.owner_reply(7)
    assert t.due(OPEN_AT + 500 + HOUR, always_open) == [8]


def test_a_message_at_the_enable_time_counts():
    t = ReplyTimer()
    # the enable-and-disclose moment is not "before" itself: only strictly older messages are ignored
    assert t.incoming(7, 1, OPEN_AT, OPEN_AT) is True
    assert t.due(OPEN_AT + HOUR, always_open) == [7]


def test_a_pre_enable_message_does_not_join_a_later_burst():
    t = ReplyTimer()
    t.incoming(7, 1, OPEN_AT + 10, OPEN_AT)
    # before the chat was opened: ignored, and the hour still counts from the first counted message
    assert t.incoming(7, 2, OPEN_AT - 5, OPEN_AT) is False
    assert t.due(OPEN_AT + 10 + HOUR, always_open) == [7]


def test_one_chat_firing_leaves_the_other_bursts_pending():
    t = ReplyTimer()
    t.incoming(7, 1, OPEN_AT, OPEN_AT)
    t.incoming(8, 2, OPEN_AT + 100, OPEN_AT)
    assert t.due(OPEN_AT + HOUR, always_open) == [7]
    assert t.pending(8)
    assert t.due(OPEN_AT + 100 + HOUR, always_open) == [8]
