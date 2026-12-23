"""Row 7.5: a stop, a hand reply or `/clone off` silences the clone, and no reply is sent while silent.

The tests use a fixed clock, a fake account client that records every send, and the real reply path
(`account.reply_to_incoming`) with a gate that is open for enablement and disclosure, so only the silence state
decides. Synthetic chat ids and texts only.
"""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from finest_tunes.account import SendRefused, reply_to_incoming, send_from_owner_account
from finest_tunes.silence import HAND_REPLY_PAUSE, Silence, is_stop_text

T0 = datetime(2026, 12, 11, 9, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class OpenGate:
    """Enabled and disclosed for every chat, so the silence state is the only thing that can close the path."""

    def enabled(self, chat_id):
        return True

    def disclosed(self, chat_id):
        return True

    def silenced(self, chat_id):
        return False


class FakeAccount:
    def __init__(self):
        self.sent = []

    async def send_message(self, chat_id, text):
        self.sent.append((chat_id, text))


def _reply(silence, client, chat_id):
    made = []

    def make_reply():
        made.append(chat_id)
        return "synthetic reply"

    sent = asyncio.run(reply_to_incoming(client, _SilencedGate(silence), chat_id, make_reply))
    return sent, made


class _SilencedGate(OpenGate):
    def __init__(self, silence):
        self._silence = silence

    def enabled(self, chat_id):
        return self._silence.allowed(chat_id)

    def silenced(self, chat_id):
        return self._silence.silenced(chat_id)


def test_open_chat_gets_a_reply():
    clock = Clock(T0)
    silence, client = Silence(clock), FakeAccount()
    sent, made = _reply(silence, client, 1)
    assert sent is True and made == [1] and client.sent == [(1, "synthetic reply")]


def test_stop_words_silence_permanently_in_any_case_and_script():
    for text in ("stop", "STOP", " Стоп! ", "стоп.", "stop!!"):
        assert is_stop_text(text), text
    for text in ("do not stop", "stopping soon", "hello", "stop it"):
        assert not is_stop_text(text), text

    clock = Clock(T0)
    silence, client = Silence(clock), FakeAccount()
    assert silence.contact_wrote(5, "Стоп") is True
    sent, made = _reply(silence, client, 5)
    assert (sent, made, client.sent) == (False, [], [])
    # Permanent: even after the hand-reply pause would have ended, the chat stays silent.
    clock.t = T0 + timedelta(days=30)
    assert _reply(silence, client, 5) == (False, [])
    assert client.sent == []


def test_stop_in_one_chat_does_not_silence_another():
    silence = Silence(Clock(T0))
    silence.contact_wrote(5, "stop")
    assert silence.allowed(6)


def test_owner_hand_reply_pauses_six_hours_then_resumes():
    clock = Clock(T0)
    silence, client = Silence(clock), FakeAccount()
    silence.owner_hand_reply(8)
    assert HAND_REPLY_PAUSE == timedelta(hours=6)

    clock.t = T0 + timedelta(hours=5, minutes=59)
    sent, made = _reply(silence, client, 8)
    assert (sent, made) == (False, []) and client.sent == []

    clock.t = T0 + timedelta(hours=6)
    sent, made = _reply(silence, client, 8)
    assert sent is True and client.sent == [(8, "synthetic reply")]


def test_hand_reply_in_one_chat_leaves_others_running():
    silence = Silence(Clock(T0))
    silence.owner_hand_reply(8)
    assert not silence.allowed(8)
    assert silence.allowed(9)


def test_clone_off_stops_everything_until_clone_on():
    clock = Clock(T0)
    silence, client = Silence(clock), FakeAccount()
    silence.clone_off()
    for chat in (1, 2, 3):
        assert _reply(silence, client, chat) == (False, [])
    assert client.sent == []

    silence.clone_on()
    assert _reply(silence, client, 1)[0] is True


def test_clone_on_does_not_lift_a_contact_stop():
    silence = Silence(Clock(T0))
    silence.contact_wrote(4, "stop")
    silence.clone_off()
    silence.clone_on()
    assert not silence.allowed(4)
    assert silence.allowed(7)


def test_silenced_is_the_send_path_form_of_allowed():
    # The send gate asks `silenced`, not `allowed`: pin that it is exactly the negation in every state.
    clock = Clock(T0)
    silence = Silence(clock)
    assert silence.silenced(1) is False
    silence.owner_hand_reply(1)
    assert silence.silenced(1) is True
    silence.contact_wrote(2, "stop")
    assert silence.silenced(2) is True
    silence.clone_off()
    assert silence.silenced(1) is True and silence.silenced(3) is True
    silence.clone_on()
    assert silence.silenced(1) is True  # still paused by the hand reply
    assert silence.silenced(3) is False
    clock.t = T0 + HAND_REPLY_PAUSE
    assert silence.silenced(1) is False
    assert silence.silenced(2) is True  # a contact stop outlives everything


def test_direct_send_is_refused_while_paused_or_stopped():
    # The send itself checks the silence gate, so a caller that skips reply_to_incoming still sends nothing.
    clock = Clock(T0)
    silence, client = Silence(clock), FakeAccount()
    gate = _SilencedGate(silence)
    silence.owner_hand_reply(3)
    silence.contact_wrote(4, "stop")
    for chat_id in (3, 4):
        with pytest.raises(SendRefused):
            asyncio.run(send_from_owner_account(client, gate, chat_id, "synthetic reply"))
    assert client.sent == []
    clock.t = T0 + HAND_REPLY_PAUSE
    asyncio.run(send_from_owner_account(client, gate, 3, "after the pause"))
    assert client.sent == [(3, "after the pause")]
