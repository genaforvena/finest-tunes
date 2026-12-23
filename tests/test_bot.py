"""Row 4.1: the bot answers the owner through base plus adapter, and nobody else gets anything.

A fake Telegram API server on localhost serves queued updates and records every sendMessage. The reply function is
a stand-in, so these tests need no model. The torch test at the end runs the real reply path on a tiny model.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from finest_tunes import bot

TOKEN = "123:synthetic-token"  # noqa: S105 -- a made-up token for the fake server
OWNER = 1000
OTHER = 2000


class FakeTelegram:
    def __init__(self, updates):
        self.pending = list(updates)
        self.sent = []  # (chat_id, text) pairs
        self.markups = []
        self.callback_answers = []  # (callback_query_id, text) pairs
        self.edits = []  # (chat_id, message_id, text)
        self.calls = []  # method names seen, in order
        self.offsets = []  # the offset sent with each getUpdates
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the test output free of request data
                pass

            def _reply(self, payload):
                body = json.dumps({"ok": True, "result": payload}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                params = {k: v[0] for k, v in parse_qs(self.rfile.read(length).decode("utf-8")).items()}
                method = urlparse(self.path).path.rsplit("/", 1)[-1]
                fake.calls.append(method)
                if method == "getUpdates":
                    fake.offsets.append(int(params["offset"]))
                    result, fake.pending = fake.pending, []
                    self._reply(result)
                elif method == "sendMessage":
                    markup = params.get("reply_markup")
                    fake.markups.append(json.loads(markup) if markup is not None else None)
                    fake.sent.append((int(params["chat_id"]), params["text"]))
                    self._reply({"message_id": 1})
                elif method == "answerCallbackQuery":
                    fake.callback_answers.append((params.get("callback_query_id", ""), params.get("text", "")))
                    self._reply(True)
                elif method == "editMessageText":
                    fake.edits.append((int(params["chat_id"]), int(params["message_id"]), params["text"]))
                    self._reply({"message_id": int(params["message_id"])})
                else:
                    self.send_response(404)
                    self.end_headers()

            do_GET = do_POST

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.root = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def update(update_id, sender, text, chat=None, chat_type="private"):
    return {"update_id": update_id,
            "message": {"message_id": update_id, "from": {"id": sender},
                        "chat": {"id": chat or sender, "type": chat_type}, "text": text}}


def stand_in(chat_id, messages):
    return f"answer to {len(messages[-1]['content'])} characters"


def test_the_owner_gets_a_reply_through_the_reply_function():
    with FakeTelegram([update(1, OWNER, "are you coming tonight")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert sent == 1
    assert fake.sent == [(OWNER, "answer to 26 characters")]  # 22 characters plus the label "P1: "


def test_other_accounts_get_nothing_at_all():
    with FakeTelegram([update(1, OTHER, "hello there"), update(2, OTHER, "/start")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert sent == 0
    assert fake.sent == []


def test_non_text_updates_from_the_owner_are_ignored():
    sticker = {"update_id": 3, "message": {"from": {"id": OWNER}, "chat": {"id": OWNER}, "sticker": {}}}
    with FakeTelegram([sticker]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.run_polling(api, OWNER, stand_in, max_rounds=2) == 0
    assert fake.sent == []


def test_a_group_message_from_the_owner_gets_no_reply_so_the_group_sees_no_generated_text():
    group = -5000
    with FakeTelegram([update(4, OWNER, "ok", chat=group, chat_type="supergroup")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.run_polling(api, OWNER, stand_in, max_rounds=2) == 0
    assert fake.sent == []


def test_a_malformed_update_is_skipped_and_the_owner_is_still_answered():
    no_chat = {"update_id": 9, "message": {"from": {"id": OWNER}, "text": "hi"}}
    no_id = {"message": {"from": {"id": OWNER}, "chat": {"id": OWNER, "type": "private"}, "text": "hi"}}
    not_a_dict = "garbage"
    with FakeTelegram([no_chat, no_id, not_a_dict, update(10, OWNER, "still here")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert sent == 1
    assert fake.sent == [(OWNER, "answer to 14 characters")]  # 10 characters plus the label "P1: "
    assert fake.offsets[-1] == 11  # the malformed update 9 still moves the offset past itself


def test_an_empty_answer_is_not_sent():
    with FakeTelegram([update(5, OWNER, "hi")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.run_polling(api, OWNER, lambda c, t: "  ", max_rounds=2) == 0
    assert fake.sent == []


def test_the_bot_polls_with_the_next_offset_after_an_update():
    with FakeTelegram([update(7, OWNER, "a")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert fake.offsets == [0, 8]  # the second poll asks for updates after update 7


def test_the_token_is_not_in_the_bot_module_source_or_logs():
    source = open(bot.__file__, encoding="utf-8").read()
    prints = [line for line in source.splitlines() if "print(" in line]
    assert all("file=sys.stderr" in line for line in prints)  # the only print is the type-only failure note
    assert TOKEN not in source


def test_reset_clears_only_that_chat_and_the_next_prompt_starts_fresh():
    seen = []

    def record(chat_id, messages):
        seen.append([m["content"] for m in messages])
        return "ok"

    updates = [update(1, OWNER, "one"), update(2, OWNER, "two"), update(3, OWNER, "/reset"),
               update(4, OWNER, "three")]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, record, max_rounds=2)
    assert seen == [["P1: one"], ["P1: one", "ok", "P1: two"], ["P1: three"]]
    assert (OWNER, "context cleared") in fake.sent


def test_the_context_is_bounded_per_chat():
    lengths = []

    def record(chat_id, messages):
        lengths.append(len(messages))
        return "ok"

    updates = [update(i, OWNER, f"m{i}") for i in range(1, 7)]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, record, max_rounds=2, context=bot.ChatContext(max_messages=4))
    assert max(lengths) == 5  # four remembered messages plus the incoming one
    assert lengths[-1] == 5

def test_a_non_positive_context_window_is_clamped_not_crashed():
    # --context-messages takes any int; a negative window popped from an empty list on the first add.
    for window in (0, -1):
        context = bot.ChatContext(max_messages=window)
        context.add(0, "user", "hello")
        context.add(0, "assistant", "hi")
        assert context.messages(0) == []

def test_a_saved_context_with_a_wrongly_typed_field_is_dropped_not_crashed(tmp_path):
    # _load must survive any unreadable saved shape: a JSON value of the wrong type (a list wall) raised
    # TypeError out of messages() later, on the first prompt after a restart.
    (tmp_path / bot.STATE_FILE).write_text('{"7": {"wall": ["not", "a string"], "pending": [], "recent": []}}',
                                          encoding="utf-8")
    context = bot.ChatContext(state_dir=tmp_path)
    assert context.messages(7) == [] and context.wall(7) == ""


def test_a_saved_turn_that_is_not_a_role_content_dict_is_dropped_not_crashed(tmp_path):
    # The entry's lists can hold junk too: a saved turn that is a list or None raised ValueError or
    # TypeError out of messages() on the first prompt, so _load checks every turn, not only the entry.
    for bad in (["hello"], [None], [{"role": 7, "content": "x"}], [{"role": "user", "content": None}]):
        (tmp_path / bot.STATE_FILE).write_text(json.dumps({"7": {"wall": "", "pending": [], "recent": bad}}),
                                              encoding="utf-8")
        context = bot.ChatContext(state_dir=tmp_path)
        assert context.messages(7) == []
    (tmp_path / bot.STATE_FILE).write_text(
        json.dumps({"7": {"wall": "", "pending": [["x"]], "recent": [{"role": "user", "content": "ok"}]}}),
        encoding="utf-8")
    assert bot.ChatContext(state_dir=tmp_path).messages(7) == []


def test_reset_clears_one_chat_and_leaves_the_others(tmp_path):
    context = bot.ChatContext(max_messages=4, state_dir=tmp_path)
    context.add(7, "user", "keep me")
    context.add(8, "user", "drop me")
    context.reset(8)
    assert [m["content"] for m in context.messages(7)] == ["keep me"]
    assert context.messages(8) == []


def test_a_failed_generation_sends_nothing_logs_no_text_and_the_bot_carries_on(capsys):
    def flaky(chat_id, messages):
        if messages[-1]["content"] == "P1: secret boom":
            raise ValueError("synthetic failure")
        return "fine"

    with FakeTelegram([update(1, OWNER, "secret boom"), update(2, OWNER, "next")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, flaky, max_rounds=2)
    assert sent == 1
    assert fake.sent == [(OWNER, "fine")]
    err = capsys.readouterr().err
    assert "ValueError" in err
    assert "secret boom" not in err


def test_the_real_reply_path_runs_base_plus_adapter_on_a_tiny_model(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from finest_tunes import train

    class Chars:
        eos_token_id = 0

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
            return "".join(m["content"] for m in messages) + "|"

        def encode(self, text, add_special_tokens=False):
            return [ord(c) % 60 + 1 for c in text]

        def decode(self, ids, skip_special_tokens=False):  # noqa: ARG002 -- the real call passes it
            return "".join(chr(97 + i % 26) for i in ids)

    model = train.tiny_model(64, seed=1)
    reply = bot.make_reply(Chars(), model, max_new_tokens=5)
    answer = reply(OWNER, [{"role": "user", "content": "hello"}])
    assert isinstance(answer, str) and len(answer) <= 5



def test_the_bot_renders_the_incoming_text_the_way_training_renders_the_other_party():
    # the bot's prompt for an incoming message is the context training would build for the owner's reply to it
    from datetime import datetime

    from finest_tunes import builder, prepare

    stamp = datetime(2026, 1, 1)
    history = (builder.Turn("P1", "are you coming"), builder.Turn(builder.OWNER, "maybe"))
    seen = []

    def record(chat_id, messages):
        seen.append(messages)
        return "ok"

    class Api:
        def send_message(self, chat_id, text):
            pass

    context = bot.ChatContext()
    for turn in history:
        if turn.speaker == builder.OWNER:
            context.add(OWNER, "assistant", turn.text)
        else:
            context.add(OWNER, "user", prepare.speaker_content(turn.speaker, turn.text))
    bot.handle_update(update(1, OWNER, "yes"), OWNER, Api(), record, context)
    training = builder.Example(OWNER, history + (builder.Turn("P1", "yes"),), ("reply",), stamp, stamp)
    assert seen[0] == prepare.messages_for(training)
    assert seen[0][-1] == {"role": "user", "content": "P1: yes"}


class _Body:
    """A stand-in for the urlopen response: a context manager whose read() returns the given bytes."""

    def __init__(self, raw: bytes):
        self._raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._raw


@pytest.mark.parametrize("raw", [
    b"<html>502 bad gateway</html>",  # a non-JSON body
    b'{"ok": true}',  # ok, but no result
    b"[]",  # a JSON list, not an object
    b'"ok"',  # a JSON string
    b"null",  # JSON null
])
def test_a_malformed_api_reply_does_not_kill_the_poller(monkeypatch, raw):
    """Row 4.1 evaluator probe: getUpdates replies that are not the expected object must not stop run_polling."""
    bodies = [raw, json.dumps({"ok": True, "result": []}).encode("utf-8")]
    monkeypatch.setattr(bot.urllib.request, "urlopen", lambda *a, **k: _Body(bodies.pop(0)))
    monkeypatch.setattr(bot.time, "sleep", lambda s: None)
    api = bot.TelegramAPI(TOKEN, api_root="http://127.0.0.1:9")
    sent = bot.run_polling(api, OWNER, lambda chat, msgs: "unused", max_rounds=2)
    assert sent == 0
    assert bodies == []  # both rounds were polled: the first failure did not end the loop


# Row 4.1 evaluator probe: a result that is not a list (a number or null) must not kill run_polling.
@pytest.mark.parametrize("raw", [b'{"ok": true, "result": 5}', b'{"ok": true, "result": null}'])
def test_gap_a_non_list_result_does_not_kill_the_poller(monkeypatch, raw):
    bodies = [raw, json.dumps({"ok": True, "result": []}).encode("utf-8")]
    monkeypatch.setattr(bot.urllib.request, "urlopen", lambda *a, **k: _Body(bodies.pop(0)))
    monkeypatch.setattr(bot.time, "sleep", lambda s: None)
    api = bot.TelegramAPI(TOKEN, api_root="http://127.0.0.1:9")
    assert bot.run_polling(api, OWNER, lambda chat, msgs: "unused", max_rounds=2) == 0
    assert bodies == []


def test_a_malformed_send_reply_does_not_stop_the_owner_reply_loop(monkeypatch):
    """A sendMessage that gets a non-JSON body raises RuntimeError from the API, and the poller carries on."""
    updates = [{"update_id": 5, "message": {"from": {"id": OWNER}, "chat": {"id": 7, "type": "private"},
                                            "text": "hi"}}]
    replies = [json.dumps({"ok": True, "result": updates}).encode("utf-8"), b"<html>oops</html>",
               json.dumps({"ok": True, "result": []}).encode("utf-8")]
    ok = json.dumps({"ok": True, "result": True}).encode("utf-8")  # the typing action's reply, sent while generating

    def fake_urlopen(url, *a, **k):
        if url.endswith("/sendChatAction"):
            return _Body(ok)
        return _Body(replies.pop(0))

    monkeypatch.setattr(bot.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(bot.time, "sleep", lambda s: None)
    api = bot.TelegramAPI(TOKEN, api_root="http://127.0.0.1:9")
    assert bot.run_polling(api, OWNER, lambda chat, msgs: "answer", max_rounds=2) == 0
    assert replies == []


def test_the_owner_is_told_the_clone_is_ready_with_fixed_text_before_polling():
    with FakeTelegram([update(1, OWNER, "hello")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.announce_ready(api, OWNER) is True
        assert fake.sent == [(OWNER, bot.READY_TEXT)]  # the first message the owner gets: fixed text only
        assert fake.calls == ["sendMessage"]  # no getUpdates before the ready message
        assert bot.run_polling(api, OWNER, stand_in, max_rounds=2) == 1
    assert fake.sent[0] == (OWNER, bot.READY_TEXT)


def test_a_refused_ready_message_logs_the_status_only_and_the_bot_still_polls(capsys):
    import urllib.error

    with FakeTelegram([update(1, OWNER, "hello")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)

        real_send = api.send_message

        def refused(chat_id, text):
            if text == bot.READY_TEXT:  # only the ready message is refused; the owner's reply goes through
                raise urllib.error.HTTPError("https://example.invalid", 403, "Forbidden", {}, None)
            real_send(chat_id, text)

        api.send_message = refused
        assert bot.announce_ready(api, OWNER) is False
        assert bot.run_polling(api, OWNER, stand_in, max_rounds=2) == 1  # polling is not stopped by the refusal
    assert fake.sent == [(OWNER, "answer to 9 characters")]  # "P1: hello" is 9 characters
    err = capsys.readouterr().err
    assert "HTTP 403" in err
    assert TOKEN not in err


class _Ids:
    """A stand-in for a model's parameters() and generate(): returns the prompt plus a fixed run of new ids."""

    def __init__(self, new_ids):
        self.new_ids = new_ids
        self.seen = None

    def parameters(self):
        import torch

        yield torch.zeros(1)

    def generate(self, input_ids, attention_mask, **kwargs):  # noqa: ARG002
        import torch

        self.seen = kwargs
        return torch.cat([input_ids, torch.tensor([self.new_ids], dtype=torch.long)], dim=1)


class _Tok:
    eos_token_id = 9
    pad_token_id = 0
    unk_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):  # noqa: ARG002
        return "p"

    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        return [3, 4]

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 9}.get(token, 0)

    def decode(self, ids, skip_special_tokens=False):  # noqa: ARG002
        # 5 and 6 decode as the think tags the strip regex looks for; other ids as "<N>".
        text = {5: "<think>", 6: "</think>"}
        return "".join(text.get(i, f"<{i}>") for i in ids)


def test_the_reply_stops_at_the_chat_end_and_drops_a_leading_empty_think_block():
    pytest.importorskip("torch")
    # ids 5 and 6 are the stand-in for "<think>" and "</think>" text, then the answer 7, then the chat end 9.
    model = _Ids([5, 6, 7, 9, 8, 8])
    reply = bot.make_reply(_Tok(), model, max_new_tokens=8)
    assert reply(OWNER, [{"role": "user", "content": "x"}]) == "<7>"  # nothing after the chat end is kept
    assert model.seen["do_sample"] is True
    assert model.seen["top_k"] == bot.SAMPLE_TOP_K and model.seen["top_p"] == bot.SAMPLE_TOP_P
    assert model.seen["eos_token_id"] == [9]
    assert model.seen["max_new_tokens"] == 8


def test_the_reply_drops_the_leading_empty_think_block_of_the_template_text():
    pytest.importorskip("torch")
    assert bot._LEADING_EMPTY_THINK.sub("", "<think>\n\n</think>\n\nhello").strip() == "hello"
    assert bot._LEADING_EMPTY_THINK.sub("", "hello <think>x</think>").strip() == "hello <think>x</think>"



def test_a_long_reply_is_sent_as_several_messages_none_over_the_telegram_limit():
    long_text = " ".join(f"word{i}" for i in range(1500))  # about 12000 characters, spaces between words
    with FakeTelegram([update(1, OWNER, "tell me a long story")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, lambda chat, msgs: long_text, max_rounds=2)
    assert sent == 1
    chunks = [text for _, text in fake.sent]
    assert len(chunks) >= 3
    assert all(len(c) <= 4096 for c in chunks)
    assert " ".join(chunks).split() == long_text.split()  # nothing lost or duplicated at the cuts


def test_split_for_telegram_keeps_short_text_whole_and_cuts_long_text_at_a_space():
    assert bot.split_for_telegram("short") == ["short"]
    assert bot.split_for_telegram("a b c", limit=3) == ["a b", "c"]
    assert bot.split_for_telegram("x" * 10, limit=4) == ["xxxx", "xxxx", "xx"]  # no space: a hard cut


def test_split_for_telegram_keeps_text_exactly_at_the_limit_whole():
    # while len(rest) > limit: a text exactly at the limit is one message, never split in two
    assert bot.split_for_telegram("ab cd", limit=5) == ["ab cd"]
    assert bot.split_for_telegram("abc ", limit=3) == ["abc"]  # the tail is empty: no empty message is appended


def test_split_for_telegram_never_sends_an_empty_chunk():
    # a space at index 0 is not a cut: it would append an empty chunk (Telegram rejects an empty message)
    chunks = bot.split_for_telegram(" abcdef", limit=3)
    assert chunks == [" ab", "cde", "f"]
    assert all(chunks)


def test_the_reply_uses_the_chosen_sampling_and_a_high_cap_and_says_how_it_ended(capsys):
    pytest.importorskip("torch")
    model = _Ids([7, 9, 8])
    reply = bot.make_reply(_Tok(), model)
    assert reply(OWNER, [{"role": "user", "content": "x"}]) == "<7>"
    assert model.seen["temperature"] == 0.7 and model.seen["top_p"] == 0.9
    assert model.seen["repetition_penalty"] == 1.1 and model.seen["no_repeat_ngram_size"] == 3
    assert model.seen["max_new_tokens"] == bot.MAX_NEW_TOKENS == 512
    assert "ended by stop" in capsys.readouterr().err


def test_clean_reply_drops_speaker_labels_and_a_leading_echo_of_the_incoming_text():
    # operator #126: the model repeated the incoming text, sometimes with a "P1:" label in front of it
    assert bot.clean_reply("lol! how are you?", "lol! how are you?") == ""
    assert bot.clean_reply("P1: lol! how are you?", "lol! how are you?") == ""
    assert bot.clean_reply("lol! how are you? Fine, and you", "lol! how are you?") == "Fine, and you"
    assert bot.clean_reply("LOL! HOW ARE YOU?\nFine", "lol! how are you?") == "Fine"
    assert bot.clean_reply("P1: P2: sure", "anything else") == "sure"
    assert bot.clean_reply("I am not repeating you", "lol! how are you?") == "I am not repeating you"


def test_an_echo_only_reply_sends_nothing_and_a_clean_one_is_sent_once(monkeypatch):
    replies = iter(["lol! how are you?", "Fine, and you?"])
    with FakeTelegram([update(1, OWNER, "lol! how are you?"), update(2, OWNER, "how are you?")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, lambda c, m: next(replies), max_rounds=2)
    assert sent == 1
    assert fake.sent == [(OWNER, "Fine, and you?")]  # exactly one message for one incoming message


def test_reset_sends_one_confirmation_line_only():
    with FakeTelegram([update(1, OWNER, "/reset")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert fake.sent == [(OWNER, "context cleared")]


def test_the_chat_shows_typing_while_a_slow_reply_is_generated(monkeypatch):
    monkeypatch.setattr(bot, "TYPING_INTERVAL_SECONDS", 0.01)
    with FakeTelegram([update(1, OWNER, "are you coming tonight")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)

        def slow(chat_id, messages):
            import time as _time
            _time.sleep(0.1)
            return "yes"

        bot.run_polling(api, OWNER, slow, max_rounds=2)
    assert fake.calls.count("sendChatAction") >= 2
    assert fake.sent == [(OWNER, "yes")]


def test_a_failed_typing_action_does_not_stop_the_reply(monkeypatch):
    monkeypatch.setattr(bot, "TYPING_INTERVAL_SECONDS", 0.01)

    class Api:
        def __init__(self):
            self.sent = []

        def send_chat_action(self, chat_id, action="typing"):
            raise RuntimeError("telegram sendChatAction failed")

        def send_message(self, chat_id, text):
            self.sent.append((chat_id, text))

    api = Api()
    assert bot.handle_update(update(1, OWNER, "hi"), OWNER, api, stand_in)
    assert api.sent == [(OWNER, "answer to 6 characters")]  # "P1: hi"


class _FakeLlama:
    """A stand-in llama.cpp /completion server that streams the given pieces as SSE, then a final stop event."""

    def __init__(self, pieces, *, final=None):
        self.pieces = pieces
        self.final = final or {"stop": True, "stop_type": "eos", "tokens_predicted": len(pieces)}
        self.bodies = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                outer.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in outer.pieces:
                    self.wfile.write(b"data: " + json.dumps({"content": piece, "stop": False}).encode() + b"\n\n")
                self.wfile.write(b"data: " + json.dumps({"content": "", **outer.final}).encode() + b"\n\n")

            def log_message(self, *args):  # noqa: ARG002
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def test_the_llama_path_sends_the_same_ids_as_the_transformers_path_and_returns_the_reply(capsys):
    with _FakeLlama(["<think>", "</think>", " hi", " there"]) as fake:
        reply = bot.make_llama_reply(_Tok(), fake.url)
        assert reply(OWNER, [{"role": "user", "content": "x"}]) == "hi there"
    body = fake.bodies[0]
    assert body["prompt"] == [3, 4]  # the ids make_reply would feed the model
    assert body["stop"] == [bot.CHAT_END] and body["stream"] is True and body["cache_prompt"] is True
    assert body["top_k"] == bot.SAMPLE_TOP_K and body["top_p"] == bot.SAMPLE_TOP_P
    assert body["n_predict"] == bot.MAX_NEW_TOKENS
    err = capsys.readouterr().err
    assert "ended by stop" in err and " hi" not in err  # the log has the length and the end reason, never the text


def test_the_llama_reply_cuts_at_the_chat_end_text_if_the_server_returns_it():
    with _FakeLlama(["answer", bot.CHAT_END, " after"]) as fake:
        reply = bot.make_llama_reply(_Tok(), fake.url)
        assert reply(OWNER, [{"role": "user", "content": "x"}]) == "answer"


def test_the_llama_reply_reads_stop_type_so_an_end_of_turn_is_not_logged_as_a_cap(capsys):
    # llama-server b12723+ sends stop_type (eos | word | limit), not stopped_eos / stopped_word.
    with _FakeLlama(["hi"], final={"stop": True, "stop_type": "word", "tokens_predicted": 1}) as fake:
        bot.make_llama_reply(_Tok(), fake.url)(OWNER, [{"role": "user", "content": "x"}])
    assert "ended by stop" in capsys.readouterr().err
    with _FakeLlama(["hi"], final={"stop": True, "stop_type": "limit", "tokens_predicted": 1}) as fake:
        bot.make_llama_reply(_Tok(), fake.url)(OWNER, [{"role": "user", "content": "x"}])
    assert "ended by cap" in capsys.readouterr().err


def test_the_llama_reply_stops_at_the_wall_clock_and_says_so(monkeypatch, capsys):
    monkeypatch.setattr(bot, "REPLY_WALL_SECONDS", 0)
    final = {"stop": False}  # the server would go on; the bot must stop first
    with _FakeLlama(["one", " two", " three"], final=final) as fake:
        reply = bot.make_llama_reply(_Tok(), fake.url)
        assert reply(OWNER, [{"role": "user", "content": "x"}]) == "one"
    assert "ended by time" in capsys.readouterr().err


def test_the_llama_url_flag_is_optional_and_the_adapter_is_required_without_it(monkeypatch, capsys):
    monkeypatch.setenv("FT_BOT_TOKEN", TOKEN)
    with pytest.raises(SystemExit):
        bot.main(["--owner-id", "1", "--base", "/nonexistent"])
    assert "--adapter is required" in capsys.readouterr().err


def _wall_summarizer(calls):
    def summarize(chat_id, prior, batch):
        calls.append((prior, [m["content"] for m in batch]))
        return f"wall {len(calls)} over {len(batch)} turns"

    return summarize


def test_the_wall_folds_every_ten_evicted_turns_and_the_next_prompt_sees_it(tmp_path):
    calls = []
    seen = []

    def record(chat_id, messages):
        seen.append(messages)
        return "ok"

    context = bot.ChatContext(max_messages=2, summarize=_wall_summarizer(calls), state_dir=tmp_path)
    updates = [update(i, OWNER, f"m{i}") for i in range(1, 13)]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, record, max_rounds=2, context=context)
    # 12 turns in, 24 messages (user + bot each): 22 evicted, so one fold of the first 10 evicted turns happened
    assert len(calls) == 2
    assert calls[0][0] == ""  # the first wall has no prior wall
    assert calls[1][0].startswith("wall 1")  # the next fold builds on the wall before it
    assert len(calls[0][1]) == 10
    last_prompt = seen[-1]
    assert last_prompt[0]["role"] == "system" and "wall 2" in last_prompt[0]["content"]
    assert last_prompt[-1]["content"] == "P1: m12"


def test_the_summary_turns_do_not_appear_in_the_prompt_when_there_is_no_summarizer():
    lengths = []

    def record(chat_id, messages):
        lengths.append(len(messages))
        return "ok"

    updates = [update(i, OWNER, f"m{i}") for i in range(1, 30)]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, record, max_rounds=2, context=bot.ChatContext(max_messages=4))
    assert max(lengths) == 5


def test_a_failed_summary_keeps_the_pending_turns_for_the_next_try(tmp_path):
    attempts = []

    def flaky(chat_id, prior, batch):
        attempts.append(len(batch))
        if len(attempts) == 1:
            raise RuntimeError("summariser down")
        return "later wall"

    context = bot.ChatContext(max_messages=1, summarize=flaky, state_dir=tmp_path)
    for i in range(1, 13):
        context.add(OWNER, "user", f"m{i}")
    with pytest.raises(RuntimeError):
        context.fold(OWNER)
    assert context.fold(OWNER) is True
    assert attempts == [11, 11]  # the fold takes every pending turn
    assert context.wall(OWNER) == "later wall"


def test_the_conversation_survives_a_restart_and_is_saved_mode_600(tmp_path):
    summarize = _wall_summarizer([])
    first = bot.ChatContext(max_messages=3, summarize=summarize, state_dir=tmp_path)
    for i in range(1, 16):
        first.add(OWNER, "user", f"m{i}")
    first.fold(OWNER)
    second = bot.ChatContext(max_messages=3, summarize=summarize, state_dir=tmp_path)
    assert second.wall(OWNER) == first.wall(OWNER) != ""
    assert [m["content"] for m in second.messages(OWNER)][-3:] == ["m13", "m14", "m15"]
    state = tmp_path / bot.STATE_FILE
    assert state.stat().st_mode & 0o777 == 0o600


def test_clear_and_reset_wipe_the_wall_and_wall_shows_it(tmp_path):
    calls = []
    context = bot.ChatContext(max_messages=1, summarize=_wall_summarizer(calls), state_dir=tmp_path)
    for i in range(1, 13):
        context.add(OWNER, "user", f"m{i}")
    context.fold(OWNER)
    with FakeTelegram([update(1, OWNER, "/wall"), update(2, OWNER, "/clear"), update(3, OWNER, "/wall")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, lambda c, m: "ok", max_rounds=2, context=context)
    assert fake.sent[0] == (OWNER, "wall 1 over 11 turns")
    assert (OWNER, "context cleared") in fake.sent
    assert context.messages(OWNER) == []
    assert context.wall(OWNER) == ""
    second = bot.ChatContext(max_messages=1, summarize=_wall_summarizer(calls), state_dir=tmp_path)
    assert second.messages(OWNER) == []


def test_a_multi_turn_conversation_keeps_every_turn_in_order_across_folds_and_a_restart(tmp_path):
    """A conversation is not lost: each prompt holds the wall, then the older turns, then the newest, in order."""
    folded = []

    def summarize(chat_id, prior, batch):  # noqa: ARG001
        folded.append([m["content"] for m in batch])
        return f"wall {len(folded)}"

    prompts = []

    def record(chat_id, messages):  # noqa: ARG001
        prompts.append([m["content"] for m in messages])
        return f"r{len(prompts)}"

    class Api:
        def send_message(self, chat_id, text):  # noqa: ARG001
            pass

        def send_chat_action(self, chat_id, action="typing"):  # noqa: ARG001
            pass

    def send(context, i):
        upd = {"message": {"from": {"id": OWNER}, "chat": {"id": OWNER, "type": "private"}, "text": f"m{i}"}}
        assert bot.handle_update(upd, OWNER, Api(), record, context) is True

    context = bot.ChatContext(max_messages=4, summarize=summarize, state_dir=tmp_path)
    for i in range(1, 21):
        send(context, i)
    # 20 turns in, 40 messages: 36 evicted, folded 10 at a time, 6 still pending, 4 verbatim.
    assert [len(b) for b in folded] == [10, 10, 10]
    assert len(context._chat(OWNER)["pending"]) == 6

    restarted = bot.ChatContext(max_messages=4, summarize=summarize, state_dir=tmp_path)
    send(restarted, 21)
    last = prompts[-1]
    # the wall comes first as a system turn, then pending + verbatim turns oldest first, then the new message
    assert last[0] == "Summary of the earlier conversation with this person (written by you, for you):\nwall 3"
    turns = last[1:]
    assert turns[-1] == "P1: m21"
    # Every user turn in the prompt appears exactly once, in order, and ends with the new message.
    users = [t for t in turns if t.startswith("P1: ")]
    numbers = [int(t.split("m")[-1]) for t in users]
    assert numbers == list(range(numbers[0], numbers[0] + len(numbers))) and numbers[-1] == 21
    # No turn is lost: the folded batches plus the prompt's turns are the whole conversation, in order.
    all_turns = [t for batch in folded for t in batch] + turns
    expected = [t for i in range(1, 21) for t in (f"P1: m{i}", f"r{i}")]  # r21 exists only after this prompt
    assert all_turns == expected + ["P1: m21"]


class _Words:
    """Each message renders as its words, one token per word; the template adds no tokens. Tokens are word codes."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):  # noqa: ARG002
        return " ".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        return [_code(w) for w in text.split()]


def _code(word: str) -> int:
    if word == "wall" or word == "w":
        return 1 if word == "wall" else 2
    if word[:1] == "t" and word[1:].isdigit():
        return 100 + int(word[1:])
    return 3


def test_a_long_chat_drops_the_oldest_whole_turns_and_keeps_the_wall_and_the_last_turns():
    # 50 turns of 60 words and a wall: about 3000 tokens, the window is 1000.
    turns = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"t{i} " + "w " * 59} for i in range(50)]
    messages = [{"role": "system", "content": "wall " + "w " * 20}] + turns
    ids = bot.prompt_ids(_Words(), messages, 1000)
    assert len(ids) <= 1000
    assert ids[0] == _code("wall")  # the wall head is kept
    assert ids[-60:] == [_code("t49")] + [_code("w")] * 59  # the newest turn is whole at the end
    assert _code("t49") in ids and _code("t0") not in ids  # newest kept, oldest dropped


def test_a_prompt_that_fits_is_not_changed():
    messages = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hi"}]
    assert bot.prompt_ids(_Words(), messages, 100) == [_code("hello"), _code("there"), _code("hi")]


def test_a_single_turn_longer_than_the_window_loses_its_start_only_as_a_last_resort():
    messages = [{"role": "user", "content": " ".join(f"t{i}" for i in range(30))}]
    ids = bot.prompt_ids(_Words(), messages, 10)
    assert len(ids) == 10 and ids[-1] == _code("t29")


# Row 3.8: the mirror probe. /probe sends pool prompts one at a time; the owner's next message triggers a
# clone reply to that prompt alone, isolated from the real conversation; /skip records without generating.
def _probe_reply_fn(seen, answers):
    def reply(chat_id, messages):
        seen.append((chat_id, [dict(m) for m in messages]))
        return next(answers)
    return reply


def test_probe_sends_prompts_records_replies_and_never_touches_the_chat_context(tmp_path):
    seen = []
    reply = _probe_reply_fn(seen, iter(["first reply", "second reply"]))
    context = bot.ChatContext(state_dir=tmp_path / "state")
    context.add(OWNER, "user", "P1: real chat turn")
    probe = bot.ProbeSession(["pool one?", "pool two?"], state_dir=tmp_path / "probe")
    updates = [update(1, OWNER, "/probe"), update(2, OWNER, "go"), update(3, OWNER, "again")]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, reply, max_rounds=2, context=context, probe=probe)
    assert fake.sent == [(OWNER, "pool one?"), (OWNER, "first reply"), (OWNER, "pool two?"),
                         (OWNER, "second reply"), (OWNER, "probe finished: 2 answered, 0 skipped of 2")]
    # each generation saw only its pool prompt (labelled as training renders it), never the real context
    assert seen == [(OWNER, [{"role": "user", "content": "P1: pool one?"}]),
                    (OWNER, [{"role": "user", "content": "P1: pool two?"}])]
    assert context.messages(OWNER) == [{"role": "user", "content": "P1: real chat turn"}]
    assert (tmp_path / "probe" / "probe.json").stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "probe").stat().st_mode & 0o777 == 0o700


def test_probe_skip_records_without_generating_and_done_ends_the_run(tmp_path):
    seen = []
    reply = _probe_reply_fn(seen, iter(["unused"]))
    probe = bot.ProbeSession(["pool one?", "pool two?"], state_dir=tmp_path / "probe")
    updates = [update(1, OWNER, "/probe"), update(2, OWNER, "/skip"), update(3, OWNER, "/probe done")]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, reply, max_rounds=2, probe=probe)
    assert fake.sent == [(OWNER, "pool one?"), (OWNER, "pool two?"),
                         (OWNER, "probe finished: 0 answered, 1 skipped of 2")]
    assert seen == []  # skipping and ending never generate
    assert probe.records == [{"prompt": "pool one?", "reply": None, "skipped": True}]
    assert not probe.active


def test_probe_without_a_pending_prompt_tells_the_owner_and_generates_nothing():
    seen = []
    reply = _probe_reply_fn(seen, iter(["unused"]))
    probe = bot.ProbeSession([])
    with FakeTelegram([update(1, OWNER, "/probe"), update(2, OWNER, "/skip")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, reply, max_rounds=2, probe=probe)
    assert fake.sent == [(OWNER, "probe finished: 0 answered, 0 skipped of 0"),
                         (OWNER, "no probe prompt pending")]
    assert seen == []


def test_a_stranger_gets_no_probe_prompt_or_reply():
    seen = []
    reply = _probe_reply_fn(seen, iter(["unused"]))
    probe = bot.ProbeSession(["pool one?"])
    with FakeTelegram([update(1, OTHER, "/probe"), update(2, OTHER, "go")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, reply, max_rounds=2, probe=probe)
    assert fake.sent == []
    assert seen == []
    assert probe.records == [] and not probe.active


def test_a_failed_probe_generation_leaves_the_prompt_pending_for_the_next_message():
    calls = []

    def flaky(chat_id, messages):
        calls.append(messages)
        if len(calls) == 1:
            raise RuntimeError("synthetic boom")
        return "recovered reply"

    probe = bot.ProbeSession(["pool one?"])
    updates = [update(1, OWNER, "/probe"), update(2, OWNER, "go"), update(3, OWNER, "again")]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, flaky, max_rounds=2, probe=probe)
    assert fake.sent == [(OWNER, "pool one?"), (OWNER, "recovered reply"),
                         (OWNER, "probe finished: 1 answered, 0 skipped of 1")]
    assert probe.records == [{"prompt": "pool one?", "reply": "recovered reply", "skipped": False}]


def test_the_probe_resumes_after_a_restart_and_a_corrupt_state_starts_empty(tmp_path):
    probe_dir = tmp_path / "probe"
    first = bot.ProbeSession(["pool one?", "pool two?"], state_dir=probe_dir)
    assert first.start() == "pool one?"
    assert first.record_reply("first reply") == "pool two?"
    resumed = bot.ProbeSession(["pool one?", "pool two?"], state_dir=probe_dir)
    assert resumed.active and resumed.pending == "pool two?"
    assert resumed.records == [{"prompt": "pool one?", "reply": "first reply", "skipped": False}]
    (probe_dir / "probe.json").write_text('{"index": 9}', encoding="utf-8")
    corrupt = bot.ProbeSession(["pool one?"], state_dir=probe_dir)
    assert corrupt.records == [] and corrupt.pending is None and not corrupt.active


def test_a_saved_probe_state_with_a_wrong_field_type_starts_empty(tmp_path):
    # int() and bool() would accept these: 1.9 truncates to 1 with a matching record count, "false"
    # reads as active, and a skipped string agrees with a null reply. Each is a corrupt file.
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    state = probe_dir / bot.PROBE_FILE
    good_record = {"prompt": "pool one?", "reply": None, "skipped": True}
    for raw in ({"index": 1.9, "pending": None, "active": False, "records": [good_record]},
                {"index": 0, "pending": None, "active": "false", "records": []},
                {"index": 1, "pending": None, "active": False,
                 "records": [{"prompt": "pool one?", "reply": None, "skipped": "yes"}]}):
        state.write_text(json.dumps(raw), encoding="utf-8")
        probe = bot.ProbeSession(["pool one?", "pool two?"], state_dir=probe_dir)
        assert probe.records == [] and probe.pending is None and not probe.active, raw


def test_probe_commands_stay_inert_without_a_probe_session():
    with FakeTelegram([update(1, OWNER, "/probe"), update(2, OWNER, "/skip")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, stand_in, max_rounds=2)
    assert fake.sent == [(OWNER, "answer to 10 characters"), (OWNER, "answer to 9 characters")]


# Row 7.1: drafts allowlist starts empty, owner-only commands change it, stored mode 600 with ids
# only; an unlisted chat never produces a draft (reply fn never called), a listed one does.
def _synthetic_peer_ids():
    import pathlib

    path = pathlib.Path(__file__).parent.parent / "examples" / "simple_dialogs" / "export.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return [c["peer_id"] for c in data["chats"]]


def test_drafts_allowlist_starts_empty_and_owner_commands_change_it(tmp_path):
    unlisted, listed = _synthetic_peer_ids()[0], _synthetic_peer_ids()[-1]
    drafts = bot.DraftAllowlist(state_dir=tmp_path / "drafts")
    assert drafts.list() == []
    assert unlisted not in drafts and listed not in drafts
    updates = [update(1, OWNER, f"/drafts add {listed}"), update(2, OWNER, "/drafts list"),
               update(3, OWNER, f"/drafts add {listed}"), update(4, OWNER, f"/drafts remove {listed}")]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, stand_in, max_rounds=2, drafts=drafts)
    assert fake.sent == [(OWNER, f"drafts: {listed} added"), (OWNER, f"drafts allowlist: {listed}"),
                         (OWNER, f"drafts: {listed} already listed"), (OWNER, f"drafts: {listed} removed")]
    assert drafts.list() == []


def test_a_stranger_cannot_change_or_list_the_drafts_allowlist(tmp_path):
    target = _synthetic_peer_ids()[0]
    drafts = bot.DraftAllowlist(state_dir=tmp_path / "drafts")
    updates = [update(1, OTHER, f"/drafts add {target}"), update(2, OTHER, "/drafts list")]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        sent = bot.run_polling(api, OWNER, stand_in, max_rounds=2, drafts=drafts)
    assert sent == 0
    assert fake.sent == []
    assert drafts.list() == []


def test_the_drafts_allowlist_is_saved_mode_600_as_ids_only_and_survives_a_restart(tmp_path):
    target = _synthetic_peer_ids()[0]
    drafts = bot.DraftAllowlist(state_dir=tmp_path / "drafts")
    assert drafts.add(target) is True
    assert drafts.add(target) is False
    state = tmp_path / "drafts" / bot.DRAFTS_FILE
    assert state.stat().st_mode & 0o777 == 0o600
    raw = json.loads(state.read_text(encoding="utf-8"))
    assert raw == {"chat_ids": [target]}  # ids only: no message text, names or tokens
    assert bot.DraftAllowlist(state_dir=tmp_path / "drafts").list() == [target]
    assert drafts.remove(target) is True
    assert drafts.remove(target) is False
    assert bot.DraftAllowlist(state_dir=tmp_path / "drafts").list() == []


def test_a_corrupt_drafts_allowlist_starts_empty(tmp_path):
    drafts_dir = tmp_path / "drafts"
    drafts_dir.mkdir()
    (drafts_dir / bot.DRAFTS_FILE).write_text("not json", encoding="utf-8")
    assert bot.DraftAllowlist(state_dir=drafts_dir).list() == []


def test_a_saved_allowlist_with_a_boolean_entry_starts_empty(tmp_path):
    # JSON true is a bool, which isinstance(i, int) accepts: it must not become chat id 1
    drafts_dir = tmp_path / "drafts"
    drafts_dir.mkdir()
    (drafts_dir / bot.DRAFTS_FILE).write_text(json.dumps({"chat_ids": [True, 12345]}), encoding="utf-8")
    assert bot.DraftAllowlist(state_dir=drafts_dir).list() == []



def test_draft_book_drop_reports_whether_the_draft_existed():
    book = bot.DraftBook()
    draft_id = book.add(12345, "text")
    assert book.drop(draft_id) is True
    assert book.drop(draft_id) is False

def test_an_unlisted_chat_never_produces_a_draft_and_a_listed_one_does(tmp_path):
    unlisted, listed = _synthetic_peer_ids()[0], _synthetic_peer_ids()[-1]
    calls = []

    def reply(chat_id, messages):
        calls.append(chat_id)
        return "a draft reply"

    drafts = bot.DraftAllowlist(state_dir=tmp_path / "drafts")
    messages = [{"role": "user", "content": "hello there"}]
    assert bot.maybe_draft(drafts, unlisted, messages, reply) is None
    assert calls == []  # generation is never invoked for an unlisted chat
    drafts.add(listed)
    assert bot.maybe_draft(drafts, listed, messages, reply) == "a draft reply"
    assert calls == [listed]
    drafts.remove(listed)
    assert bot.maybe_draft(drafts, listed, messages, reply) is None
    assert calls == [listed]



# Row 7.2: an incoming message from an allowlisted chat produces one draft, shown only to the
# owner in the clone bot with send/edit/skip buttons; no other recipient gets it.
def _callback(update_id, sender, data, chat=None, callback_id="cb1"):
    return {"update_id": update_id,
            "callback_query": {"id": callback_id, "from": {"id": sender},
                               "message": {"message_id": update_id, "chat": {"id": chat or OWNER, "type": "private"}},
                               "data": data}}


def test_a_listed_incoming_produces_one_draft_shown_only_to_the_owner_with_buttons(tmp_path):
    listed = _synthetic_peer_ids()[-1]
    calls = []

    def reply(chat_id, messages):
        calls.append(chat_id)
        return "sounds good"

    drafts = bot.DraftAllowlist(state_dir=tmp_path / "drafts")
    drafts.add(listed)
    book = bot.DraftBook()
    with FakeTelegram([]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        draft_id = bot.present_draft_for_incoming(api, OWNER, book, drafts, listed,
                                                  [{"role": "user", "content": "are you in?"}], reply)
    assert draft_id == 1 and calls == [listed]
    assert fake.sent == [(OWNER, f"draft for chat {listed}:\nsounds good")]  # owner only, never the source chat
    buttons = fake.markups[0]["inline_keyboard"][0]
    assert [b["text"] for b in buttons] == ["send", "edit", "skip"]
    assert [b["callback_data"] for b in buttons] == ["draft:send:1", "draft:edit:1", "draft:skip:1"]
    assert book.get(1) == {"chat_id": listed, "text": "sounds good", "state": "pending"}


def test_an_unlisted_incoming_produces_no_draft_no_generation_and_nothing_sent(tmp_path):
    unlisted = _synthetic_peer_ids()[0]
    calls = []
    drafts = bot.DraftAllowlist(state_dir=tmp_path / "drafts")
    book = bot.DraftBook()
    with FakeTelegram([]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.present_draft_for_incoming(api, OWNER, book, drafts, unlisted,
                                              [{"role": "user", "content": "hi"}],
                                              lambda c, m: calls.append(c) or "x") is None
    assert calls == [] and fake.sent == [] and len(book) == 0


def test_a_stranger_callback_gets_nothing_and_changes_nothing(tmp_path):
    listed = _synthetic_peer_ids()[-1]
    drafts = bot.DraftAllowlist(state_dir=tmp_path / "drafts")
    drafts.add(listed)
    book = bot.DraftBook()
    updates = [_callback(1, OTHER, "draft:skip:1"), _callback(2, OTHER, "draft:send:1")]
    with FakeTelegram([]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        draft_id = bot.present_draft(api, OWNER, book, listed, "private draft")
        fake.sent.clear()
        fake.markups.clear()
        for upd in updates:
            assert bot.handle_callback_query(upd, OWNER, api, book) is False
    assert draft_id == 1
    assert book.get(1) == {"chat_id": listed, "text": "private draft", "state": "pending"}
    assert fake.sent == [] and fake.callback_answers == []


def test_owner_skip_drops_the_draft_and_send_only_records_approval(tmp_path):
    listed = _synthetic_peer_ids()[-1]
    book = bot.DraftBook()
    with FakeTelegram([]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        first = bot.present_draft(api, OWNER, book, listed, "first draft")
        second = bot.present_draft(api, OWNER, book, listed, "second draft")
        fake.sent.clear()
        assert bot.handle_callback_query(_callback(1, OWNER, f"draft:skip:{first}"), OWNER, api, book) is True
        assert bot.handle_callback_query(_callback(2, OWNER, f"draft:send:{second}"), OWNER, api, book) is True
    assert book.get(first) is None
    assert book.get(second) == {"chat_id": listed, "text": "second draft", "state": "approved"}
    assert fake.sent == []  # approval sends nothing anywhere: row 7.3 owns the account send
    assert fake.callback_answers == [("cb1", "draft skipped"), ("cb1", "draft approved")]


def test_owner_edit_replaces_the_draft_text_and_represents_it(tmp_path):
    listed = _synthetic_peer_ids()[-1]
    book = bot.DraftBook()
    context = bot.ChatContext()
    updates = [_callback(1, OWNER, "draft:edit:1"), update(2, OWNER, "my edited wording")]
    with FakeTelegram(updates) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        draft_id = bot.present_draft(api, OWNER, book, listed, "original draft")
        fake.sent.clear()
        fake.markups.clear()
        bot.run_polling(api, OWNER, stand_in, max_rounds=2, context=context, draft_book=book)
    assert draft_id == 1
    draft = book.get(1)
    assert draft is not None and draft["text"] == "my edited wording" and draft["state"] == "pending"
    assert (OWNER, f"draft for chat {listed}:\nmy edited wording") in fake.sent
    assert fake.markups[-1]["inline_keyboard"][0][1]["callback_data"] == "draft:edit:1"


def test_a_failed_poll_waits_before_polling_again(monkeypatch):
    slept = []
    bodies = [b"not json", json.dumps({"ok": True, "result": []}).encode("utf-8")]
    monkeypatch.setattr(bot.urllib.request, "urlopen", lambda *a, **k: _Body(bodies.pop(0)))
    monkeypatch.setattr(bot.time, "sleep", slept.append)
    api = bot.TelegramAPI(TOKEN, api_root="http://127.0.0.1:9")
    assert bot.run_polling(api, OWNER, lambda chat, msgs: "unused", max_rounds=2) == 0
    assert slept == [5]  # a network or API error backs off; an immediate retry would hammer the API


def test_a_late_update_does_not_move_the_offset_back():
    # a server repeating an older update must not make the bot read the newer ones again
    with FakeTelegram([update(20, OWNER, "first"), update(7, OWNER, "stale")]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        bot.run_polling(api, OWNER, stand_in, max_rounds=3)
    assert fake.offsets == [0, 21, 21]


def test_a_draft_callback_outside_the_owner_chat_changes_nothing():
    # drafts are presented in the owner's own chat only: the same tap posted in another chat does nothing
    book = bot.DraftBook()
    draft_id = book.add(12345, "text")
    with FakeTelegram([]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.handle_callback_query(_callback(1, OWNER, f"draft:skip:{draft_id}", chat=777),
                                         OWNER, api, book) is False
    assert book.get(draft_id) is not None and fake.callback_answers == []


def test_a_callback_without_a_string_id_is_ignored():
    # answer_callback_query puts the id straight into the request: a non-string id is not a callback we can answer
    book = bot.DraftBook()
    draft_id = book.add(12345, "text")
    with FakeTelegram([]) as fake:
        api = bot.TelegramAPI(TOKEN, api_root=fake.root)
        assert bot.handle_callback_query(_callback(1, OWNER, f"draft:skip:{draft_id}", callback_id=None),
                                         OWNER, api, book) is False
    assert book.get(draft_id) is not None and fake.callback_answers == []



def test_the_prompt_history_is_a_copy_so_a_reply_fn_cannot_corrupt_the_context(tmp_path):
    # messages() hands out the prompt; a reply fn that edits it must not change what the next prompt sees.
    context = bot.ChatContext(max_messages=4, state_dir=tmp_path)
    context.add(7, "user", "original")
    prompt = context.messages(7)
    prompt[0]["content"] = "edited"
    prompt.append({"role": "user", "content": "injected"})
    assert context.messages(7) == [{"role": "user", "content": "original"}]
