import json
import stat
from pathlib import Path

import pytest

from finest_tunes import builder, prepare, reader

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "examples/telegram_desktop/result.json"
OWNER_ID = "user1000"


class ChatMLStandIn:
    """A stand-in for a chat tokenizer, written here so the gate needs no packages and no network.

    The template is a short ChatML-like format written in this file. Tokens are characters (one id per code point),
    so decoding a mask is exact and easy to check. The real tokenizer is exercised outside the gate.
    """

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        # like the real template: every assistant turn opens with the empty think block; the generation prompt
        # adds it only in non-thinking mode
        out = "".join(
            f"<|{m['role']}|>\n{prepare.NON_THINKING_OPEN if m['role'] == 'assistant' else ''}{m['content']}<|end|>\n"
            for m in messages
        )
        if add_generation_prompt:
            out += "<|assistant|>\n" + (prepare.NON_THINKING_OPEN if enable_thinking is False else "")
        return out

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class PrefixBreakingTokenizer(ChatMLStandIn):
    """A template that renders a different opening once the conversation has an assistant turn."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        text = super().apply_chat_template(messages, tokenize, add_generation_prompt, enable_thinking)
        if any(m["role"] == "assistant" for m in messages) and not add_generation_prompt:
            return "<|system|>\n" + text
        return text


def _examples():
    chats = reader.read_export_file(EXPORT)
    return chats, builder.build_examples(chats, OWNER_ID, context_turns=8, max_gap_seconds=6 * 3600)


def test_loss_mask_covers_only_the_owner_reply_on_token_ids():
    _, examples = _examples()
    tok = ChatMLStandIn()
    assert examples
    for e in examples:
        row = prepare.render_row(e, tok)
        mask = row.loss_mask
        assert len(mask) == len(row.input_ids)
        first = mask.index(1)
        # zeros, then ones to the end: the reply is a single contiguous suffix
        assert set(mask[:first]) == {0} and set(mask[first:]) == {1}
        reply = tok.decode(list(row.input_ids[first:]))
        assert reply == prepare.target_text(e) + "<|end|>\n"
        prompt = tok.decode(list(row.input_ids[:first]))
        assert prompt.endswith(prepare.NON_THINKING_OPEN)


def test_context_is_rendered_with_roles_and_labels_and_never_with_the_owner_label():
    _, examples = _examples()
    tok = ChatMLStandIn()
    rendered = [tok.decode(list(prepare.render_row(e, tok).input_ids)) for e in examples]
    assert any("<|user|>\nP1: " in r for r in rendered)
    # the owner is never labelled `me` in the prompt: owner context turns are plain assistant turns
    assert not any("me: " in r for r in rendered)


def test_prefix_mismatch_raises_instead_of_shifting_the_mask():
    _, examples = _examples()
    with pytest.raises(prepare.PrepareError, match="prefix"):
        prepare.render_row(next(e for e in examples if e.context), PrefixBreakingTokenizer())


def test_run_writes_split_files_with_counts_matching_the_split(tmp_path):
    chats, examples = _examples()
    manifest = prepare.run(
        EXPORT, tmp_path, OWNER_ID, ChatMLStandIn(), seed=1, held_out_fraction=0.5, held_out_chat_fraction=0.3
    )
    train_lines = (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
    held_lines = (tmp_path / "held_out.jsonl").read_text(encoding="utf-8").splitlines()
    assert manifest["train"]["examples"] == len(train_lines) > 0
    assert manifest["held_out"]["examples"] == len(held_lines) > 0
    assert manifest["examples_built"] == len(examples)
    assert len(train_lines) + len(held_lines) + manifest["dropped_straddling"] + manifest["dropped_control"] == len(
        examples
    )
    for line in train_lines[:5] + held_lines[:5]:
        rec = json.loads(line)
        assert set(rec) == {"input_ids", "loss_mask"}
        assert len(rec["input_ids"]) == len(rec["loss_mask"]) and 1 in rec["loss_mask"]


def test_run_output_is_private_and_holds_no_message_text(tmp_path):
    _, examples = _examples()
    prepare.run(EXPORT, tmp_path, OWNER_ID, ChatMLStandIn(), seed=1)
    for name in ("train.jsonl", "held_out.jsonl", "manifest.json"):
        mode = stat.S_IMODE((tmp_path / name).stat().st_mode)
        assert mode == 0o600, name
    # the manifest holds counts and lengths only, never a message text
    manifest_text = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    for e in examples[:20]:
        for t in e.target:
            assert t not in manifest_text


class SystemTurnTokenizer(ChatMLStandIn):
    """A template that writes a default system turn even with no messages; the reply shares a word with it."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        return "<|system|>\nYou are a helpful assistant.<|end|>\n" + super().apply_chat_template(
            messages, tokenize, add_generation_prompt, enable_thinking
        )


class EmptyRefusingTokenizer(ChatMLStandIn):
    """A template that cannot render an empty conversation at all."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        if not messages:
            raise ValueError("conversation must start with a user turn")
        return super().apply_chat_template(messages, tokenize, add_generation_prompt, enable_thinking)


def _empty_context_example(target):
    from datetime import datetime

    stamp = datetime(2026, 1, 1)
    return builder.Example(chat_id=1, context=(), target=(target,), first=stamp, last=stamp)


def test_empty_context_mask_covers_only_the_reply_even_when_template_text_shares_its_words():
    tok = SystemTurnTokenizer()
    row = prepare.render_row(_empty_context_example("helpful"), tok)
    masked = tok.decode([i for i, m in zip(row.input_ids, row.loss_mask, strict=True) if m])
    assert masked == "helpful<|end|>\n"
    prompt = tok.decode([i for i, m in zip(row.input_ids, row.loss_mask, strict=True) if not m])
    assert prompt == "<|system|>\nYou are a helpful assistant.<|end|>\n<|assistant|>\n" + prepare.NON_THINKING_OPEN


def test_empty_context_falls_back_to_a_unique_match_when_the_template_refuses_empty_conversations():
    tok = EmptyRefusingTokenizer()
    row = prepare.render_row(_empty_context_example("reply text"), tok)
    assert tok.decode([i for i, m in zip(row.input_ids, row.loss_mask, strict=True) if m]) == "reply text<|end|>\n"
    with pytest.raises(prepare.PrepareError, match="not unique"):
        prepare.render_row(_empty_context_example("end"), tok)


class NoThinkBlockTokenizer(ChatMLStandIn):
    """A template whose generation prompt ignores non-thinking mode: no empty think block to start the reply."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        return super().apply_chat_template(messages, tokenize, add_generation_prompt, enable_thinking=True)


def test_every_prompt_ends_with_the_empty_think_block_and_the_reply_follows_it():
    _, examples = _examples()
    tok = ChatMLStandIn()
    for e in examples:
        row = prepare.render_row(e, tok)
        first = row.loss_mask.index(1)
        assert tok.decode(list(row.input_ids[:first])).endswith(prepare.NON_THINKING_OPEN)
        assert tok.decode(list(row.input_ids[first:])).startswith(prepare.target_text(e))


def test_a_template_without_the_empty_think_block_is_refused():
    _, examples = _examples()
    with pytest.raises(prepare.PrepareError, match="think block") as info:
        prepare.render_row(examples[0], NoThinkBlockTokenizer())
    message = str(info.value)
    assert repr(prepare.NON_THINKING_OPEN) in message
    assert "letters masked" in message


class ControlAwareStandIn(ChatMLStandIn):
    """The stand-in with one special token: the private-use character U+E000 is an id the tokenizer reserves."""

    all_special_ids = [0xE000]
    added_tokens_decoder = {0xE000: "<control>"}


def test_an_example_whose_reply_holds_a_control_string_is_dropped_and_counted_not_scrubbed():
    _, examples = _examples()
    base = examples[0]
    stamp = base.first
    bad = builder.Example(base.chat_id, base.context, (base.target[0] + "\ue000",), stamp, stamp)
    kept, dropped = prepare.drop_control([base, bad], ControlAwareStandIn())
    assert dropped == 1 and kept == [base]
    # a tokenizer without special ids keeps everything: nothing is rewritten, the text is the owner's
    kept_plain, dropped_plain = prepare.drop_control([bad], ChatMLStandIn())
    assert dropped_plain == 0 and kept_plain == [bad]


def test_a_control_string_in_other_speakers_context_is_dropped_too():
    _, examples = _examples()
    base = next(e for e in examples if e.context)
    first = base.context[0]
    poisoned = builder.Turn(first.speaker, first.text + "\ue000")
    bad = builder.Example(base.chat_id, (poisoned,) + base.context[1:], base.target, base.first, base.last)
    kept, dropped = prepare.drop_control([bad], ControlAwareStandIn())
    assert dropped == 1 and kept == []


def test_max_lead_seconds_keeps_only_close_replies_and_is_recorded(tmp_path):
    full = prepare.run(EXPORT, tmp_path / "full", OWNER_ID, ChatMLStandIn(), seed=1)
    pairs = prepare.run(EXPORT, tmp_path / "pairs", OWNER_ID, ChatMLStandIn(), seed=1, max_lead_seconds=3000)
    assert full["max_lead_seconds"] is None
    assert pairs["max_lead_seconds"] == 3000
    assert 0 < pairs["examples_built"] < full["examples_built"]
    chats, examples = _examples()
    expected = builder.build_examples(chats, OWNER_ID, max_lead_seconds=3000)
    assert pairs["examples_built"] == len(expected)


class RecordingStandIn(ChatMLStandIn):
    """Records each template call, so the test can check the keyword arguments prepare passes to the template."""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        self.calls.append({"tokenize": tokenize, "add_generation_prompt": add_generation_prompt,
                           "enable_thinking": enable_thinking})
        return super().apply_chat_template(messages, tokenize, add_generation_prompt, enable_thinking)


def test_the_prompt_is_rendered_with_the_documented_non_thinking_arguments():
    # docs/recipe.md: the prompt is rendered with add_generation_prompt=True and enable_thinking=False.
    _, examples = _examples()
    tok = RecordingStandIn()
    prepare.render_row(examples[0], tok)
    prompt_calls = [c for c in tok.calls if c["add_generation_prompt"]]
    assert prompt_calls, "no prompt was rendered with a generation prompt"
    assert all(c["enable_thinking"] is False and c["tokenize"] is False for c in prompt_calls)


def test_identifiers_are_scrubbed_out_of_the_context_and_the_reply():
    stamp = _empty_context_example("x").first
    contact = builder.Turn("P1", "write to bob@example.com or +7 999 123-45-67")
    example = builder.Example(1, (contact, builder.Turn("me", "see https://example.com/a")),
                              ("my card 4111111111111111",), stamp, stamp)
    tok = ChatMLStandIn()
    row = prepare.render_row(example, tok)
    rendered = tok.decode(list(row.input_ids))
    assert "bob@example.com" not in rendered and "123-45-67" not in rendered
    assert "https://example.com/a" not in rendered and "4111111111111111" not in rendered
    assert "<EMAIL>" in rendered and "<PHONE>" in rendered and "<URL>" in rendered and "<CARD>" in rendered
    # the loss mask still covers exactly the scrubbed reply
    first = row.loss_mask.index(1)
    assert tok.decode(list(row.input_ids[first:])) == prepare.target_text(example) + "<|end|>\n"


def test_the_manifest_records_scrub_counts_per_kind_and_no_text(tmp_path):
    manifest = prepare.run(EXPORT, tmp_path, OWNER_ID, ChatMLStandIn(), seed=1)
    counts = manifest["scrub"]
    assert set(counts) == {"url", "email", "card", "phone", "handle"}
    assert all(isinstance(v, int) and v >= 0 for v in counts.values())
    # counts only: the manifest holds no message text
    text = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    _, examples = _examples()
    assert not any(t in text for e in examples for t in e.target)
