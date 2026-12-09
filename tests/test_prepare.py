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

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        out = "".join(f"<|{m['role']}|>\n{m['content']}<|end|>\n" for m in messages)
        if add_generation_prompt:
            out += "<|assistant|>\n"
        return out

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class PrefixBreakingTokenizer(ChatMLStandIn):
    """A template that renders a different opening once the conversation has an assistant turn."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = super().apply_chat_template(messages, tokenize, add_generation_prompt)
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
        assert prompt.endswith("<|assistant|>\n")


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
    assert len(train_lines) + len(held_lines) + manifest["dropped_straddling"] == len(examples)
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
