"""Prepare training data: render each example with the model's chat template and mask the loss to your reply.

An example from `builder` becomes one conversation. The context turns are rendered as chat messages: your turns
are `assistant` messages (no label), every other person's turn is a `user` message prefixed with their label
(`P1: ...`). Your target run is one more `assistant` message, the messages of the run joined by newlines.

The prompt is the template rendered with a generation prompt in non-thinking mode (`enable_thinking=False`), so it
ends with the empty think block; the full conversation is the same template with the target appended. The loss mask
is 1 on the tokens after the prompt and 0 on everything before it. The check that makes this sound is on token ids:
the prompt tokens must be a prefix of the full tokens, or the example raises `PrepareError` instead of training on
a shifted mask.

The tokenizer is passed in. The command line loads one from a directory given as an argument (never a default
path), and imports `transformers` only there, so the data path needs neither torch nor a GPU.

    python3 -m finest_tunes.prepare --export EXPORT.json --owner-id ID --tokenizer DIR --out DIR

It writes `train.jsonl`, `held_out.jsonl` and `manifest.json` (counts and lengths only, no text) to OUT, with
mode 0600. Each JSONL line is `{"input_ids": [...], "loss_mask": [...]}`.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from finest_tunes import builder, reader, scrub, split
from finest_tunes.builder import Example

OWNER_ROLE = "assistant"
OTHER_ROLE = "user"
# The non-thinking format: the assistant turn opens with an empty think block, so the model answers at once.
# Every prompt ends with it, and the loss covers only the reply after it (design.md, row 2.4).
NON_THINKING_OPEN = "<think>\n\n</think>\n\n"


# A private chat has one other party; the bot labels that party's text the way the builder labels the first other
# speaker of a chat, so the prompt it renders is the prompt training renders (design.md, row 2.4).
PRIVATE_PEER_LABEL = "P1"


def speaker_content(label: str, text: str) -> str:
    """The content of a turn by someone other than the owner: the label, a colon, the text."""
    return f"{label}: {text}"


class PrepareError(ValueError):
    """An example cannot be rendered with a loss mask that is exact on token ids."""


class ChatTokenizer(Protocol):
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str: ...

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...


@dataclass(frozen=True)
class Row:
    chat_id: int
    input_ids: tuple[int, ...]
    loss_mask: tuple[int, ...]  # 1 on the owner's reply (and its end-of-turn), 0 on the prompt


def messages_for(example: Example) -> list[dict[str, str]]:
    """The context as chat messages, scrubbed: the owner's turns as assistant turns, others as labelled user turns."""
    out = []
    for turn in example.context:
        text = scrub.scrub(turn.text).text
        if turn.speaker == builder.OWNER:
            out.append({"role": OWNER_ROLE, "content": text})
        else:
            out.append({"role": OTHER_ROLE, "content": speaker_content(turn.speaker, text)})
    return out


def target_text(example: Example) -> str:
    """The owner's reply, joined and scrubbed: identifiers never reach the training text."""
    return "\n".join(scrub.scrub(text).text for text in example.target)


def _scrub_counts(examples: list[Example]) -> dict[str, int]:
    """Per-kind counts of what the scrubber replaced in these examples; counts only, never text."""
    counts: Counter = Counter()
    for e in examples:
        for turn in e.context:
            counts += scrub.scrub(turn.text).counts
        for text in e.target:
            counts += scrub.scrub(text).counts
    return scrub.manifest(counts)


def _prompt(
    context: list[dict[str, str]], full: str, target: str, tokenizer: ChatTokenizer, chat_id: int
) -> str:
    """The text the model sees before the owner's reply.

    Normally the template rendered with the context and a generation prompt. An empty context is rendered the same
    way (the template's own system turn, if any, plus the generation prompt), so the owner's reply is never searched
    for in the full rendering, where its words may also occur in template text. Only a template that refuses an
    empty conversation falls back to a search, and that search must find the reply exactly once.
    """
    try:
        return tokenizer.apply_chat_template(context, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception as exc:
        if context:
            raise
        at = full.find(target)
        if at < 0 or full.count(target) != 1:
            raise PrepareError(
                f"chat template: an empty conversation has no prompt and the reply is not unique in the rendering "
                f"(chat {chat_id}, {type(exc).__name__})"
            ) from exc
        return full[:at]


def control_ids(tokenizer: Any) -> frozenset[int]:
    """Ids of the tokenizer's special and added tokens. Owner text that encodes to one of them is a control string."""
    ids = set(getattr(tokenizer, "all_special_ids", None) or ())
    ids.update(int(i) for i in (getattr(tokenizer, "added_tokens_decoder", None) or {}))
    return frozenset(ids)


def drop_control(examples: list[Example], tokenizer: ChatTokenizer) -> tuple[list[Example], int]:
    """Keep the examples whose context and target encode without a control id; return them and the number dropped.

    A reply that contains a chat-end marker would train a terminator in the middle of the reply, and another
    speaker's text could inject control tokens into the prompt. Such an example is dropped and counted, never
    scrubbed: the owner's text is not changed.
    """
    ids = control_ids(tokenizer)
    if not ids:
        return list(examples), 0
    kept: list[Example] = []
    for e in examples:
        texts = [t.text for t in e.context] + list(e.target)
        if any(i in ids for text in texts for i in tokenizer.encode(text, add_special_tokens=False)):
            continue
        kept.append(e)
    return kept, len(examples) - len(kept)


def render_row(example: Example, tokenizer: ChatTokenizer) -> Row:
    context = messages_for(example)
    target = target_text(example)
    full = tokenizer.apply_chat_template(context + [{"role": OWNER_ROLE, "content": target}], tokenize=False)
    prompt = _prompt(context, full, target, tokenizer, example.chat_id)
    if not prompt.endswith(NON_THINKING_OPEN):
        # Show the expected suffix and the prompt's tail with letters masked: the markup shape is
        # enough to see the difference, and message text never reaches an error or a log.
        tail = prompt[-len(NON_THINKING_OPEN):]
        shape = "".join(c if not c.isalnum() else "x" for c in tail)
        raise PrepareError(
            f"chat template: the prompt does not end with the empty think block of non-thinking mode "
            f"(chat {example.chat_id}); expected suffix {NON_THINKING_OPEN!r}, "
            f"prompt ends with shape {shape!r} (letters masked, length {len(prompt)})"
        )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(full, add_special_tokens=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise PrepareError(
            f"chat template: prompt tokens are not a prefix of the full conversation (chat {example.chat_id})"
        )
    reply_len = len(full_ids) - len(prompt_ids)
    if reply_len == 0:
        raise PrepareError(f"chat template: the owner's reply has no tokens (chat {example.chat_id})")
    return Row(
        chat_id=example.chat_id,
        input_ids=tuple(full_ids),
        loss_mask=tuple([0] * len(prompt_ids) + [1] * reply_len),
    )


def load_tokenizer(directory: str | Path) -> ChatTokenizer:
    """The tokenizer in `directory`, read from disk only. `transformers` is imported here and nowhere else."""
    from transformers import AutoTokenizer  # heavy: imported only on this path

    return AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)


def _write_jsonl(rows: tuple[Row, ...], path: Path) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)  # an existing file keeps its old mode through O_CREAT; set it explicitly
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"input_ids": list(r.input_ids), "loss_mask": list(r.loss_mask)}) + "\n")


def _stats(rows: tuple[Row, ...]) -> dict[str, Any]:
    lengths = [len(r.input_ids) for r in rows]
    return {
        "examples": len(rows),
        "max_tokens": max(lengths, default=0),
        "loss_tokens": sum(sum(r.loss_mask) for r in rows),
    }


def run(
    export_path: str | Path,
    out_dir: str | Path,
    owner_id: str,
    tokenizer: ChatTokenizer,
    seed: int,
    context_turns: int = 8,
    max_gap_seconds: float = 6 * 3600,
    held_out_fraction: float = 0.1,
    held_out_chat_fraction: float = 0.1,
    max_lead_seconds: float | None = None,
) -> dict[str, Any]:
    """Build, split and render the export; write the files to `out_dir` and return the manifest.

    `max_lead_seconds` keeps only replies that follow the message before them within that many seconds (the
    pairs variant of the data); None keeps every reply.
    """
    chats = reader.read_export_file(export_path)
    examples = builder.build_examples(chats, owner_id, context_turns=context_turns, max_gap_seconds=max_gap_seconds,
                                      max_lead_seconds=max_lead_seconds)
    s = split.split_examples(
        chats, examples, seed=seed, held_out_fraction=held_out_fraction, held_out_chat_fraction=held_out_chat_fraction
    )
    train_examples, dropped_train = drop_control(s.train, tokenizer)
    held_examples, dropped_held = drop_control(s.held_out, tokenizer)
    train = tuple(render_row(e, tokenizer) for e in train_examples)
    held = tuple(render_row(e, tokenizer) for e in held_examples)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(train, out / "train.jsonl")
    _write_jsonl(held, out / "held_out.jsonl")
    manifest = {
        "seed": seed,
        "context_turns": context_turns,
        "max_gap_seconds": max_gap_seconds,
        "held_out_fraction": held_out_fraction,
        "held_out_chat_fraction": held_out_chat_fraction,
        "max_lead_seconds": max_lead_seconds,
        "chats": len(chats),
        "examples_built": len(examples),
        "dropped_straddling": s.dropped_straddling,
        "dropped_control": dropped_train + dropped_held,
        "held_out_chats": len(s.held_out_chat_ids),
        "train": _stats(train),
        "held_out": _stats(held),
        "scrub": _scrub_counts([*train_examples, *held_examples]),
    }
    man_path = out / "manifest.json"
    fd = os.open(man_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--export", required=True, type=Path, help="Telegram Desktop result.json")
    p.add_argument("--owner-id", required=True, help="the owner's id as written in the export, e.g. user123")
    p.add_argument("--tokenizer", required=True, type=Path, help="directory with the tokenizer files")
    p.add_argument("--out", required=True, type=Path, help="output directory (created if missing)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--context-turns", type=int, default=8)
    p.add_argument("--max-gap-hours", type=float, default=6.0)
    p.add_argument("--held-out-fraction", type=float, default=0.1)
    p.add_argument("--held-out-chat-fraction", type=float, default=0.1)
    p.add_argument("--max-lead-seconds", type=float, default=None,
                   help="keep only replies sent within this many seconds of the message before them (pairs variant)")
    a = p.parse_args(argv)
    tok = load_tokenizer(a.tokenizer)
    m = run(
        a.export,
        a.out,
        a.owner_id,
        tok,
        seed=a.seed,
        context_turns=a.context_turns,
        max_gap_seconds=a.max_gap_hours * 3600,
        held_out_fraction=a.held_out_fraction,
        held_out_chat_fraction=a.held_out_chat_fraction,
        max_lead_seconds=a.max_lead_seconds,
    )
    print(json.dumps(m, indent=2, sort_keys=True))  # counts and lengths only
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
