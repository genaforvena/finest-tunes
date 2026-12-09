"""Run the recipe's steps on the synthetic example from a clean checkout (row 6.1).

Step 3 (prepare) runs with a stand-in ChatML tokenizer written in this file, so no package and no model
download is needed. Step 4 (train) runs only with --train, in the CI job that installs torch, peft and
transformers. Nothing here reads the owner's data; the output directory is a temporary one that is removed.

    python3 tools/recipe_check.py            # steps 1 and 3, standard library only
    python3 tools/recipe_check.py --train    # also step 4 (needs torch, peft, transformers)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finest_tunes import prepare, reader  # noqa: E402

EXPORT = ROOT / "examples" / "telegram_desktop" / "result.json"
OWNER_ID = "user1000"


class ChatMLStandIn:
    """A stand-in for a chat tokenizer: a ChatML-like template, one token per character."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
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


def step_reader() -> None:
    counts = [(c.name, len(c.messages)) for c in reader.read_export_file(EXPORT)]
    if ("Synthetic Group Alpha", 8) not in counts:
        raise SystemExit(f"step 1: reader counts differ from docs/recipe.md: {counts}")
    print(f"ok   step 1 reader: {len(counts)} chats")


def step_prepare(out: Path) -> dict:
    manifest = prepare.run(EXPORT, out, OWNER_ID, ChatMLStandIn(), seed=1)
    train_rows = [json.loads(line) for line in (out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    if not train_rows:
        raise SystemExit("step 3: prepare wrote no training rows")
    for row in train_rows:
        if len(row["input_ids"]) != len(row["loss_mask"]) or sum(row["loss_mask"]) == 0:
            raise SystemExit("step 3: a row's loss mask does not match its tokens or covers no reply")
    mode = oct(out.joinpath("train.jsonl").stat().st_mode & 0o777)
    if mode != "0o600":
        raise SystemExit(f"step 3: output is not private ({mode})")
    print(
        f"ok   step 3 prepare: train {manifest['train']['examples']} examples, "
        f"held-out {manifest['held_out']['examples']}, loss tokens {manifest['train']['loss_tokens']}"
    )
    return manifest


def step_train(out: Path) -> None:
    run_dir = out / "run"
    cmd = [sys.executable, "-m", "finest_tunes.train", "--data", str(out), "--out", str(run_dir), "--steps", "2"]
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"step 4 train failed (exit {done.returncode}): {done.stderr.strip()[-500:]}")
    if not (run_dir / "run.json").exists():
        raise SystemExit("step 4: train wrote no run record")
    print("ok   step 4 train: smoke run wrote an adapter and run.json")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--train", action="store_true", help="also run step 4 (needs torch, peft, transformers)")
    a = p.parse_args(argv)
    work = Path(tempfile.mkdtemp(prefix="recipe-check-"))
    try:
        step_reader()
        step_prepare(work / "prepared")
        if a.train:
            step_train(work / "prepared")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("RECIPE CHECK GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
