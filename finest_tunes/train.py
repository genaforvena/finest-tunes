"""Train a LoRA adapter on prepared examples (row 2.1: CPU smoke run with a tiny stand-in model).

Reads the `train.jsonl` that `prepare` writes, one example per step (batch 1, examples drawn from the seed),
and sets the labels to the token ids where the loss mask is 1 and to -100 elsewhere, so the loss is on the
owner's reply only. The model is a tiny random Llama stand-in: the real base model is loaded by a later row,
and this path never touches a GPU.

    python3 -m finest_tunes.train --data DIR --out DIR [--steps N] [--seed S] [--rank R]

DIR (the data directory from `prepare`) must hold `train.jsonl` and `manifest.json`. OUT receives
`adapter/` (the peft adapter) and `run.json`: config, seed, library versions, the loss per step and the
sha256 of the data's manifest. Counts and losses only, never text. Files are mode 0600, directories 0700.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import peft
import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class TrainError(ValueError):
    """The data cannot be trained on as given."""


def read_rows(data_dir: Path) -> list[tuple[list[int], list[int]]]:
    rows = []
    with open(data_dir / "train.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids, mask = r["input_ids"], r["loss_mask"]
            if len(ids) != len(mask) or not any(mask):
                raise TrainError("a row has mismatched lengths or no loss tokens")
            rows.append((ids, mask))
    if not rows:
        raise TrainError("train.jsonl holds no rows")
    return rows


def tiny_model(vocab: int, seed: int) -> LlamaForCausalLM:
    """A one-layer random Llama, the stand-in for the real base model on the CPU smoke path."""
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
    )
    return LlamaForCausalLM(cfg)


def _private_write(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def train(data_dir: str | Path, out_dir: str | Path, *, steps: int = 3, seed: int = 1, rank: int = 4,
          lr: float = 1e-3) -> dict[str, Any]:
    data_dir, out = Path(data_dir), Path(out_dir)
    rows = read_rows(data_dir)
    manifest_bytes = (data_dir / "manifest.json").read_bytes()
    vocab = max(max(ids) for ids, _ in rows) + 1

    model = tiny_model(vocab, seed)
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=LORA_TARGETS,
                        task_type="CAUSAL_LM"),
    )
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = random.Random(seed)  # noqa: S311 -- example order for a reproducible run, not a secret
    model.train()
    losses: list[float] = []
    for _ in range(steps):
        ids, mask = rng.choice(rows)
        x = torch.tensor([ids], dtype=torch.long)
        labels = torch.tensor([[t if m else -100 for t, m in zip(ids, mask, strict=True)]], dtype=torch.long)
        loss = model(input_ids=x, labels=labels).loss
        if not torch.isfinite(loss):
            raise TrainError("loss is not finite")
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(float(loss.detach()))

    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    model.save_pretrained(out / "adapter")
    for p in (out / "adapter").iterdir():
        os.chmod(p, 0o600)
    record = {
        "config": {"rank": rank, "lr": lr, "steps": steps, "lora_targets": LORA_TARGETS, "vocab": vocab,
                   "model": "tiny-llama-stand-in", "device": "cpu"},
        "seed": seed,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__},
        "data": {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "train_rows": len(rows),
                 "loss_tokens": sum(sum(m) for _, m in rows)},
        "losses": losses,
    }
    _private_write(out / "run.json", json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, type=Path, help="directory with train.jsonl and manifest.json")
    p.add_argument("--out", required=True, type=Path, help="run directory (created if missing)")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    a = p.parse_args(argv)
    rec = train(a.data, a.out, steps=a.steps, seed=a.seed, rank=a.rank, lr=a.lr)
    print(json.dumps({"steps": len(rec["losses"]), "train_rows": rec["data"]["train_rows"],
                      "finite": all(math.isfinite(x) for x in rec["losses"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
