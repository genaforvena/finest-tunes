"""Held-out loss of the base model and of base plus adapter on the same examples (acceptance row 3.1).

Both models score the same rows of held_out.jsonl with the same loss mask the trainer uses: the mean negative
log-likelihood of the owner's reply tokens, weighted by token count. The base model is rebuilt from the run
record (the same seed gives the same stand-in weights as the training run); the tuned model is the base plus
the adapter saved in the run directory. Output holds counts and losses only, never any text.

    python3 -m finest_tunes.eval_likelihood --data DATA_DIR --run RUN_DIR

Exit 0 when both losses are finite; exit 3 (UNKNOWN) when the held-out file has no rows, because then there is
nothing to compare and an empty result must not read as a pass.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import peft
import torch

from finest_tunes import train


class NoHeldOutRows(ValueError):
    pass


def read_held_out(data_dir: Path) -> list[tuple[list[int], list[int]]]:
    rows = []
    with open(data_dir / "held_out.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids, mask = r["input_ids"], r["loss_mask"]
            if len(ids) != len(mask) or not any(mask):
                raise train.TrainError("a held-out row has mismatched lengths or no loss tokens")
            rows.append((ids, mask))
    if not rows:
        raise NoHeldOutRows("held_out.jsonl holds no rows; nothing to compare")
    return rows


def mean_loss(model: torch.nn.Module, rows: list[tuple[list[int], list[int]]]) -> tuple[float, int]:
    """Token-weighted mean loss over the masked tokens, and the number of such tokens."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for ids, mask in rows:
            n = sum(mask)
            x = torch.tensor([ids], dtype=torch.long)
            labels = torch.tensor([[t if m else -100 for t, m in zip(ids, mask, strict=True)]], dtype=torch.long)
            loss = float(model(input_ids=x, labels=labels).loss)
            if not math.isfinite(loss):
                raise train.TrainError("held-out loss is not finite")
            total += loss * n
            count += n
    return total / count, count


def evaluate(data_dir: str | Path, run_dir: str | Path) -> dict[str, Any]:
    data, run = Path(data_dir), Path(run_dir)
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rows = read_held_out(data)
    vocab = record["config"]["vocab"]
    seed = record["seed"]

    base = train.tiny_model(vocab, seed)
    base_loss, tokens = mean_loss(base, rows)

    tuned_base = train.tiny_model(vocab, seed)
    tuned = peft.PeftModel.from_pretrained(tuned_base, run / "adapter")
    tuned_loss, _ = mean_loss(tuned, rows)

    return {
        "held_out_rows": len(rows),
        "loss_tokens": tokens,
        "base_loss": base_loss,
        "tuned_loss": tuned_loss,
        "delta": tuned_loss - base_loss,
        "run_manifest_sha256": record["data"]["manifest_sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, type=Path, help="prepared directory with held_out.jsonl")
    p.add_argument("--run", required=True, type=Path, help="run directory with run.json and adapter/")
    a = p.parse_args(argv)
    try:
        out = evaluate(a.data, a.run)
    except NoHeldOutRows as exc:
        print(f"eval likelihood: UNKNOWN, {exc}", file=sys.stderr)
        return 3
    print(json.dumps(out, indent=2, sort_keys=True))  # counts and losses only
    return 0


if __name__ == "__main__":
    sys.exit(main())
