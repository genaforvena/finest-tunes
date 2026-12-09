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


def evaluate_real(data_dir: str | Path, run_dir: str | Path, base_dir: str | Path,
                  limit: int | None = None) -> dict[str, Any]:
    """Row 3.1 on a real QLoRA run: the 4-bit base and base plus adapter, scored on the held-out rows with the
    training windowing (last SEQ tokens, labels in the last LOSS_WINDOW positions; see train_qlora)."""
    from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig  # noqa: PLC0415

    from finest_tunes import train_qlora as tq  # noqa: PLC0415

    data, run = Path(data_dir), Path(run_dir)
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    rows = read_held_out(data)[:limit]
    scored = []
    for ids, mask in rows:
        wi, wm = tq.window(ids, mask)
        scored.append((wi, tq.make_labels(wi, wm)))
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    # The remote RoPE code builds a cos/sin table of config.max_position_embeddings (524288 for this base) in
    # every attention layer at load time: over five minutes of CPU-bound stall, never finishing. Positions
    # below tq.SEQ get identical values from a shorter table (the table is arange(N) * inv_freq), and every
    # window here is at most SEQ tokens, so the override changes the load time and nothing scored.
    config = AutoConfig.from_pretrained(base_dir, trust_remote_code=True)
    config.max_position_embeddings = tq.SEQ
    base = AutoModelForCausalLM.from_pretrained(base_dir, config=config, trust_remote_code=True,
                                                quantization_config=bnb, torch_dtype=torch.bfloat16,
                                                device_map={"": 0}, attn_implementation="sdpa")
    base.eval()

    def score(m: torch.nn.Module) -> tuple[float, int]:
        # Same head as train_qlora.run: lm_head only on the loss window, so the full-vocab logits of the
        # whole 2048-token window are never materialised (that OOMed a 12 GB card on the first attempt).
        inner = m.base_model.model if isinstance(m, peft.PeftModel) else m
        total, count = 0.0, 0
        with torch.no_grad():
            for wi, labels in scored:
                x = torch.tensor([wi], dtype=torch.long, device=0)
                y = torch.tensor([labels], dtype=torch.long, device=0)
                n_tok = len(wi)
                start = max(1, n_tok - tq.LOSS_WINDOW)
                n = int((y[:, start:] != -100).sum())
                h = inner.model(input_ids=x).last_hidden_state
                logits = inner.lm_head(h[:, start - 1:n_tok - 1, :]).float()
                loss = float(torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), y[:, start:].reshape(-1), ignore_index=-100))
                if not math.isfinite(loss):
                    raise train.TrainError("held-out loss is not finite")
                total += loss * n
                count += n
        return total / count, count

    base_loss, tokens = score(base)
    tuned = peft.PeftModel.from_pretrained(base, run / "adapter")
    tuned.eval()
    tuned_loss, _ = score(tuned)
    return {
        "held_out_rows": len(rows),
        "loss_tokens": tokens,
        "base_loss": base_loss,
        "tuned_loss": tuned_loss,
        "delta": tuned_loss - base_loss,
        "run_manifest_sha256": record["data"]["manifest_sha256"],
    }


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
    p.add_argument("--base", type=Path, default=None,
                   help="real base model directory (QLoRA runs); omit for the stand-in runs of row 2.1")
    p.add_argument("--limit", type=int, default=None, help="score only the first N held-out rows (timing runs)")
    a = p.parse_args(argv)
    try:
        out = evaluate_real(a.data, a.run, a.base, a.limit) if a.base else evaluate(a.data, a.run)
    except NoHeldOutRows as exc:
        print(f"eval likelihood: UNKNOWN, {exc}", file=sys.stderr)
        return 3
    print(json.dumps(out, indent=2, sort_keys=True))  # counts and losses only
    return 0


if __name__ == "__main__":
    sys.exit(main())
