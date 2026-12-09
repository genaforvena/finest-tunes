"""Row 2.3: QLoRA on the real base model (Nanbeige4.3-3B, 4-bit) with the prepared examples.

The recipe is the one row 2.0 proved on 12 GB: 4-bit nf4 base, gradient checkpointing, LoRA r=8 on the
attention and MLP projections, sequence length 2048, batch 1, and the loss only on the last 256 positions
of each window (the owner's reply sits at the end of its example). Each example is cut to its last 2048
tokens; its label tokens are the loss-mask positions inside the last 256 positions of that cut. Examples
with no such label are skipped and counted, never trained on.

    python3 -m finest_tunes.train_qlora --data DIR --base DIR --out DIR [--steps N] [--seed S]

DIR (data) holds `train.jsonl` and `manifest.json` from `prepare`; --base is the model directory. OUT receives
`adapter/` and `run.json` (config, versions, free GPU memory before, peak memory, losses, skipped count,
manifest sha256). Counts and losses only, never text. The run refuses to start below the free-memory floor
in `train.check_gpu` and never signals another process. Heavy imports are inside `run`, so the pure helpers
below are testable without torch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

SEQ = 2048
LOSS_WINDOW = 256
RANK = 8
LORA_ALPHA = 16
LR = 1e-4
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
IGNORE = -100


def window(ids: list[int], mask: list[int], seq: int = SEQ) -> tuple[list[int], list[int]]:
    """Keep the last `seq` tokens of an example (the owner's reply is at the end)."""
    if len(ids) != len(mask):
        raise ValueError("ids and mask differ in length")
    if len(ids) <= seq:
        return list(ids), list(mask)
    return list(ids[-seq:]), list(mask[-seq:])


def make_labels(ids: list[int], mask: list[int], loss_window: int = LOSS_WINDOW) -> list[int]:
    """Labels for a windowed example: the token id where the loss mask is 1 inside the last `loss_window`
    positions, IGNORE elsewhere. Position 0 has no prediction, so it is never a label."""
    n = len(ids)
    start = max(1, n - loss_window)
    return [ids[i] if (i >= start and mask[i]) else IGNORE for i in range(n)]


def usable_indices(rows: list[tuple[list[int], list[int]]], seq: int = SEQ,
                   loss_window: int = LOSS_WINDOW) -> list[int]:
    """Indices of rows that have at least one label after windowing."""
    out = []
    for i, (ids, mask) in enumerate(rows):
        wi, wm = window(ids, mask, seq)
        if any(lab != IGNORE for lab in make_labels(wi, wm, loss_window)):
            out.append(i)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(data_dir: str | Path, base_dir: str | Path, out_dir: str | Path, *, steps: int = 100, seed: int = 1,
        rank: int = RANK, lr: float = LR, min_free_mib: int | None = None, gpu_probe: Any = None) -> dict[str, Any]:
    """Train the QLoRA adapter on the GPU. Imports torch and friends only here."""
    import peft  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: PLC0415

    from finest_tunes import train  # noqa: PLC0415 -- reuses the GPU floor check and the private writer

    data, base, out = Path(data_dir), Path(base_dir), Path(out_dir)
    floor = train.GPU_MIN_FREE_MIB if min_free_mib is None else min_free_mib
    free_before = train.check_gpu(floor, gpu_probe)  # refuses before any file or tensor is created

    rows = train.read_rows(data)
    manifest_sha = sha256_file(data / "manifest.json")
    usable = usable_indices(rows)
    if not usable:
        raise train.TrainError("no example has a label inside the loss window")
    rng = random.Random(seed)  # noqa: S311 -- reproducible example order, not a secret

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=False)  # noqa: F841 -- proves the files load
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, quantization_config=bnb,
                                                 torch_dtype=torch.bfloat16, device_map={"": 0},
                                                 attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = peft.get_peft_model(model, peft.LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                                                       task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    model.config.use_cache = False
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    torch.cuda.reset_peak_memory_stats()
    losses: list[float] = []
    for _ in range(steps):
        ids, mask = rows[rng.choice(usable)]
        wi, wm = window(ids, mask)
        labels = make_labels(wi, wm)
        x = torch.tensor([wi], dtype=torch.long, device=0)
        y = torch.tensor([labels], dtype=torch.long, device=0)
        inner = model.base_model.model  # CausalLM with the LoRA layers injected in place
        h = inner.model(input_ids=x).last_hidden_state
        # hidden at i-1 predicts token i: take the positions whose targets are labelled
        n = len(wi)
        start = max(1, n - LOSS_WINDOW)
        logits = inner.lm_head(h[:, start - 1:n - 1, :]).float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                 y[:, start:].reshape(-1), ignore_index=IGNORE)
        if not torch.isfinite(loss):
            raise train.TrainError("loss is not finite")
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().float().item()))

    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    model.save_pretrained(out / "adapter")
    for p in (out / "adapter").iterdir():
        p.chmod(0o600)
    peak = round(torch.cuda.max_memory_allocated() / 2**20)
    record = {
        "config": {"model": "nanbeige4.3-3b", "quant": "nf4-4bit", "rank": rank, "lora_alpha": 2 * rank,
                   "lora_targets": LORA_TARGETS, "lr": lr, "steps": steps, "seq": SEQ,
                   "loss_window": LOSS_WINDOW, "batch": 1, "min_free_mib": floor},
        "seed": seed,
        "versions": {"python": __import__("platform").python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__},
        "gpu": {"free_mib_before": free_before, "peak_mib": peak,
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20),
                "under_12gb": peak < 12 * 1024},
        "data": {"manifest_sha256": manifest_sha, "train_rows": len(rows), "usable_rows": len(usable),
                 "skipped_rows": len(rows) - len(usable)},
        "trainable_params": trainable,
        "losses": losses,
        "loss_finite": all(math.isfinite(v) for v in losses),
    }
    train._private_write(out / "run.json", json.dumps(record, indent=2, sort_keys=True) + "\n")  # noqa: SLF001
    return record


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, type=Path, help="directory with train.jsonl and manifest.json")
    p.add_argument("--base", required=True, type=Path, help="base model directory")
    p.add_argument("--out", required=True, type=Path, help="run directory (created if missing)")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--rank", type=int, default=RANK)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--min-free-mib", type=int, default=None)
    args = p.parse_args(argv)
    from finest_tunes import train  # noqa: PLC0415

    try:
        rec = run(args.data, args.base, args.out, steps=args.steps, seed=args.seed, rank=args.rank,
                  lr=args.lr, min_free_mib=args.min_free_mib)
    except train.TrainError as exc:
        print(f"refused: {exc}")
        return 2
    print(json.dumps({k: v for k, v in rec.items() if k != "losses"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
