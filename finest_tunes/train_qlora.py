"""QLoRA on the real base model (Nanbeige4.3-3B, 4-bit) with the prepared examples.

Row 2.0 proved the 4-bit recipe fits 12 GB. Row 2.5 is the real run: full epochs, gradient accumulation,
a warmup and cosine learning-rate schedule, dropout, padded micro-batches, and resumable checkpoints.

    python3 -m finest_tunes.train_qlora --data DIR --base DIR --out DIR --epochs 2 --micro 4 --accum 4 \
        --seq 512 --rank 32 --alpha 64 --lr 2e-4 --ckpt-every 100 [--resume]

DIR (data) holds `train.jsonl` and `manifest.json` from `prepare`; --base is the model directory. OUT receives
`adapter/` (final), `ckpt-<step>/` (every --ckpt-every optimiser steps, with optimiser state for resume) and
`run.json` (config, versions, free GPU memory before, peak memory, losses, skipped and cut counts, manifest sha256).
Counts and losses only, never text. The run refuses to start below the free-memory floor in `train.check_gpu`
and never signals another process. Heavy imports are inside `run`, so the pure helpers are testable without torch.

Loss: only the owner's reply tokens (the label mask inside the last LOSS_WINDOW positions of each window). The loss
of a micro-batch is the mean over its label tokens, divided by the accumulation count, so an optimiser step averages
its micro-batches equally.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

SEQ = 512
LOSS_WINDOW = 256
RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LR = 2e-4
WARMUP_FRAC = 0.05
MIN_LR_FRAC = 0.1
MICRO = 4
ACCUM = 4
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


def cut_count(rows: list[tuple[list[int], list[int]]], seq: int = SEQ) -> int:
    """How many rows are longer than `seq` and so lose their beginning."""
    return sum(1 for ids, _ in rows if len(ids) > seq)


def lr_at(step: int, total: int, peak: float = LR, warmup_frac: float = WARMUP_FRAC,
          min_frac: float = MIN_LR_FRAC) -> float:
    """Linear warmup over the first warmup_frac of `total` optimiser steps, then cosine decay to min_frac*peak.
    `step` counts from 0; the last step reaches the floor."""
    if total <= 0:
        raise ValueError("total must be positive")
    warm = max(1, round(total * warmup_frac))
    if step < warm:
        return peak * (step + 1) / warm
    span = max(1, total - warm)
    progress = min(1.0, (step - warm) / span)
    floor = peak * min_frac
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def micro_batches(order: list[int], micro: int) -> list[list[int]]:
    """Split one epoch's example order into micro-batches of `micro` examples (the last may be shorter)."""
    if micro < 1:
        raise ValueError("micro must be at least 1")
    return [order[i:i + micro] for i in range(0, len(order), micro)]


def optimiser_steps_per_epoch(n_examples: int, micro: int, accum: int) -> int:
    """Optimiser steps in one epoch: micro-batches grouped by `accum` (a partial group still steps)."""
    n_micro = math.ceil(n_examples / micro)
    return math.ceil(n_micro / accum)


def pad_batch(windows: list[tuple[list[int], list[int]]], pad_id: int) -> tuple[list[list[int]], list[list[int]],
                                                                                   list[list[int]]]:
    """Right-pad windowed examples to one length. Returns input_ids, attention_mask, labels."""
    width = max(len(ids) for ids, _ in windows)
    ids_out, att_out, lab_out = [], [], []
    for ids, mask in windows:
        labels = make_labels(ids, mask)
        pad = width - len(ids)
        ids_out.append(list(ids) + [pad_id] * pad)
        att_out.append([1] * len(ids) + [0] * pad)
        lab_out.append(labels + [IGNORE] * pad)
    return ids_out, att_out, lab_out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(data_dir: str | Path, base_dir: str | Path, out_dir: str | Path, *, epochs: int = 1, micro: int = MICRO,
        accum: int = ACCUM, seq: int = SEQ, seed: int = 1, rank: int = RANK, alpha: int = LORA_ALPHA,
        dropout: float = LORA_DROPOUT, lr: float = LR, ckpt_every: int = 100, resume: bool = False,
        max_steps: int | None = None, min_free_mib: int | None = None, gpu_probe: Any = None) -> dict[str, Any]:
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
    usable = usable_indices(rows, seq)
    if not usable:
        raise train.TrainError("no example has a label inside the loss window")
    windows = {i: window(*rows[i], seq) for i in usable}
    cut = cut_count(rows, seq)

    per_epoch = optimiser_steps_per_epoch(len(usable), micro, accum)
    total = per_epoch * epochs if max_steps is None else min(max_steps, per_epoch * epochs)

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=False)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True, quantization_config=bnb,
                                                 torch_dtype=torch.bfloat16, device_map={"": 0},
                                                 attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = peft.get_peft_model(model, peft.LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                                                       task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    model.config.use_cache = False
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    step = 0
    losses: list[float] = []
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    if resume:
        ckpts = sorted(out.glob("ckpt-*"), key=lambda p: int(p.name.split("-")[1]))
        if ckpts:
            last = ckpts[-1]
            state = torch.load(last / "state.pt", map_location="cpu", weights_only=False)
            peft.set_peft_model_state_dict(model, state["adapter"])
            opt.load_state_dict(state["opt"])
            step, losses = state["step"], state["losses"]

    torch.cuda.reset_peak_memory_stats()
    inner = model.base_model.model  # CausalLM with the LoRA layers injected in place
    while step < total:
        epoch = step // per_epoch
        # each epoch's order comes from its own seeded RNG, so a resume replays exactly the same order
        order = list(usable)
        random.Random(seed * 1000 + epoch).shuffle(order)  # noqa: S311 -- reproducible order, not a secret
        groups = micro_batches(order, micro)
        k = (step % per_epoch) * accum
        for g in range(k, len(groups), accum):
            if step >= total:
                break
            step_losses = []
            for group in groups[g:g + accum]:
                ids, att, lab = pad_batch([windows[i] for i in group], pad_id)
                x = torch.tensor(ids, dtype=torch.long, device=0)
                a = torch.tensor(att, dtype=torch.long, device=0)
                y = torch.tensor(lab, dtype=torch.long, device=0)
                h = inner.model(input_ids=x, attention_mask=a).last_hidden_state
                # hidden at p-1 predicts token p: select the label positions only (keeps logits small)
                tgt = y[:, 1:]
                sel = (tgt != IGNORE).nonzero(as_tuple=False)
                hs = h[sel[:, 0], sel[:, 1]]
                logits = inner.lm_head(hs).float()
                loss = torch.nn.functional.cross_entropy(logits, tgt[sel[:, 0], sel[:, 1]])
                if not torch.isfinite(loss):
                    raise train.TrainError("loss is not finite")
                (loss / accum).backward()
                step_losses.append(float(loss.detach().float().item()))
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, total, peak=lr)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(sum(step_losses) / len(step_losses))
            step += 1
            if ckpt_every and step % ckpt_every == 0 and step < total:
                _save_ckpt(model, opt, out, step, losses, peft, torch)

    model.save_pretrained(out / "adapter")
    for p in (out / "adapter").iterdir():
        p.chmod(0o600)
    peak = round(torch.cuda.max_memory_allocated() / 2**20)
    record = {
        "config": {"model": "nanbeige4.3-3b", "quant": "nf4-4bit", "rank": rank, "lora_alpha": alpha,
                   "lora_dropout": dropout, "lora_targets": LORA_TARGETS, "lr": lr,
                   "warmup_frac": WARMUP_FRAC, "min_lr_frac": MIN_LR_FRAC, "schedule": "warmup-cosine",
                   "epochs": epochs, "micro_batch": micro, "accum": accum, "effective_batch": micro * accum,
                   "optimiser_steps_total": total, "optimiser_steps_per_epoch": per_epoch,
                   "seq": seq, "loss_window": LOSS_WINDOW, "grad_clip": 1.0, "min_free_mib": floor},
        "seed": seed,
        "versions": {"python": __import__("platform").python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__},
        "gpu": {"free_mib_before": free_before, "peak_mib": peak,
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)},
        "data": {"manifest_sha256": manifest_sha, "train_rows": len(rows), "usable_rows": len(usable),
                 "skipped_rows": len(rows) - len(usable), "cut_rows_over_seq": cut},
        "trainable_params": trainable,
        "steps_done": step,
        "losses": losses,
        "loss_finite": all(math.isfinite(v) for v in losses),
    }
    train._private_write(out / "run.json", json.dumps(record, indent=2, sort_keys=True) + "\n")  # noqa: SLF001
    return record


def _save_ckpt(model: Any, opt: Any, out: Path, step: int, losses: list[float], peft: Any, torch: Any) -> None:
    d = out / f"ckpt-{step}"
    d.mkdir(parents=True, exist_ok=True)
    d.chmod(0o700)
    torch.save({"adapter": peft.get_peft_model_state_dict(model), "opt": opt.state_dict(), "step": step,
                "losses": losses}, d / "state.pt")
    (d / "state.pt").chmod(0o600)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, type=Path, help="directory with train.jsonl and manifest.json")
    p.add_argument("--base", required=True, type=Path, help="base model directory")
    p.add_argument("--out", required=True, type=Path, help="run directory (created if missing)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro", type=int, default=MICRO)
    p.add_argument("--accum", type=int, default=ACCUM)
    p.add_argument("--seq", type=int, default=SEQ)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--rank", type=int, default=RANK)
    p.add_argument("--alpha", type=int, default=LORA_ALPHA)
    p.add_argument("--dropout", type=float, default=LORA_DROPOUT)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--ckpt-every", type=int, default=100)
    p.add_argument("--resume", action="store_true", help="continue from the newest ckpt-* in OUT")
    p.add_argument("--max-steps", type=int, default=None, help="stop early (smoke and measurement runs)")
    p.add_argument("--min-free-mib", type=int, default=None)
    args = p.parse_args(argv)
    from finest_tunes import train  # noqa: PLC0415

    try:
        rec = run(args.data, args.base, args.out, epochs=args.epochs, micro=args.micro, accum=args.accum,
                  seq=args.seq, seed=args.seed, rank=args.rank, alpha=args.alpha, dropout=args.dropout,
                  lr=args.lr, ckpt_every=args.ckpt_every, resume=args.resume, max_steps=args.max_steps,
                  min_free_mib=args.min_free_mib)
    except train.TrainError as exc:
        print(f"refused: {exc}")
        return 2
    print(json.dumps({k: v for k, v in rec.items() if k != "losses"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
