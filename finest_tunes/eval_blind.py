"""Blind test (row 3.3): real-versus-model pairs in random order, the key kept in a separate file.

For held-out contexts, one pair holds the owner's real reply and the model's reply in random order. `make` writes
the pairs (texts only, no labels) and the key (which side is real) to two different files; the key is never
written next to the pairs. `score` compares a guesses file with the key and reports the rate of correct guesses.
Near 50% means the model is indistinguishable from the owner to the guesser.

    python3 -m finest_tunes.eval_blind make --real REAL.jsonl --model MODEL.jsonl --seed S \
        --pairs PAIRS.json --key KEY.json
    python3 -m finest_tunes.eval_blind score --guesses GUESSES.json --key KEY.json

REAL.jsonl and MODEL.jsonl have one `{"reply": "..."}` per line, in the same order (the same held-out contexts).
GUESSES.json maps a pair id to "a" or "b". Files are written mode 0600; `score` prints counts and rates only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any


class BlindError(ValueError):
    """The inputs do not line up (different lengths, unknown guesses, missing keys)."""


def read_replies(path: str | Path) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict) or not isinstance(rec.get("reply"), str):
                raise BlindError(f"{path}:{number}: a record needs a string \"reply\"")
            out.append(rec["reply"])
    return out


def trim_to_shorter(a: str, b: str) -> tuple[str, str]:
    """Cut both texts to the shorter one's length (or its last space before), so a pair carries no length cue.

    Each side is cut at the shorter length and then back to its last space, so neither side ends mid-word.
    """
    n = min(len(a), len(b))
    out = []
    for text in (a, b):
        cut = text[:n]
        if len(cut) < len(text) and " " in cut:
            cut = cut[: cut.rindex(" ")].rstrip()
        out.append(cut)
    return out[0], out[1]


def make_pairs(
    real: list[str], model: list[str], seed: int, *, trim: bool = False
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Return (pairs, key): pairs hold {"id", "a", "b"}; key maps id to the side that is the real reply.

    With `trim` both sides of a pair are cut to the shorter length (see `trim_to_shorter`), so a guesser
    who only reads length scores chance. The default keeps the texts whole.
    """
    if len(real) != len(model):
        raise BlindError("real and model replies differ in count: they must be the same contexts")
    if not real:
        raise BlindError("no replies to pair")
    rng = random.Random(seed)  # noqa: S311 -- reproducible order of the test, not a secret
    pairs, key = [], {}
    for i, (r, m) in enumerate(zip(real, model, strict=True)):
        if trim:
            r, m = trim_to_shorter(r, m)
        real_first = rng.random() < 0.5
        a, b = (r, m) if real_first else (m, r)
        pid = f"{i:05d}"
        pairs.append({"id": pid, "a": a, "b": b})
        key[pid] = "a" if real_first else "b"
    return pairs, key


def _private_write(path: str | Path, data: Any) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


def score(guesses: dict[str, str], key: dict[str, str]) -> dict[str, Any]:
    """Compare guesses with the key. Every key id must be guessed; a guess must be "a" or "b".

    The raw count alone is easy to misread: a key with more "a" sides gives an all-"a" guesser
    more than half. So the report also gives `chance_correct`, the best a guesser who never reads
    the texts can do by always naming the key's larger side, and `p_one_sided`, the chance that
    a coin-flipping guesser scores at least `correct` of the pairs.
    """
    if not key:
        raise BlindError("the key has no pairs: nothing to score")
    missing = sorted(set(key) - set(guesses))
    if missing:
        raise BlindError(f"{len(missing)} pair(s) have no guess")
    unknown = sorted(set(guesses) - set(key))
    if unknown:
        raise BlindError(f"{len(unknown)} guess(es) name no pair in the key")
    bad = [g for g in guesses.values() if g not in ("a", "b")]
    if bad:
        raise BlindError("a guess must be \"a\" or \"b\"")
    n = len(key)
    correct = sum(1 for pid, side in key.items() if guesses[pid] == side)
    a_side = sum(1 for side in key.values() if side == "a")
    chance = max(a_side, n - a_side)
    tail = sum(math.comb(n, k) for k in range(correct, n + 1)) / 2**n
    return {"pairs": n, "correct": correct, "correct_rate": round(correct / n, 4),
            "chance_correct": chance, "chance_rate": round(chance / n, 4),
            "p_one_sided": tail}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--real", required=True, type=Path)
    m.add_argument("--model", required=True, type=Path)
    m.add_argument("--seed", required=True, type=int)
    m.add_argument("--pairs", required=True, type=Path)
    m.add_argument("--key", required=True, type=Path)
    m.add_argument("--trim", action="store_true",
                   help="cut both sides to the shorter length, so length does not reveal the real reply")
    s = sub.add_parser("score")
    s.add_argument("--guesses", required=True, type=Path)
    s.add_argument("--key", required=True, type=Path)
    a = p.parse_args(argv)
    if a.cmd == "make":
        if a.pairs.resolve() == a.key.resolve():
            raise BlindError("the pairs and the key must be different files")
        pairs, key = make_pairs(
            read_replies(a.real), read_replies(a.model), a.seed, trim=a.trim
        )
        _private_write(a.pairs, pairs)
        _private_write(a.key, key)
        print(json.dumps({"pairs": len(pairs)}, sort_keys=True))
        return 0
    guesses = json.loads(a.guesses.read_text(encoding="utf-8"))
    key = json.loads(a.key.read_text(encoding="utf-8"))
    print(json.dumps(score(guesses, key), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
