"""Replay check_reply over the stored reply sets and report the pooled on-topic rate with two intervals.

The bar is a pooled reply rate, but replies inside a chat are not independent samples (a chat's turns share
its history and style), so a binomial interval is too narrow. The chat-cluster bootstrap resamples whole
chats. Counts only: no reply text is read or printed.

    python3 tools/replay_on_topic_interval.py [FT_HOME] [--min-content-words N] [--boot-seed S] [--boots B]

The default seed and bootstrap count match docs/design.md's 42.5-88.6% at min 1, so the recorded interval
can be reproduced from the repository's check_reply and the stored reply sets.
"""

import argparse
import glob
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, "tools")
import eval_conversation as ec  # noqa: E402

Z95 = 1.959963984540054


def wilson(passed: int, n: int, z: float = Z95) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (the naive interval, shown for comparison)."""
    ph = passed / n
    d = 1 + z * z / n
    centre = ph + z * z / (2 * n)
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return (centre - half) / d, (centre + half) / d


def cluster_bootstrap(by_chat: dict[int, tuple[int, int]], seed: int,
                      boots: int) -> tuple[float, float] | None:
    """95% percentile interval resampling whole chats (each chat's pass and judged counts move together).

    None when no resample has a judged reply (an empty chat map, or every judged count 0): the rate is
    then undefined and `wilson` would divide by zero; an empty rate list would fail at `rates[int(...)]`.
    """
    rng = random.Random(seed)  # noqa: S311 -- a fixed bootstrap for an evaluation, not security
    chats = list(by_chat.values())
    rates = []
    for _ in range(boots):
        sample = [chats[rng.randrange(len(chats))] for _ in chats]
        n = sum(x[1] for x in sample)
        if n:
            rates.append(sum(x[0] for x in sample) / n)
    if not rates:
        return None
    rates.sort()
    return rates[int(0.025 * len(rates))], rates[int(0.975 * len(rates))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ft_home", nargs="?", default=str(Path.home() / "finest-tunes-private"))
    ap.add_argument("--min-content-words", type=int, default=ec.MIN_CONTENT_WORDS)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--boots", type=int, default=2000)
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.ft_home) / "runs/row37/llama-8083/replies-*.json")))
    by_chat: dict[int, list[int]] = {}
    for name in files:
        for r in json.loads(Path(name).read_text(encoding="utf-8")):
            # The user's messages only, the same scope run_dialogues passes: the model's own earlier
            # replies in `recent` let the bag-of-words floor satisfy itself (bad006a, 2026-12-22).
            recent = [m["content"] for m in r["messages"] if m["role"] == "user"]
            if not recent:
                continue  # nothing the user said: no message to judge the reply against
            verdict = ec.check_reply(r["reply"], recent[-1], recent,
                                     min_content_words=args.min_content_words)["on_topic"]
            tally = by_chat.setdefault(r["chat"], [0, 0])
            if verdict is not None:
                tally[1] += 1
                tally[0] += bool(verdict)
    passed = sum(p for p, _ in by_chat.values())
    judged = sum(n for _, n in by_chat.values())
    lo_b = hi_b = None
    if judged:
        rate = round(passed / judged, 3)
        lo_w, hi_w = wilson(passed, judged)
        boot = cluster_bootstrap({k: tuple(v) for k, v in by_chat.items()}, args.boot_seed, args.boots)
        if boot is not None:
            lo_b, hi_b = boot
    else:
        rate, lo_w, hi_w = None, None, None
    worst = min(by_chat.items(), key=lambda kv: kv[1][0] / kv[1][1] if kv[1][1] else 2) if by_chat else None
    best = max(by_chat.items(), key=lambda kv: kv[1][0] / kv[1][1] if kv[1][1] else -1) if by_chat else None
    print(json.dumps({
        "files": len(files), "chats": len(by_chat), "min_content_words": args.min_content_words,
        "on_topic": f"{passed} of {judged}", "rate": rate,
        "wilson95": [round(100 * lo_w, 1), round(100 * hi_w, 1)] if judged else None,
        "chat_bootstrap95": None if lo_b is None else [round(100 * lo_b, 1), round(100 * hi_b, 1)],
        "boot_seed": args.boot_seed, "boots": args.boots,
        "worst_chat": None if worst is None else {"chat": worst[0], "passed": worst[1][0], "judged": worst[1][1]},
        "best_chat": None if best is None else {"chat": best[0], "passed": best[1][0], "judged": best[1][1]},
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
