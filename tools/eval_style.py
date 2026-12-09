"""Style statistics for real versus generated replies (acceptance row 3.2).

Stdlib only. Reports counts and rates; never prints reply text. Flags are reported by index.

Usage: python tools/eval_style.py REPLIES.json [--context CONTEXT.json]
  REPLIES.json is a JSON list of strings. CONTEXT.json, if given, is a JSON list of strings
  (the messages before the reply, one list per reply: a list of lists, same length as REPLIES).
"""

import argparse
import json
import re
import sys
import unicodedata


def _is_emoji(ch):
    cp = ord(ch)
    return 0x1F300 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF or 0x1F000 <= cp <= 0x1F2FF


def _script(ch):
    if not ch.isalpha():
        return None
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "other"
    for prefix in ("LATIN", "CYRILLIC", "GREEK", "ARABIC", "HEBREW", "CJK", "HIRAGANA", "KATAKANA", "HANGUL"):
        if name.startswith(prefix):
            return prefix.lower()
    return "other"


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(round(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def flag_replies(replies, contexts=None):
    """Return {"empty": [idx], "repeats_context": [idx]} for the given replies.

    A reply repeats context when, after case folding and whitespace trimming, it occurs as whole words in one of the
    context messages for that reply, or shares a run of REPEAT_WORDS words with one of them.
    """
    empty = []
    repeats = []
    for i, reply in enumerate(replies):
        if not reply.strip():
            empty.append(i)
            continue
        if contexts is not None and any(_repeats(reply, m) for m in contexts[i]):
            repeats.append(i)
    return {"empty": empty, "repeats_context": repeats}


REPEAT_WORDS = 8


def _words(text):
    return re.findall(r"\w+", text.casefold())


def _repeats(reply, message):
    rw, mw = _words(reply), _words(message)
    if not rw or not mw:
        return False
    if any(mw[k:k + len(rw)] == rw for k in range(len(mw) - len(rw) + 1)):
        return True
    if len(rw) < REPEAT_WORDS or len(mw) < REPEAT_WORDS:
        return False
    runs = {tuple(mw[k:k + REPEAT_WORDS]) for k in range(len(mw) - REPEAT_WORDS + 1)}
    return any(tuple(rw[k:k + REPEAT_WORDS]) in runs for k in range(len(rw) - REPEAT_WORDS + 1))


def style_stats(replies):
    """Return length, emoji, punctuation and language statistics for a list of reply strings."""
    n = len(replies)
    if n == 0:
        return {"count": 0}
    lengths = sorted(len(r) for r in replies)
    total_chars = sum(lengths) or 1
    emoji = 0
    punct = 0
    ends_q_or_x = 0
    scripts = {}
    for r in replies:
        for ch in r:
            if _is_emoji(ch):
                emoji += 1
            elif unicodedata.category(ch).startswith("P"):
                punct += 1
            s = _script(ch)
            if s:
                scripts[s] = scripts.get(s, 0) + 1
        stripped = r.rstrip()
        if stripped.endswith(("?", "!", ".")):
            ends_q_or_x += 1
    letters = sum(scripts.values()) or 1
    return {
        "count": n,
        "length_chars": {
            "min": lengths[0],
            "median": _quantile(lengths, 0.5),
            "p90": _quantile(lengths, 0.9),
            "max": lengths[-1],
        },
        "emoji_per_100_chars": round(100 * emoji / total_chars, 2),
        "punctuation_per_100_chars": round(100 * punct / total_chars, 2),
        "ends_with_terminal_punct_rate": round(ends_q_or_x / n, 3),
        "language_mix": {k: round(v / letters, 3) for k, v in sorted(scripts.items())},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replies")
    ap.add_argument("--context")
    args = ap.parse_args(argv)
    with open(args.replies, encoding="utf-8") as fh:
        replies = json.load(fh)
    contexts = None
    if args.context:
        with open(args.context, encoding="utf-8") as fh:
            contexts = json.load(fh)
        if len(contexts) != len(replies):
            print("context and replies differ in length", file=sys.stderr)
            return 2
    out = {"stats": style_stats(replies), "flags": flag_replies(replies, contexts)}
    json.dump(out, sys.stdout, indent=2, ensure_ascii=False, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
