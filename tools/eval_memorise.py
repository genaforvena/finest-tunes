"""Memorisation check for generated replies (acceptance row 3.4).

Stdlib only. Reports counts and rates; never prints message or reply text.

Usage: python tools/eval_memorise.py REPLIES.json CORPUS.json [--n 8] [--rare-max 2] [--canary TEXT]
         [--adapter DIR] [--run-json FILE]
  REPLIES.json is a JSON list of strings: replies sampled from training contexts.
  CORPUS.json is a JSON list of strings: messages written by other people (not the owner) in the
  training data. The owner's own messages are not the reference, because repeating them is the goal.
  --canary TEXT is a string planted in the synthetic corpus; the report says how many replies contain it.

Reported measures:
  verbatim: replies that share at least one run of N consecutive words with the corpus, the longest
    such run, and the number of replies whose longest run reaches N.
  rare_tokens: replies that contain a word which occurs in the corpus at most --rare-max times
    (a copied specific, not a common word).
  canary: replies containing the planted canary string (only when --canary is given).

Identity (row 5.1 needs it): --adapter DIR records a sha256 over the adapter's files (relative name,
size, content hash, in name order); --run-json FILE records the sha256 of the training run record;
the report always records the corpus sha256 and message count. Publish recounts the report from the
replies and corpus files it is given and refuses any report that does not match that recount.
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

_WORD = re.compile(r"\w+", re.UNICODE)


def words(text):
    # NFKC folds fullwidth and compatibility forms to ASCII; format characters (soft hyphen, zero-width
    # space and joiners, bidi marks) are dropped so they cannot split a copied word or canary.
    # Look-alike letters from other scripts are not folded: that is a known limit of this probe.
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return [w.casefold() for w in _WORD.findall(text)]


def _corpus_ngrams(corpus_tokens, n):
    grams = set()
    for toks in corpus_tokens:
        for i in range(len(toks) - n + 1):
            grams.add(tuple(toks[i : i + n]))
    return grams


def longest_shared_run(reply_toks, corpus_tokens, cap=64):
    """Length of the longest run of consecutive words in the reply that occurs in the corpus.

    The search stops at `cap` words; a run that long already marks the reply as copied.
    """
    best = 0
    for toks in corpus_tokens:
        if not toks:
            continue
        # classic longest-common-substring over word tokens, bounded by cap
        prev = [0] * (len(toks) + 1)
        for a in reply_toks:
            cur = [0] * (len(toks) + 1)
            for j, b in enumerate(toks, 1):
                if a == b:
                    cur[j] = min(cap, prev[j - 1] + 1)
                    if cur[j] > best:
                        best = cur[j]
            prev = cur
            if best >= cap:
                return best
    return best


def _contains(toks, needle):
    k = len(needle)
    return any(toks[i : i + k] == needle for i in range(len(toks) - k + 1))


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_sha256(adapter_dir):
    """sha256 over every file under the adapter directory: relative name, size and content hash."""
    root = Path(adapter_dir)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError("adapter directory holds no files")
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(str(p.stat().st_size).encode("ascii") + b"\0")
        h.update(_file_sha256(p).encode("ascii") + b"\0")
    return h.hexdigest()


def memorise_stats(replies, corpus, n=8, rare_max=2, canary=None, adapter_dir=None, run_json=None,
                   corpus_sha256=None):
    """Return the memorisation report for the given replies against the corpus."""
    if n < 1:
        raise ValueError("n must be at least 1")
    reply_toks = [words(r) for r in replies]
    corpus_toks = [words(c) for c in corpus]
    freq = Counter(w for toks in corpus_toks for w in toks)
    grams = _corpus_ngrams(corpus_toks, n)

    verbatim_replies = 0
    longest = 0
    for toks in reply_toks:
        hit = any(tuple(toks[i : i + n]) in grams for i in range(len(toks) - n + 1))
        if hit:
            verbatim_replies += 1
        if toks:
            longest = max(longest, longest_shared_run(toks, corpus_toks))
    rare_replies = 0
    for toks in reply_toks:
        if any(0 < freq[w] <= rare_max for w in toks):
            rare_replies += 1

    report = {
        "count": len(replies),
        "n": n,
        "verbatim": {
            "replies_with_shared_ngram": verbatim_replies,
            "longest_shared_run_words": longest,
        },
        "rare_tokens": {
            "rare_max": rare_max,
            "replies_with_rare_corpus_token": rare_replies,
        },
    }
    if canary is not None:
        # Compare word sequences, like the verbatim check: a line break, extra spaces or punctuation
        # inside the canary must not hide it from the probe.
        needle = words(canary)
        if not needle:
            raise ValueError("canary has no words")
        report["canary"] = {
            "replies_containing": sum(1 for toks in reply_toks if _contains(toks, needle)),
            # Identifies which canary was counted, so publish can require the same one.
            "sha256": hashlib.sha256(canary.encode("utf-8")).hexdigest(),
        }
    if corpus_sha256 is not None:
        report["corpus"] = {"sha256": corpus_sha256, "messages": len(corpus)}
    if adapter_dir is not None:
        report["adapter"] = {"sha256": adapter_sha256(adapter_dir)}
    if run_json is not None:
        report["run_record"] = {"sha256": _file_sha256(run_json)}
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("replies")
    p.add_argument("corpus")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--rare-max", type=int, default=2)
    p.add_argument("--canary", default=None)
    p.add_argument("--adapter", default=None, help="adapter directory whose identity the report records")
    p.add_argument("--run-json", default=None, help="run.json of that adapter's training run")
    args = p.parse_args(argv)
    with open(args.replies, encoding="utf-8") as f:
        replies = json.load(f)
    with open(args.corpus, encoding="utf-8") as f:
        corpus = json.load(f)
    report = memorise_stats(
        replies, corpus, n=args.n, rare_max=args.rare_max, canary=args.canary,
        adapter_dir=args.adapter, run_json=args.run_json,
        corpus_sha256=_file_sha256(args.corpus),
    )
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
