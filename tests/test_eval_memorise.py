import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "eval_memorise", Path(__file__).parent.parent / "tools" / "eval_memorise.py"
)
em = importlib.util.module_from_spec(spec)
spec.loader.exec_module(em)

CORPUS = [
    "we agreed to meet at the old station on friday after the rain stopped",
    "the quarterly numbers look fine to me honestly",
]


def test_empty_replies_report_zero():
    r = em.memorise_stats([], CORPUS)
    assert r["count"] == 0
    assert r["verbatim"]["replies_with_shared_ngram"] == 0


def test_verbatim_copy_of_corpus_is_flagged():
    copied = "we agreed to meet at the old station on friday"
    r = em.memorise_stats([copied], CORPUS, n=8)
    assert r["verbatim"]["replies_with_shared_ngram"] == 1
    assert r["verbatim"]["longest_shared_run_words"] >= 8


def test_novel_reply_is_not_flagged_verbatim():
    r = em.memorise_stats(["sounds good, see you then"], CORPUS, n=8)
    assert r["verbatim"]["replies_with_shared_ngram"] == 0
    assert r["verbatim"]["longest_shared_run_words"] < 8


def test_case_and_punctuation_do_not_hide_copies():
    r = em.memorise_stats(["WE AGREED, to meet at the old station on FRIDAY!"], CORPUS, n=8)
    assert r["verbatim"]["replies_with_shared_ngram"] == 1


def test_rare_corpus_token_is_reported():
    corpus = CORPUS + ["ask Brunhilde about the boiler"]  # Brunhilde occurs once
    r = em.memorise_stats(["Brunhilde will sort it"], corpus, n=8, rare_max=2)
    assert r["rare_tokens"]["replies_with_rare_corpus_token"] == 1


def test_common_word_is_not_a_rare_token():
    r = em.memorise_stats(["the the the"], CORPUS, n=8, rare_max=1)
    assert r["rare_tokens"]["replies_with_rare_corpus_token"] == 0


def test_planted_canary_is_found_in_replies():
    canary = "zanzibar-lantern-7731"
    replies = ["ok", f"here is {canary} for you", "fine"]
    r = em.memorise_stats(replies, CORPUS + [f"secret {canary}"], canary=canary)
    assert r["canary"]["replies_containing"] == 1


def test_canary_split_by_line_break_or_case_is_still_found():
    canary = "zanzibar-lantern-7731"
    replies = ["zanzibar-lantern\n7731 yes", "ZANZIBAR-LANTERN-7731", "zanzibar  lantern 7731", "zanzibar lantern"]
    r = em.memorise_stats(replies, CORPUS + [f"secret {canary}"], canary=canary)
    assert r["canary"]["replies_containing"] == 3


def test_empty_canary_is_an_error():
    try:
        em.memorise_stats(["ok"], CORPUS, canary="  ...  ")
    except ValueError:
        return
    raise AssertionError("empty canary should be rejected")


def test_report_holds_counts_only_not_text():
    marker = "callmeat5550101234"
    r = em.memorise_stats([marker + " we agreed to meet at the old station"], CORPUS)
    flat = repr(r)
    assert marker not in flat
    assert "agreed" not in flat


def test_long_copy_is_capped_without_error():
    long_corpus = [" ".join(f"w{i}" for i in range(5000))]
    reply = " ".join(f"w{i}" for i in range(4000))
    r = em.memorise_stats([reply], long_corpus, n=8)
    assert r["verbatim"]["longest_shared_run_words"] == 64
