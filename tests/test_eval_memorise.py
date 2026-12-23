import hashlib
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
    # the report identifies the canary as the exact text given, not as its word sequence
    assert r["canary"]["sha256"] == hashlib.sha256(canary.encode("utf-8")).hexdigest()


def test_a_copy_shorter_than_n_is_not_verbatim():
    # 7 words of a corpus message share no 8-gram, but the longest run is still 7
    r = em.memorise_stats(["we agreed to meet at the old"], CORPUS, n=8)
    assert r["verbatim"]["replies_with_shared_ngram"] == 0
    assert r["verbatim"]["longest_shared_run_words"] == 7
    r = em.memorise_stats(["zanzibar and then lantern and then 7731"], CORPUS,
                          canary="zanzibar-lantern-7731")
    assert r["canary"]["replies_containing"] == 0


def test_an_exactly_n_word_copy_is_flagged():
    # the only window is the last one, so an off-by-one range or a strict bound misses it
    r = em.memorise_stats(["we agreed to meet at the old station"], CORPUS, n=8)
    assert r["verbatim"]["replies_with_shared_ngram"] == 1



def test_a_corpus_message_of_exactly_n_words_is_one_ngram():
    # the only window of an 8-word corpus message is the last one; dropping it loses the match
    corpus = ["the quarterly numbers look fine to me honestly"]
    r = em.memorise_stats(["the quarterly numbers look fine to me honestly"], corpus, n=8)
    assert r["verbatim"]["replies_with_shared_ngram"] == 1


def test_a_token_at_exactly_rare_max_is_rare():
    corpus = CORPUS + ["Brunhilde asked again", "Brunhilde left"]  # Brunhilde occurs twice
    r = em.memorise_stats(["Brunhilde will sort it"], corpus, n=8, rare_max=2)
    assert r["rare_tokens"]["replies_with_rare_corpus_token"] == 1
    r = em.memorise_stats(["Brunhilde will sort it"], corpus, n=8, rare_max=1)
    assert r["rare_tokens"]["replies_with_rare_corpus_token"] == 0


def test_a_zero_n_is_rejected():
    try:
        em.memorise_stats(["anything"], CORPUS, n=0)
    except ValueError:
        return
    raise AssertionError("n=0 should be rejected")


def test_the_shared_run_stops_at_the_cap_without_reading_further():
    # a 200-word copy is reported at the cap, not its full length
    long_corpus = [" ".join(f"w{i}" for i in range(200))]
    r = em.memorise_stats([" ".join(f"w{i}" for i in range(200))], long_corpus)
    assert r["verbatim"]["longest_shared_run_words"] == 64


def test_the_longest_run_is_the_cap_itself_at_the_boundary():
    # a run of exactly cap words is reported as cap, and the cap does not shorten a shorter run
    words64 = " ".join(f"w{i}" for i in range(64))
    r = em.memorise_stats([words64], [words64], n=8)
    assert r["verbatim"]["longest_shared_run_words"] == 64
    words32 = " ".join(f"w{i}" for i in range(32))
    r = em.memorise_stats([words32], [words32], n=8)
    assert r["verbatim"]["longest_shared_run_words"] == 32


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


def test_report_records_adapter_and_run_record_identity(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights-a")
    (adapter / "adapter_config.json").write_text('{"r": 8}')
    run = tmp_path / "run.json"
    run.write_text('{"seed": 1}')
    r = em.memorise_stats(["ok"], CORPUS, adapter_dir=adapter, run_json=run)
    assert len(r["adapter"]["sha256"]) == 64
    assert len(r["run_record"]["sha256"]) == 64
    # a different adapter file gives a different identity
    (adapter / "adapter_model.safetensors").write_bytes(b"weights-b")
    r2 = em.memorise_stats(["ok"], CORPUS, adapter_dir=adapter, run_json=run)
    assert r2["adapter"]["sha256"] != r["adapter"]["sha256"]
    assert r2["run_record"]["sha256"] == r["run_record"]["sha256"]


def test_adapter_identity_needs_files(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    try:
        em.memorise_stats(["ok"], CORPUS, adapter_dir=empty)
    except ValueError:
        return
    raise AssertionError("an adapter with no files should be rejected")


def test_fullwidth_and_format_characters_do_not_hide_canary():
    # Evaluator probe (row 3.4): fullwidth letters and soft hyphens missed the canary before NFKC and
    # format-character stripping. A Cyrillic look-alike is still not folded (a known limit, not tested).
    canary = "zanzibar-lantern-7731"
    replies = ["ｚａｎｚｉｂａｒ-ｌａｎｔｅｒｎ-７７３１", "zanzi­bar-lantern-7731", "zanzibar​-lantern-7731"]
    r = em.memorise_stats(replies, CORPUS + [f"secret {canary}"], canary=canary)
    assert r["canary"]["replies_containing"] == 3


def test_fullwidth_copy_is_flagged_verbatim():
    r = em.memorise_stats(["Ｗｅ agreed to meet at the old station on friday"], CORPUS, n=8)
    assert r["verbatim"]["replies_with_shared_ngram"] == 1
