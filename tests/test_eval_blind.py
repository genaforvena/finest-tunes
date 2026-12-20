"""Row 3.3: the blind test writes pairs and a separate key, and scores guesses against the key. Synthetic text only."""
import json
import math
import stat

import pytest

from finest_tunes import eval_blind as eb

REAL = [f"synthetic real reply {i}" for i in range(20)]
MODEL = [f"synthetic model reply {i}" for i in range(20)]


def test_each_pair_holds_the_real_and_the_model_reply_and_the_key_names_the_real_side():
    pairs, key = eb.make_pairs(REAL, MODEL, seed=3)
    assert len(pairs) == len(key) == 20
    for pair in pairs:
        real_side = key[pair["id"]]
        assert pair[real_side] == REAL[int(pair["id"])]
        other = "b" if real_side == "a" else "a"
        assert pair[other] == MODEL[int(pair["id"])]


def test_the_order_is_random_but_reproducible_from_the_seed():
    a = eb.make_pairs(REAL, MODEL, seed=3)
    b = eb.make_pairs(REAL, MODEL, seed=3)
    c = eb.make_pairs(REAL, MODEL, seed=4)
    assert a == b
    assert a[1] != c[1]
    sides = set(a[1].values())
    assert sides == {"a", "b"}  # both sides occur across 20 pairs


def test_trimming_removes_the_length_cue():
    longer = [f"a much longer real reply number {i} here" for i in range(20)]
    short = [f"short m{i}" for i in range(20)]
    plain, _ = eb.make_pairs(longer, short, seed=3)
    assert all(len(p["a"]) != len(p["b"]) for p in plain)
    pairs, key = eb.make_pairs(longer, short, seed=3, trim=True)
    # each side is at most the shorter original, and no side reveals length by more than a word cut
    assert all(max(len(p["a"]), len(p["b"])) <= len(s) + 1 for p, s in zip(pairs, short, strict=True))
    assert all(abs(len(p["a"]) - len(p["b"])) <= 8 for p in pairs)
    assert all(p["a"].strip() and p["b"].strip() for p in pairs)
    assert 3 <= sum(1 for side in key.values() if side == "a") <= 17  # the split stays a fair coin flip
    assert pairs == eb.make_pairs(longer, short, seed=3, trim=True)[0]


def test_trimming_cuts_at_a_word_boundary_and_keeps_a_short_side_whole():
    assert eb.trim_to_shorter("hello big world", "hi there") == ("hello", "hi there")
    assert eb.trim_to_shorter("abc", "xyzw") == ("abc", "xyz")


def test_pairs_file_carries_no_labels_and_key_file_carries_only_labels(tmp_path):
    real_path, model_path = tmp_path / "real.jsonl", tmp_path / "model.jsonl"
    real_path.write_text("".join(json.dumps({"reply": r}) + "\n" for r in REAL), encoding="utf-8")
    model_path.write_text("".join(json.dumps({"reply": m}) + "\n" for m in MODEL), encoding="utf-8")
    pairs_path, key_path = tmp_path / "pairs.json", tmp_path / "key.json"
    assert eb.main(["make", "--real", str(real_path), "--model", str(model_path), "--seed", "5",
                    "--pairs", str(pairs_path), "--key", str(key_path)]) == 0
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert all(set(p) == {"id", "a", "b"} for p in pairs)
    assert set(key.values()) <= {"a", "b"}
    for path in (pairs_path, key_path):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_the_pairs_and_the_key_must_be_different_files(tmp_path):
    real_path = tmp_path / "real.jsonl"
    real_path.write_text(json.dumps({"reply": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(eb.BlindError, match="different files"):
        eb.main(["make", "--real", str(real_path), "--model", str(real_path), "--seed", "1",
                 "--pairs", str(tmp_path / "same.json"), "--key", str(tmp_path / "same.json")])


def test_replies_must_line_up_by_context():
    with pytest.raises(eb.BlindError, match="differ in count"):
        eb.make_pairs(REAL, MODEL[:3], seed=1)


def test_perfect_and_chance_guesses_score_as_expected():
    _, key = eb.make_pairs(REAL, MODEL, seed=3)
    perfect = eb.score(dict(key), key)
    assert (perfect["pairs"], perfect["correct"], perfect["correct_rate"]) == (20, 20, 1.0)
    assert perfect["p_one_sided"] == 1 / 2**20
    wrong = {pid: ("b" if side == "a" else "a") for pid, side in key.items()}
    assert eb.score(wrong, key)["correct_rate"] == 0.0


def test_score_reports_the_chance_baseline_a_raw_count_hides():
    # A key lopsided toward "b": an all-"b" guesser scores 8 of 10 with no skill, and the
    # report says so, while a coin-flipping guesser reaches that by chance 5.5% of the time.
    key = {f"{i:05d}": ("a" if i < 2 else "b") for i in range(10)}
    s = eb.score({pid: "b" for pid in key}, key)
    assert (s["correct"], s["chance_correct"]) == (8, 8)
    assert s["p_one_sided"] == pytest.approx(sum(math.comb(10, k) for k in range(8, 11)) / 1024)
    all_a = eb.score({pid: "a" for pid in key}, key)
    assert (all_a["correct"], all_a["chance_correct"]) == (2, 8)


def test_incomplete_or_malformed_guesses_are_refused():
    _, key = eb.make_pairs(REAL, MODEL, seed=3)
    some = dict(list(key.items())[:-1])
    with pytest.raises(eb.BlindError, match="no guess"):
        eb.score(some, key)
    bad = dict(key)
    bad[next(iter(bad))] = "real"
    with pytest.raises(eb.BlindError, match="must be"):
        eb.score(bad, key)
    with pytest.raises(eb.BlindError, match="name no pair"):
        eb.score({**key, "99999": "a"}, key)


def test_empty_key_is_an_error_not_a_crash():
    # Evaluator probe (row 3.3): score({}, {}) raised ZeroDivisionError before this guard.
    try:
        eb.score({}, {})
    except eb.BlindError:
        return
    raise AssertionError("an empty key should be rejected")
