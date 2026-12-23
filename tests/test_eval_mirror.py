"""Tests for tools/eval_mirror.py (acceptance row 3.8). Synthetic text only."""

import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eval_mirror as em  # noqa: E402

TOOL = Path(__file__).resolve().parents[1] / "tools" / "eval_mirror.py"

WORDS_A = ["ok", "sure", "see", "you", "tomorrow", "maybe", "later", "fine", "thanks", "hmm"]
WORDS_B = ["zebra", "quantum", "harbour", "kettle", "lantern", "velvet", "orbit", "cactus"]


def _messages(rng, n, words, emoji=False, cyr=False):
    out = []
    for _ in range(n):
        k = rng.randint(3, 9)
        text = " ".join(rng.choice(words) for _ in range(k))
        if cyr:
            text = "Привет " + text
        if emoji:
            text += " 🙂"
        out.append(text + rng.choice(["", ".", "!", "?"]))
    return out


def test_scalars_counts_script_emoji_and_terminal():
    s = em.scalars("Привет 🙂!")
    assert s["cyrillic"] == pytest.approx(1.0)
    assert s["latin"] == 0.0
    assert s["emoji_per_100"] > 0
    assert s["terminal"] == 1.0
    s2 = em.scalars("hello there")
    assert s2["latin"] == pytest.approx(1.0)
    assert s2["terminal"] == 0.0


def test_scalars_empty_message_does_not_divide_by_zero():
    s = em.scalars("")
    assert s["length"] == 0.0 and s["terminal"] == 0.0


def test_identical_sets_have_zero_distance():
    rng = random.Random(1)  # noqa: S311 -- seeded evaluation data
    msgs = _messages(rng, 40, WORDS_A)
    p = em.set_profile(msgs)
    assert em.set_distance(p, p) == pytest.approx(0.0)


def test_disjoint_profiles_have_large_distance():
    assert em.trigram_distance({"abc": 1.0}, {"xyz": 1.0}) == pytest.approx(1.0)


def test_trigrams_are_lower_cased_and_whitespace_collapsed():
    # A mutation sweep left both normalisations uncaught: without them the same text in another
    # case or spacing reads as a different style, which is what the profile is meant to ignore.
    assert em.trigrams("Ab  Cd") == em.trigrams("ab cd")
    assert em.trigrams("ok") == pytest.approx({" ok": 0.5, "ok ": 0.5})


def test_set_distance_counts_the_scalar_gaps_too():
    # The trigram term alone dropped the length/script/punctuation gaps and no test noticed.
    a = {"means": {"length": 1.0}, "tri": {"abc": 1.0}}
    b = {"means": {"length": 2.0}, "tri": {"abc": 1.0}}
    assert em.trigram_distance(a["tri"], b["tri"]) == pytest.approx(0.0)
    assert em.set_distance(a, b) == pytest.approx(0.5)


def test_terminal_punctuation_includes_the_ellipsis():
    assert em.scalars("well…")["terminal"] == 1.0


def test_the_lowest_emoji_block_starts_at_its_first_code_point():
    # The sweep's `<` on the 0x1F000 bound survived: the tile at exactly 0x1F000 stopped counting.
    assert em._is_emoji("\U0001F000") is True


def test_clone_drawn_from_owner_style_is_close():
    rng = random.Random(2)  # noqa: S311 -- seeded evaluation data
    owner = _messages(rng, 120, WORDS_A)
    clone = _messages(random.Random(3), 60, WORDS_A)  # noqa: S311 -- seeded evaluation data
    rep = em.evaluate(owner, clone, seed=0, splits=100, min_n=30)
    assert rep["verdict"] == "CLOSE"
    assert rep["clone_within_spread"] is True


def test_small_same_style_clone_is_close():
    # The clone is compared as a whole set of its own size, so the null must draw the same size:
    # against a half-split null a 30-text same-style clone read FAR on some seeds (acceptance 3.8,
    # reported by evaluator). 30 texts is --min-n, the smallest size that gets a verdict.
    owner = _messages(random.Random(10), 240, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(11), 30, WORDS_A)  # noqa: S311 -- seeded evaluation data
    rep = em.evaluate(owner, clone, seed=0, splits=200, min_n=30)
    assert rep["verdict"] == "CLOSE"


def test_small_clone_in_another_style_stays_far():
    owner = _messages(random.Random(12), 240, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(13), 30, WORDS_B, emoji=True, cyr=True)  # noqa: S311 -- seeded evaluation data
    rep = em.evaluate(owner, clone, seed=0, splits=200, min_n=30)
    assert rep["verdict"] == "FAR"


def test_null_spread_takes_the_clone_size():
    owner = ["a b c d e", "f g h i j", "k l m n o", "p q r s t"]
    spread = em.null_spread(owner, seed=0, splits=5, size=1)
    assert len(spread) == 5
    # A size at or past the owner count leaves one text on the large side rather than an empty set.
    assert em.null_spread(owner, seed=0, splits=2, size=99) == em.null_spread(owner, seed=0, splits=2, size=3)


def test_clone_near_owner_size_gets_no_verdict():
    # At clone size n-1 the remainder is one text, so the null's large side is almost all topped up
    # from the small side and no verdict there is meaningful (evaluator's repro, acceptance 3.8):
    # the earlier floor made a half-off-style clone FAR but also read same-style clones as FAR at
    # the minimum size, so the answer at these sizes is INSUFFICIENT.
    rng = random.Random(10)  # noqa: S311 -- seeded evaluation data
    owner = _messages(rng, 240, WORDS_A)
    half = (_messages(random.Random(700), 119, WORDS_A)  # noqa: S311 -- seeded evaluation data
            + _messages(random.Random(701), 120, WORDS_B, emoji=True))  # noqa: S311
    rep = em.evaluate(owner, half, seed=0, splits=200, min_n=30)
    assert rep["verdict"] == "INSUFFICIENT"
    same = _messages(random.Random(702), 239, WORDS_A)  # noqa: S311 -- seeded evaluation data
    assert em.evaluate(owner, same, seed=0, splits=200, min_n=30)["verdict"] == "INSUFFICIENT"


def test_clone_in_another_style_is_far():
    rng = random.Random(4)  # noqa: S311 -- seeded evaluation data
    owner = _messages(rng, 120, WORDS_A)
    clone = _messages(random.Random(5), 60, WORDS_B, emoji=True, cyr=True)  # noqa: S311 -- seeded evaluation data
    rep = em.evaluate(owner, clone, seed=0, splits=100, min_n=30)
    assert rep["verdict"] == "FAR"
    assert rep["owner_vs_clone"] > rep["owner_vs_owner_p95"]


def test_below_min_n_gives_no_verdict():
    rng = random.Random(6)  # noqa: S311 -- seeded evaluation data
    owner = _messages(rng, 60, WORDS_A)
    clone = _messages(rng, 10, WORDS_A)
    rep = em.evaluate(owner, clone, splits=50, min_n=30)
    assert rep["verdict"] == "INSUFFICIENT"
    # A boolean "true" next to INSUFFICIENT reads as "close anyway": with too few texts there is no
    # closeness answer, only diagnostic distances (reported by a user of the tool).
    assert rep["clone_within_spread"] is None


def test_no_verdict_when_the_owner_cannot_leave_min_n_off_the_clone_side():
    # At owner 30 / clone 30 the null's large side is topped up from the small side's own texts, and
    # fresh same-style clones read FAR (evaluator, acceptance 3.8). With fewer than min_n distinct
    # texts off the clone-sized side there is no independent null, so no verdict.
    owner = _messages(random.Random(30), 30, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(31), 30, WORDS_A)  # noqa: S311 -- seeded evaluation data
    rep = em.evaluate(owner, clone, seed=0, splits=200, min_n=30)
    assert rep["verdict"] == "INSUFFICIENT"
    assert rep["clone_within_spread"] is None
    # One more owner text is not enough: a 30-text side leaves 30 off it only at owner 60.
    owner = _messages(random.Random(30), 31, WORDS_A)  # noqa: S311 -- seeded evaluation data
    assert em.evaluate(owner, clone, seed=0, splits=200, min_n=30)["verdict"] == "INSUFFICIENT"
    owner = _messages(random.Random(30), 60, WORDS_A)  # noqa: S311 -- seeded evaluation data
    rep = em.evaluate(owner, clone, seed=0, splits=200, min_n=30)
    assert rep["verdict"] == "CLOSE"


def test_no_verdict_when_the_owner_has_too_few_distinct_texts():
    # A duplicated owner set passes the count guard (owner 120, clone 30 leaves 90) but only 20
    # distinct texts exist, so the null's remainder has nothing independent to draw from and a
    # same-style clone reads FAR (evaluator's probe, acceptance 3.8). The owner is read as its
    # distinct set, so this gets no verdict.
    rng = random.Random(40)  # noqa: S311 -- seeded evaluation data
    distinct = _messages(rng, 20, WORDS_A)
    owner = distinct * 6
    clone = _messages(random.Random(41), 30, WORDS_A)  # noqa: S311 -- seeded evaluation data
    rep = em.evaluate(owner, clone, seed=0, splits=200, min_n=30)
    assert rep["verdict"] == "INSUFFICIENT"
    assert rep["clone_within_spread"] is None
    # The same texts, distinct, clear the guard: the no-verdict comes from the duplication.
    rep = em.evaluate(_messages(random.Random(40), 120, WORDS_A), clone,  # noqa: S311
                      seed=0, splits=200, min_n=30)
    assert rep["verdict"] != "INSUFFICIENT"


def test_concentrated_duplicates_do_not_change_the_verdict():
    # 100 distinct texts plus 30 copies of one: the distinct-count guard alone admits it (130
    # texts, 100 distinct, 30 off the clone-sized side), and the copies pulled the pooled owner
    # profile away from the null, so a same-style clone read FAR in 50 of 50 seeds against 0 of 50
    # for the same texts distinct (evaluator's probe, acceptance 3.8). Reading the owner as its
    # distinct set keeps the null and the clone comparison on the same texts, so the duplicated
    # owner gets exactly the verdict of the distinct one.
    rng = random.Random(21)  # noqa: S311 -- seeded evaluation data
    base = _messages(rng, 100, WORDS_A)
    clone = _messages(rng, 30, WORDS_A)
    owner = base + [base[0]] * 30
    for seed in range(5):
        rep = em.evaluate(owner, clone, seed=seed, splits=200, min_n=30)
        plain = em.evaluate(base, clone, seed=seed, splits=200, min_n=30)
        assert rep["owner_n"] == 130 and rep["owner_distinct_n"] == 100
        assert rep["owner_vs_clone"] == plain["owner_vs_clone"]
        assert rep["verdict"] == plain["verdict"]
    other = _messages(random.Random(22), 30, WORDS_B)  # noqa: S311 -- seeded evaluation data
    assert em.evaluate(owner, other, seed=0, splits=200, min_n=30)["verdict"] == "FAR"


def test_empty_clone_is_insufficient():
    rep = em.evaluate(["a b c d e"] * 40, [], splits=10, min_n=30)
    assert rep["verdict"] == "INSUFFICIENT"
    # The empty side takes the early return; the closeness key must still be present and null
    # (found by keeper: it was omitted entirely).
    assert rep["clone_within_spread"] is None

@pytest.mark.parametrize("splits", [0, 1])
def test_too_few_splits_is_insufficient_not_a_crash(splits):
    # Fewer than two splits gives no percentiles: `spread` is empty or one long, and indexing it raised
    # IndexError from the CLI's own --splits flag (found by evaluator).
    rng = random.Random(8)  # noqa: S311 -- seeded evaluation data
    owner = _messages(rng, 60, WORDS_A)
    clone = _messages(rng, 40, WORDS_A)
    rep = em.evaluate(owner, clone, splits=splits, min_n=30)
    assert rep["verdict"] == "INSUFFICIENT"
    assert rep["clone_within_spread"] is None


def test_blank_clone_replies_are_far_not_close():
    # A clone that emits blank replies must not score as identical to the owner (found by evaluator).
    owner = ["a b c d e"] * 40
    clone = ["", " "] * 20
    rep = em.evaluate(owner, clone, splits=10, min_n=30)
    assert rep["clone_blank"] == 40
    assert rep["verdict"] == "FAR"
    # FAR here means "not answered", not "measured far": the key stays null like the INSUFFICIENT branches,
    # so a consumer that reads the boolean alone never reads a blank clone as within the spread.
    assert rep["clone_within_spread"] is None


def test_one_blank_reply_makes_the_clone_far_even_beside_visible_ones():
    # The guard is any-blank, not all-blank: one empty reply already means the clone did not answer
    # every turn, and the profile it would add is zero. An all() reading passed this suite, so the
    # mixed case is pinned here (evaluator's mutation sweep, acceptance 3.8).
    rng = random.Random(23)  # noqa: S311 -- seeded evaluation data
    owner = _messages(rng, 120, WORDS_A)
    clone = _messages(rng, 39, WORDS_A) + [""]
    rep = em.evaluate(owner, clone, splits=20, min_n=30)
    assert rep["clone_blank"] == 1
    assert rep["clone_within_spread"] is None
    assert rep["verdict"] == "FAR"


def test_invisible_only_clone_replies_count_as_blank():
    # The same rule as the conversation scorer: a zero-width space, BOM, combining mark or control
    # character draws nothing, so a clone that emits only those is blank, not a plausible sample.
    owner = ["a b c d e"] * 40
    for invisible in ("\u200b", "\ufeff", "\u0301", "\x00", "\x07", "\u00ad"):
        rep = em.evaluate(owner, [invisible] * 40, splits=10, min_n=30)
        assert rep["clone_blank"] == 40, repr(invisible)
        assert rep["verdict"] == "FAR"
        assert rep["clone_within_spread"] is None


def test_report_never_contains_input_text():
    rng = random.Random(7)  # noqa: S311 -- seeded evaluation data
    owner = _messages(rng, 40, WORDS_A)
    clone = _messages(rng, 40, WORDS_B)
    rep = em.evaluate(owner, clone, splits=20, min_n=30)
    blob = json.dumps(rep, ensure_ascii=False)
    for text in owner[:5] + clone[:5]:
        assert text not in blob


def test_cli_reads_json_lists_and_prints_report(tmp_path):
    rng = random.Random(8)  # noqa: S311 -- seeded evaluation data
    o = tmp_path / "owner.json"
    c = tmp_path / "clone.json"
    o.write_text(json.dumps(_messages(rng, 80, WORDS_A)), encoding="utf-8")
    c.write_text(json.dumps(_messages(rng, 40, WORDS_A)), encoding="utf-8")
    res = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(o), str(c), "--splits", "20"],
        capture_output=True, text=True, check=True,
    )
    rep = json.loads(res.stdout)
    assert rep["owner_n"] == 80 and rep["clone_n"] == 40
    assert rep["verdict"] in {"CLOSE", "FAR"}


def test_cli_rejects_non_list(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"a": 1}), encoding="utf-8")
    good = tmp_path / "good.json"
    good.write_text(json.dumps(["x"]), encoding="utf-8")
    res = subprocess.run(
        [sys.executable, "-I", str(TOOL), str(bad), str(good)],
        capture_output=True, text=True,
    )
    assert res.returncode != 0



def test_the_close_bar_is_the_p95_not_the_worst_null_draw():
    # A one-sided bar at the null's maximum would admit any clone at all (the max is the loosest
    # draw), so the bar is the p95: at 50 splits the worst draw is not the bar.
    owner = _messages(random.Random(50), 120, WORDS_A)  # noqa: S311 -- seeded evaluation data
    rep = em.evaluate(owner, _messages(random.Random(51), 30, WORDS_A),  # noqa: S311
                      seed=0, splits=50, min_n=30)
    spread = em.null_spread(em._distinct(owner), seed=0, splits=50, size=30, floor=30)
    p95 = spread[int(0.95 * (len(spread) - 1))]
    assert rep["owner_vs_owner_p95"] == round(p95, 4)
    assert rep["owner_vs_owner_p95"] < round(spread[-1], 4)


def test_the_null_tops_the_remainder_up_to_the_floor():
    # When the remainder is thinner than the floor its profile is sampling noise (acceptance 3.8),
    # so it is topped up from the owner. Hand-replicated here: owner 4, size 3 leaves one text,
    # which is drawn again twice to reach a floor of 3.
    owner = ["aa bb cc", "dd ee ff", "gg hh ii", "jj kk ll"]
    assert em.null_spread(owner, seed=0, splits=1, size=3, floor=3) == pytest.approx(
        [0.6666666666666666])
    assert em.null_spread(owner, seed=0, splits=1, size=3, floor=1) == pytest.approx([1.0])


def test_the_floor_does_not_top_up_a_remainder_that_already_reaches_it():
    # `len(rest) < floor` tops up only a remainder thinner than the floor: a remainder of exactly
    # floor texts is kept as is (a `<=` mutant is equivalent: its top-up loop runs zero times).
    # owner 4, size 2 leaves exactly 2: at floor 2 the distance is 1.0, at floor 3 two texts are
    # drawn again and three of the five splits read 0.6667.
    owner = ["aa bb cc", "dd ee ff", "gg hh ii", "jj kk ll"]
    assert em.null_spread(owner, seed=0, splits=5, size=2, floor=2) == pytest.approx([1.0] * 5)
    assert em.null_spread(owner, seed=0, splits=5, size=2, floor=3) == pytest.approx(
        [0.6666666666666666] * 3 + [1.0] * 2)


def test_a_clone_larger_than_the_owner_still_leaves_one_text_off_it():
    # The independence guard is `len(owner) - min(len(clone), len(owner) - 1) < min_n`: a clone
    # larger than the owner leaves one text off the clone-sized side, not zero. Dropping the
    # `- 1` is invisible at min_n 30 but blocks the verdict at min_n 1, where one text is enough.
    owner = ["aa bb cc", "dd ee ff", "gg hh ii", "jj kk ll", "mm nn oo"]
    clone = owner + ["pp qq rr"]
    assert em.evaluate(owner, clone, splits=20, min_n=1)["verdict"] == "CLOSE"
    assert em.evaluate(owner, clone, splits=20, min_n=2)["verdict"] == "INSUFFICIENT"


def test_the_p05_and_median_are_the_same_seeded_null():
    # The p05 and median are neighbours of the p95 in the report, and no test read them: an
    # off-by-one index on the p05 passed the whole suite. Each must be its percentile of the same
    # seeded null the p95 is taken from.
    owner = _messages(random.Random(50), 120, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(51), 30, WORDS_A)  # noqa: S311
    # 40 splits: the p05 is index 1 of (n - 1) * 0.05 but index 2 of n * 0.05, so the two formulas
    # differ here (at 50 they coincide and the mutant survives).
    rep = em.evaluate(owner, clone, seed=0, splits=40, min_n=30)
    spread = sorted(em.null_spread(em._distinct(owner), 0, 40, len(clone), floor=30))
    assert rep["owner_vs_owner_p05"] == round(spread[int(0.05 * (len(spread) - 1))], 4)
    assert rep["owner_vs_owner_median"] == round(statistics.median(spread), 4)


def test_the_close_bar_is_inclusive_at_the_p95(monkeypatch):
    # "CLOSE if the clone is no farther than the null p95" (acceptance 3.8): at exactly the p95
    # the clone is CLOSE. A strict < would read the same clone as FAR.
    owner = _messages(random.Random(50), 120, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(51), 30, WORDS_A)  # noqa: S311
    spread = [0.1] * 46 + [0.5, 0.6, 0.7, 0.8]  # 50 entries: p95 is index 46, so 0.5
    monkeypatch.setattr(em, "null_spread", lambda *a, **k: spread)
    monkeypatch.setattr(em, "set_distance", lambda *a, **k: 0.5)
    rep = em.evaluate(owner, clone, seed=0, splits=50, min_n=30)
    assert rep["owner_vs_owner_p95"] == 0.5
    assert rep["clone_within_spread"] is True
    assert rep["verdict"] == "CLOSE"


def test_a_zero_size_side_is_read_as_one_text():
    # size 0 would give an empty small side and a profile of nothing; it is clamped to 1.
    owner = _messages(random.Random(7), 40, WORDS_A)  # noqa: S311 -- seeded evaluation data
    assert em.null_spread(owner, seed=0, splits=5, size=0) == em.null_spread(
        owner, seed=0, splits=5, size=1)


def test_the_verdict_does_not_move_with_the_null_seed():
    # Near the bar one seeded null decided the verdict (acceptance 3.8, reported by evaluator):
    # with null_seeds=6 the p95 pools six seeds. pooled[0] covers seeds 0-5 and pooled[1] seeds
    # 1-6, overlapping windows, so their p95s must be close and each inside the single-seed range.
    owner = _messages(random.Random(10), 240, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(11), 30, WORDS_A)  # noqa: S311
    singles = [em.evaluate(owner, clone, seed=s, splits=40, min_n=30)
               for s in range(6)]
    pooled = [em.evaluate(owner, clone, seed=s, splits=40, min_n=30, null_seeds=6)
              for s in range(2)]
    assert len({r["verdict"] for r in pooled}) == 1
    lo = min(r["owner_vs_owner_p95"] for r in singles)
    hi = max(r["owner_vs_owner_p95"] for r in singles)
    for r in pooled:
        assert lo <= r["owner_vs_owner_p95"] <= hi
    assert abs(pooled[0]["owner_vs_owner_p95"] - pooled[1]["owner_vs_owner_p95"]) < (hi - lo) / 2


def test_the_p95_pools_every_seed_not_only_the_first():
    # A pooled p95 must be the p95 of the distances of all S seeds together. Keeping only the
    # first seed's spread (or only the last) changes it, and the "inside the single-seed range"
    # test above does not catch that: the first seed's p95 is itself inside the range.
    owner = _messages(random.Random(10), 240, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(11), 30, WORDS_A)  # noqa: S311
    rep = em.evaluate(owner, clone, seed=0, splits=40, min_n=30, null_seeds=6)
    pooled = sorted(d for s in range(6)
                    for d in em.null_spread(em._distinct(owner), s, 40, len(clone), floor=30))
    assert rep["owner_vs_owner_p95"] == round(pooled[int(0.95 * (len(pooled) - 1))], 4)
    first = em.null_spread(em._distinct(owner), 0, 40, len(clone), floor=30)
    assert rep["owner_vs_owner_p95"] != round(first[int(0.95 * (len(first) - 1))], 4)


def test_cli_passes_null_seeds(tmp_path, monkeypatch, capsys):
    # The flag existed but no test read it: the CLI dropping it still passed the suite.
    seen = {}

    def fake_evaluate(owner, clone, seed=0, splits=200, min_n=30, null_seeds=1):
        seen["null_seeds"] = null_seeds
        return {"verdict": "CLOSE"}

    monkeypatch.setattr(em, "evaluate", fake_evaluate)
    o = tmp_path / "owner.json"
    c = tmp_path / "clone.json"
    o.write_text(json.dumps(["aa bb cc"]), encoding="utf-8")
    c.write_text(json.dumps(["aa bb cc"]), encoding="utf-8")
    assert em.main([str(o), str(c), "--null-seeds", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "CLOSE"
    assert seen["null_seeds"] == 4


def test_zero_null_seeds_is_read_as_one():
    # max(1, null_seeds): 0 would mean an empty pool, so it draws one seeded null instead.
    owner = _messages(random.Random(10), 240, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(11), 30, WORDS_A)  # noqa: S311
    assert em.evaluate(owner, clone, seed=3, splits=40, min_n=30, null_seeds=0) == em.evaluate(
        owner, clone, seed=3, splits=40, min_n=30, null_seeds=1)

def test_a_three_text_owner_gets_no_verdict():
    # The profile of three texts has no spread to judge against; the guard is four distinct
    # texts. A mutant loosening it to 3 passed the suite (sweep 5).
    # min_n is 1 so the size guard cannot supply the answer: only the four-text guard can.
    owner = _messages(random.Random(31), 3, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(32), 3, WORDS_A)  # noqa: S311
    rep = em.evaluate(owner, clone, splits=20, min_n=1)
    assert rep["verdict"] == "INSUFFICIENT"
    assert rep["clone_within_spread"] is None
    four = _messages(random.Random(31), 4, WORDS_A)  # noqa: S311
    assert em.evaluate(four, clone, splits=20, min_n=1)["verdict"] in ("CLOSE", "FAR")


def test_one_split_is_insufficient_and_two_give_a_verdict():
    # One distance has no spread: p05 and p95 are the same draw, so the guard is `< 2` and one
    # split gets no verdict. A mutant `< 1` passed the suite and decided on one draw (sweep 5).
    owner = _messages(random.Random(33), 120, WORDS_A)  # noqa: S311 -- seeded evaluation data
    clone = _messages(random.Random(34), 30, WORDS_A)  # noqa: S311
    one = em.evaluate(owner, clone, splits=1, min_n=30)
    assert one["verdict"] == "INSUFFICIENT" and one["clone_within_spread"] is None
    assert em.evaluate(owner, clone, splits=2, min_n=30)["verdict"] in ("CLOSE", "FAR")


def test_the_terminal_mark_is_read_after_trailing_space():
    # `text.rstrip()[-1:]` so "done!  " is terminal; reading the raw last character reads a space.
    assert em.scalars("done!  ")["terminal"] == 1.0
    assert em.scalars("done  ")["terminal"] == 0.0


@pytest.mark.parametrize("mark", ["…", "«", "»", "(", ")", ";", ":", "–", "-", "\"", "'", "—", "?", "!", ","])
def test_every_terminal_and_punctuation_mark_counts(mark):
    # Each character of the two classes is a rule: a mutant that drops one passed the suite (sweep 5
    # dropped the parentheses). Punctuation counts per 100 characters, terminal at the end.
    assert em.scalars(mark + "x")["punct_per_100"] == pytest.approx(50.0)
    assert em.scalars("ab" + mark)["terminal"] == (1.0 if mark in ".!?…" else 0.0)


def test_the_emoji_blocks_are_contiguous_and_bounded():
    # Each range is inclusive at both ends: a mutant that moves an end one code point passed the
    # suite (sweep 5). Check inside the ends, and one past each.
    inside = [0x1F300, 0x1FAFF, 0x2600, 0x27BF, 0x1F000, 0x1F2FF]
    outside = [0x1FB00, 0x25FF, 0x27C0, 0x1EFFF]
    for cp in inside:
        assert em._is_emoji(chr(cp)), hex(cp)
    for cp in outside:
        assert not em._is_emoji(chr(cp)), hex(cp)
