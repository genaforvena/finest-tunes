import json
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "replay_on_topic_interval.py"


def _reply_set(home: Path) -> Path:
    """A stored reply set the replay reads: two turns of a chat where the model repeats its own
    invented line, which shares no content word with what the user said."""
    out = home / "runs" / "row37" / "llama-8083" / "replies-0.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    garden = "My garden has purple tomatoes growing fast."
    user_first = {"role": "user", "content": "My bike chain keeps slipping on hills."}
    user_second = {"role": "user", "content": "What should I do about it?"}
    rows = [
        {"chat": 0, "reply": garden, "messages": [
            {"role": "system", "content": "You are a bot."}, user_first,
            {"role": "assistant", "content": garden}, user_second]},
        {"chat": 0, "reply": garden, "messages": [
            user_first, {"role": "assistant", "content": garden}, user_second,
            {"role": "assistant", "content": garden}, {"role": "user", "content": "And the brakes?"}]},
    ]
    out.write_text(json.dumps(rows), encoding="utf-8")
    return out


def test_repeating_the_models_own_off_topic_line_does_not_count_as_on_topic(tmp_path):
    """The bag-of-words floor must read only what the user said: with the model's own replies in the
    replay's `recent`, turn 1 repeats a line the model invented and counts as on topic."""
    _reply_set(tmp_path)
    res = subprocess.run([sys.executable, "-I", str(TOOL), str(tmp_path)],
                         capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["on_topic"] == "0 of 2"


def _empty_set(home: Path) -> Path:
    """A stored reply set with no rows: nothing to judge at all."""
    out = home / "runs" / "row37" / "llama-8083" / "replies-0.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("[]", encoding="utf-8")
    return out


def test_a_set_with_nothing_judged_reports_an_empty_result(tmp_path):
    """No judged reply leaves the rate and both intervals undefined: the report says so (None) instead
    of dividing by zero in the Wilson interval."""
    _empty_set(tmp_path)
    res = subprocess.run([sys.executable, "-I", str(TOOL), str(tmp_path)],
                         capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["on_topic"] == "0 of 0"
    assert report["rate"] is None
    assert report["wilson95"] is None
    assert report["chat_bootstrap95"] is None
    assert report["worst_chat"] is None


def test_a_row_without_a_user_turn_is_skipped(tmp_path):
    """A row whose messages hold no user turn has no message to judge against: it is skipped, not
    indexed (`recent[-1]` on an empty list)."""
    out = tmp_path / "runs" / "row37" / "llama-8083" / "replies-0.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    garden = "My garden has purple tomatoes growing fast."
    rows = [{"chat": 0, "reply": garden, "messages": [
        {"role": "system", "content": "You are a bot."}, {"role": "assistant", "content": garden}]},
        {"chat": 0, "reply": garden, "messages": [
            {"role": "user", "content": "My garden has purple tomatoes growing fast."}]}]
    out.write_text(json.dumps(rows), encoding="utf-8")
    res = subprocess.run([sys.executable, "-I", str(TOOL), str(tmp_path)],
                         capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["on_topic"] == "1 of 1"


def test_a_resample_with_nothing_judged_leaves_the_bootstrap_undefined():
    """When a resample draws only undecided replies its rate is undefined: with one bootstrap the
    rate list stays empty and `rates[int(0.025 * 0)]` raised IndexError. One chat is judged, the
    other never is, and seed 0 with a single resample draws the unjudged chat only."""
    sys.path.insert(0, str(TOOL.parent))
    import replay_on_topic_interval as replay

    assert replay.cluster_bootstrap({0: (1, 1), 1: (0, 0)}, seed=0, boots=1) is None
    assert replay.cluster_bootstrap({}, seed=0, boots=10) is None
    lo, hi = replay.cluster_bootstrap({0: (1, 1), 1: (0, 0)}, seed=0, boots=2)
    assert lo == hi == 1.0


def test_a_run_whose_only_resample_is_undecided_reports_a_missing_bootstrap(tmp_path):
    """End to end: one judged reply and one undecided, one bootstrap at seed 0, which draws the
    undecided chat only. The report keeps its rate and Wilson interval and says the chat
    bootstrap is undefined, instead of exiting with IndexError."""
    out = tmp_path / "runs" / "row37" / "llama-8083" / "replies-0.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    incoming = {"role": "user", "content": "My bike chain keeps slipping on the hills."}
    rows = [{"chat": 0, "reply": "The bike chain slips when the cog is worn.", "messages": [incoming]},
            {"chat": 1, "reply": "ok", "messages": [incoming]}]
    out.write_text(json.dumps(rows), encoding="utf-8")
    res = subprocess.run([sys.executable, "-I", str(TOOL), str(tmp_path), "--boots", "1", "--boot-seed", "0"],
                         capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["on_topic"] == "1 of 1"
    assert report["rate"] == 1.0
    assert report["wilson95"] is not None
    assert report["chat_bootstrap95"] is None


def test_the_bootstrap_interval_is_the_sorted_rate_percentiles():
    """The interval's two ends, pinned on a set whose resampled rates differ: chats with
    (passed, judged) (2, 3), (1, 2), (0, 2), (1, 3) and (2, 2), 2000 resamples at seed 0. The
    2.5% and 97.5% entries of the sorted rate list are 0.25 and 0.75. Reading the 5% entry
    instead gives (0.2727, 0.75), and swapping the ends gives (0.75, 0.25); both are plausible
    intervals and passed every other test."""
    sys.path.insert(0, str(TOOL.parent))
    import replay_on_topic_interval as replay

    lo, hi = replay.cluster_bootstrap({0: (2, 3), 1: (1, 2), 2: (0, 2), 3: (1, 3), 4: (2, 2)},
                                      seed=0, boots=2000)
    assert (round(lo, 4), round(hi, 4)) == (0.25, 0.75)


def test_the_bootstrap_ends_are_the_nearest_entries_not_their_neighbours():
    """Both ends pinned where the neighbouring sorted entry differs, so an off-by-one index fails:
    chats with (passed, judged) (2, 3), (1, 2), (0, 2), (1, 3), (2, 2) and (1, 1), 2000 resamples at
    seed 0. The 97.5% entry is 0.8182 (the entry before it is 0.8); a second set, (2, 4), (0, 2),
    (3, 5), (1, 1) and (0, 3), has 0.1 at the 2.5% entry (the entry before it is 0.0909)."""
    sys.path.insert(0, str(TOOL.parent))
    import replay_on_topic_interval as replay

    lo, hi = replay.cluster_bootstrap(
        {0: (2, 3), 1: (1, 2), 2: (0, 2), 3: (1, 3), 4: (2, 2), 5: (1, 1)}, seed=0, boots=2000)
    assert (round(lo, 4), round(hi, 4)) == (0.2857, 0.8182)
    lo, hi = replay.cluster_bootstrap(
        {0: (2, 4), 1: (0, 2), 2: (3, 5), 3: (1, 1), 4: (0, 3)}, seed=0, boots=2000)
    assert (round(lo, 4), round(hi, 4)) == (0.1, 0.6364)


def test_the_wilson_interval_is_the_score_interval_not_its_unhalved_half_width():
    """The reported naive interval, pinned by value: 2 of 3 rounds to (20.8, 93.9) and 0 of 2 to
    (0.0, 65.8). Dropping the `/ d` denominator reads the raw half-width, (41.5, 93.9) and
    (26.8, 65.8), which is wider on the low side and passed every other test."""
    sys.path.insert(0, str(TOOL.parent))
    import replay_on_topic_interval as replay

    assert tuple(round(100 * x, 1) for x in replay.wilson(2, 3)) == (20.8, 93.9)
    assert tuple(round(100 * x, 1) for x in replay.wilson(0, 2)) == (0.0, 65.8)


def test_a_chat_with_no_judged_reply_is_neither_the_worst_nor_the_best(tmp_path):
    """A chat whose every reply is undecided has no rate: it must not take the worst (or best) slot
    from a judged chat. Judged chat 0 is 1 of 2, chat 1 is 0 of 1, chat 2 is 0 of 0; reading the
    unjudged chat as rate 0 sorts it worst, and as rate -1 (the best key's fallback) it can never be
    best but also never worst, so both keys are read from the report."""
    out = tmp_path / "runs" / "row37" / "llama-8083" / "replies-0.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    hit = {"role": "user", "content": "My garden has purple tomatoes growing fast."}
    rows = [
        {"chat": 0, "reply": "Purple tomatoes in the garden.", "messages": [hit]},
        {"chat": 0, "reply": "The weather is cold today.", "messages": [hit]},
        {"chat": 1, "reply": "The weather is cold today.", "messages": [hit]},
        {"chat": 2, "reply": "ok", "messages": [hit]},
    ]
    out.write_text(json.dumps(rows), encoding="utf-8")
    res = subprocess.run([sys.executable, "-I", str(TOOL), str(tmp_path), "--min-content-words", "1"],
                         capture_output=True, text=True, check=True)
    report = json.loads(res.stdout)
    assert report["worst_chat"] == {"chat": 1, "passed": 0, "judged": 1}
    assert report["best_chat"] == {"chat": 0, "passed": 1, "judged": 2}
