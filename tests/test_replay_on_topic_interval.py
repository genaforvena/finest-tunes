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
