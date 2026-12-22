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
