"""Row 7.6: reply metrics are counts only, and the job reads only the send-log's counts.

Synthetic records only. Every record carries a `text` field and a chat name with marker strings; the test proves
those never reach the report, and that the module never reads a text field.
"""
import ast
import json
from pathlib import Path

from finest_tunes import reply_metrics
from finest_tunes.reply_metrics import count_send_log, read_send_log

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "finest_tunes" / "reply_metrics.py"
MARKER = "SYNTHETIC-MARKER-TEXT"

EXPECTED_KEYS = {
    "replies_sent",
    "contact_noticed_or_asked",
    "opt_outs",
    "hand_reply_pauses",
    "skipped",
}


def _synthetic_log():
    records = [
        {"kind": "reply_sent", "text": MARKER, "chat": "chat-a"},
        {"kind": "reply_sent", "text": MARKER, "chat": "chat-a"},
        {"kind": "reply_sent", "text": MARKER, "chat": "chat-b"},
        {"kind": "contact_noticed", "text": MARKER, "chat": "chat-b"},
        {"kind": "opt_out", "text": "stop", "chat": "chat-a"},
        {"kind": "hand_pause", "chat": "chat-b"},
        {"kind": "hand_pause", "chat": "chat-c"},
        {"kind": "something_new", "text": MARKER},
    ]
    lines = [json.dumps(r) for r in records]
    lines.insert(2, "")  # blank line: ignored, not counted
    lines.append("{not json " + MARKER)  # malformed: skipped
    return lines


def test_counts_each_kind_once():
    counts = count_send_log(_synthetic_log())
    assert counts == {
        "replies_sent": 3,
        "contact_noticed_or_asked": 1,
        "opt_outs": 1,
        "hand_reply_pauses": 2,
        "skipped": 2,
    }


def test_report_has_only_count_keys_and_integers():
    counts = count_send_log(_synthetic_log())
    assert set(counts) == EXPECTED_KEYS
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in counts.values())


def test_no_message_text_or_chat_name_in_report():
    report = json.dumps(count_send_log(_synthetic_log()))
    assert MARKER not in report
    assert "chat-a" not in report and "chat-b" not in report
    assert "stop" not in report


def test_empty_log_is_all_zero():
    assert count_send_log([]) == {key: 0 for key in EXPECTED_KEYS}


def test_reads_send_log_file(tmp_path):
    path = tmp_path / "send-log.jsonl"
    path.write_text("\n".join(_synthetic_log()) + "\n", encoding="utf-8")
    counts = read_send_log(str(path))
    assert counts["replies_sent"] == 3
    assert MARKER not in json.dumps(counts)


def test_module_never_reads_a_text_field():
    """Code walk: the module reads the `kind` key and no other record field."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    string_constants = {
        node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    for forbidden in ("text", "chat", "user", "name", "message", "body"):
        assert forbidden not in string_constants, f"reply_metrics reads field {forbidden!r}"
    assert reply_metrics.COUNTED_KINDS  # module loaded and defines its kinds


def test_non_string_kind_is_skipped_not_a_crash():
    lines = [
        json.dumps({"kind": ["reply_sent"], "text": MARKER}),
        json.dumps({"kind": {"reply_sent": 1}, "text": MARKER}),
        json.dumps({"kind": 7}),
        json.dumps({"kind": "reply_sent"}),
    ]
    counts = count_send_log(lines)
    assert counts["replies_sent"] == 1
    assert counts["skipped"] == 3
    assert MARKER not in json.dumps(counts)


def test_non_object_json_is_skipped():
    counts = count_send_log(['["reply_sent"]', "3", '"reply_sent"', "null"])
    assert counts["replies_sent"] == 0
    assert counts["skipped"] == 4


def test_invalid_utf8_line_is_skipped_and_file_is_read(tmp_path):
    path = tmp_path / "send-log.jsonl"
    good = json.dumps({"kind": "opt_out", "text": MARKER}).encode("utf-8")
    bad = b'{"kind": "reply_sent", "text": "\xff\xfe broken"}'
    path.write_bytes(good + b"\n" + bad + b"\n" + good + b"\n")
    counts = read_send_log(str(path))
    assert counts["opt_outs"] == 2
    assert counts["replies_sent"] == 0
    assert counts["skipped"] == 1
    assert MARKER not in json.dumps(counts)
