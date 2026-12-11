"""Row 7.6: reply metrics, counts only.

The metrics job reads a send-log: one JSON object per line, each with a `kind` field. Only four kinds are counted:

- `reply_sent`: the clone sent one reply from the owner's account,
- `contact_noticed`: a contact said the reply was a bot, or asked whether it was,
- `opt_out`: a contact wrote stop (or the Russian equivalent),
- `hand_pause`: the owner's own hand reply paused the clone in a chat.

The report is a dict of integer counts. The job reads the `kind` field and nothing else: a `text` field, a chat
name, a user id or any other field in a record never reaches the report. Unknown kinds and malformed lines are
counted as `skipped`, not as anything else, so a bad record cannot inflate a metric.
"""
from __future__ import annotations

import json
from collections.abc import Iterable

COUNTED_KINDS = {
    "reply_sent": "replies_sent",
    "contact_noticed": "contact_noticed_or_asked",
    "opt_out": "opt_outs",
    "hand_pause": "hand_reply_pauses",
}


def count_send_log(lines: Iterable[str]) -> dict[str, int]:
    """Count the four metrics from send-log lines. Returns only the counts, never record content."""
    counts = {name: 0 for name in COUNTED_KINDS.values()}
    counts["skipped"] = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            counts["skipped"] += 1
            continue
        kind = record.get("kind") if isinstance(record, dict) else None
        if isinstance(kind, str) and kind in COUNTED_KINDS:
            counts[COUNTED_KINDS[kind]] += 1
        else:
            counts["skipped"] += 1
    return counts


def read_send_log(path: str) -> dict[str, int]:
    """Count the metrics from a send-log file on disk. The caller passes the path under $FT_HOME."""
    with open(path, "rb") as handle:
        return count_send_log(_decode_lines(handle))


def _decode_lines(handle) -> Iterable[str]:
    """Yield decoded lines; a line that is not valid UTF-8 is yielded as a marker that counts as skipped."""
    for raw in handle:
        try:
            yield raw.decode("utf-8")
        except UnicodeDecodeError:
            yield "\x00undecodable"
