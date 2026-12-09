import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load("make_example_export", "examples/make_example_export.py")
leak = _load("leakcheck", "tools/leakcheck.py")
EXPORT = ROOT / "examples/telegram_desktop/result.json"


def _chats():
    return json.loads(EXPORT.read_text(encoding="utf-8"))["chats"]["list"]


def test_committed_export_is_what_the_seeded_script_writes(tmp_path):
    gen.main(["make_example_export.py", str(tmp_path)])
    assert (tmp_path / "result.json").read_bytes() == EXPORT.read_bytes()


def test_same_seed_same_export_and_other_seed_differs():
    assert gen.build(7) == gen.build(7)
    assert gen.build(7) != gen.build(8)


def test_export_has_several_chats_including_a_group():
    chats = _chats()
    assert len(chats) >= 3
    assert any(c["type"] == "private_supergroup" for c in chats)
    assert len({c["type"] for c in chats}) >= 2


def test_export_has_a_forward_a_service_message_and_media():
    msgs = [m for c in _chats() for m in c["messages"]]
    assert any("forwarded_from" in m for m in msgs)
    assert any(m["type"] == "service" for m in msgs)
    assert any("photo" in m for m in msgs)
    assert any("media_type" in m for m in msgs)


def test_export_has_formatted_text_parts():
    msgs = [m for c in _chats() for m in c["messages"]]
    parts = [m["text"] for m in msgs if isinstance(m["text"], list)]
    assert parts, "no message uses formatted text parts"
    assert any(isinstance(p, dict) and p.get("type") == "text_link" for part in parts for p in part)


def test_export_has_latin_and_cyrillic_text():
    text = EXPORT.read_text(encoding="utf-8")
    assert any("a" <= ch.lower() <= "z" for ch in text)
    assert any("а" <= ch <= "я" for ch in text)


def test_leakcheck_exempts_only_the_reviewed_digest_at_its_path():
    text = EXPORT.read_text(encoding="utf-8")
    rel = "examples/telegram_desktop/result.json"
    assert leak.scan_text(rel, text, []) == []
    # the same bytes at another path, or any edit at the same path, is still a finding
    assert any("looks like a Telegram export" in f for f in leak.scan_text("examples/other.json", text, []))
    assert any("looks like a Telegram export" in f for f in leak.scan_text(rel, text + " ", []))


def test_reviewed_export_passes_the_name_rule_and_nothing_else_does():
    rel = "examples/telegram_desktop/result.json"
    blob = EXPORT.read_bytes()
    assert leak.check(ROOT, [rel], {rel: blob}) == []
    assert any("forbidden file name" in f for f in leak.check(ROOT, ["examples/x/result.json"], {"examples/x/result.json": blob}))
    assert any("forbidden file name" in f for f in leak.check(ROOT, [rel], {rel: blob + b" "}))


SIMPLE = ROOT / "examples/simple_dialogs/export.json"


def test_committed_simple_dialogs_is_what_the_seeded_script_writes(tmp_path):
    gen.main(["make_example_export.py", str(tmp_path / "a"), str(tmp_path / "b")])
    assert (tmp_path / "b" / "export.json").read_bytes() == SIMPLE.read_bytes()


def test_simple_dialogs_example_gives_the_same_message_streams_as_the_all_chats_example():
    from finest_tunes import reader

    a = reader.read_export_file(EXPORT)
    b = reader.read_export_file(SIMPLE)
    assert [c.id for c in a] == [c.id for c in b]
    for x, y in zip(a, b, strict=True):
        assert [(m.id, m.text) for m in x.messages] == [(m.id, m.text) for m in y.messages]
