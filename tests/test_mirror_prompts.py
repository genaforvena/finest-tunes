import json
import stat

from tools import mirror_prompts


def test_pool_has_at_least_sixty_unique_nonempty_prompts():
    assert len(mirror_prompts.PROMPTS) >= 60
    assert len(set(mirror_prompts.PROMPTS)) == len(mirror_prompts.PROMPTS)
    assert all(p.strip() for p in mirror_prompts.PROMPTS)


def test_pool_is_mixed_script_and_has_no_placeholder_left():
    assert any(any("а" <= c <= "я" for c in p.lower()) for p in mirror_prompts.PROMPTS)
    assert any(p.isascii() for p in mirror_prompts.PROMPTS)
    assert not [p for p in mirror_prompts.PROMPTS if "{" in p or "TODO" in p]


def test_print_mode_writes_nothing(tmp_path, capsys):
    assert mirror_prompts.main(["--out", str(tmp_path / "p.json"), "--print"]) == 0
    assert json.loads(capsys.readouterr().out) == mirror_prompts.PROMPTS
    assert not (tmp_path / "p.json").exists()


def test_file_mode_writes_a_private_json_list(tmp_path):
    out = tmp_path / "probe" / "prompts.json"
    assert mirror_prompts.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == mirror_prompts.PROMPTS
    assert stat.S_IMODE(out.stat().st_mode) == 0o600


def test_file_mode_defaults_under_ft_home(tmp_path, monkeypatch):
    monkeypatch.setenv("FT_HOME", str(tmp_path))
    assert mirror_prompts.main([]) == 0
    assert json.loads((tmp_path / "probe" / "prompts.json").read_text(encoding="utf-8")) == mirror_prompts.PROMPTS
