import importlib.util
import os
import subprocess
from pathlib import Path

spec = importlib.util.spec_from_file_location("leakcheck", Path(__file__).parent.parent / "tools" / "leakcheck.py")
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)

REPO = Path(__file__).parent.parent


def scan(text, names=()):
    return lc.scan_text("x.py", text, list(names))


def test_bot_token_found():
    assert scan("T = '123456789:" + "A" * 35 + "'")


def test_api_hash_found():
    assert scan('API_HASH = "' + "ab12" * 8 + '"')


def test_plain_code_clean():
    assert scan("def tokenize(x):\n    return x.split()\n") == []


def test_export_shape_found():
    shape = '{"mess' + 'ages": [ {"from' + '_id": "user123"} ]}'  # built at runtime: this file must itself pass
    assert scan(shape)


def test_private_name_is_whole_word():
    assert scan("hello Alice", ["alice"])
    assert not scan("alicehub", ["alice"])


def test_findings_never_echo_the_secret():
    out = scan("T = '123456789:" + "Z" * 35 + "'")
    assert all("ZZZ" not in line for line in out)


def test_forbidden_names(tmp_path):
    (tmp_path / "result.json").write_text("{}")
    (tmp_path / "ok.py").write_text("x = 1\n")
    found = lc.check(tmp_path, ["result.json", "ok.py"])
    assert any("forbidden" in f for f in found) and len(found) == 1


def test_big_file(tmp_path):
    (tmp_path / "big.txt").write_bytes(b"a" * (lc.MAX_BYTES + 1))
    assert lc.check(tmp_path, ["big.txt"])


def test_repo_tracked_is_clean():
    env = dict(os.environ, FINEST_TUNES_PRIVATE_NAMES="/nonexistent")
    r = subprocess.run([str(REPO / "tools/leakcheck.py"), "--tracked"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout
