import importlib.util
import os
import subprocess
import sys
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


# Shapes the evaluator's probe found missed (row 0.1); fixed, now plain tests.
def test_bot_token_with_12_digit_id():
    assert scan("T = '" + "123456789012" + ":" + "A" * 35 + "'")


def test_bot_token_inside_url():
    assert scan("https://api.example.org/bot" + "123456789" + ":" + "A" * 35 + "/getMe")


def test_simple_dialogs_format():
    # built at runtime: this file must itself pass the check
    shape = '{"owner' + '_id": 1, "chats": [{"peer": "p", "peer' + '_id": 2, "messages": []}]}'
    assert scan(shape)


def test_weights_extensions_are_forbidden_names():
    for name in ("adapter.npz", "model.pth", "model.onnx", "model.h5"):
        assert lc.BAD_NAMES.search(name), name


def test_unquoted_env_api_hash():
    assert scan("API_HASH=" + "ab12" * 8)


def test_json_quoted_api_hash_key():
    assert scan('{"API_HASH": "' + "ab12" * 8 + '"}')
    assert scan("{'api_hash': '" + "ab12" * 8 + "'}")


def test_private_name_followed_by_underscore_or_digit():
    assert scan("hello alice_x", ["alice"])
    assert scan("hello alice2024", ["alice"])


def test_staged_bot_token_is_rejected_without_echo(tmp_path):
    # A git hook exports GIT_INDEX_FILE and friends; scrub them so the temp repo is the one scanned.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["FINEST_TUNES_PRIVATE_NAMES"] = "/nonexistent"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, env=env)
    token = "123456789:" + "Q" * 35
    (tmp_path / "bot.py").write_text(f"TOKEN = '{token}'\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "bot.py"], check=True, env=env)
    r = subprocess.run([str(REPO / "tools/leakcheck.py"), "--staged", "--repo", str(tmp_path)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 2, r.stdout
    assert "bot token" in r.stdout and "QQQQ" not in r.stdout


def test_staged_defaults_to_the_repository_around_the_cwd(tmp_path):
    # The hook runs from inside the clone with no --repo: without one, the cwd's repository is the one
    # scanned, not the checkout this script happens to live in.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["FINEST_TUNES_PRIVATE_NAMES"] = "/nonexistent"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, env=env)
    token = "123456789:" + "R" * 35
    (tmp_path / "bot.py").write_text(f"TOKEN = '{token}'\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "bot.py"], check=True, env=env)
    r = subprocess.run([str(REPO / "tools/leakcheck.py"), "--staged"],
                       capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 2, r.stdout
    assert "bot token" in r.stdout and "RRRR" not in r.stdout


def test_copy_on_a_plain_folder_is_unknown_not_its_parent(tmp_path):
    # A copy of the script outside any checkout must not fall back to the folder's parent and report
    # someone else's tree clean (inbox #3292).
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["FINEST_TUNES_PRIVATE_NAMES"] = "/nonexistent"
    plain = tmp_path / "plain"
    plain.mkdir()
    copy = plain / "leakcheck.py"
    copy.write_text((REPO / "tools/leakcheck.py").read_text())
    r = subprocess.run([sys.executable, str(copy), "--tracked"], capture_output=True, text=True, env=env, cwd=plain)
    assert r.returncode == 3, r.stdout
    assert "UNKNOWN" in r.stdout
