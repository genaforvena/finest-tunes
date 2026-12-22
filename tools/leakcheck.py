#!/usr/bin/env python3
"""Refuse to let private data or secrets into this public repository.

    tools/leakcheck.py --staged     # what a commit is about to add (pre-commit hook)
    tools/leakcheck.py --tracked    # everything already tracked (CI and the gate)

Exit 0 clean, 2 a finding, 3 the check could not run (never reported clean).
Findings print the file and the rule, never the matched text.

A local list of names that must never appear (people, hosts, ids) is read from the file named by
$FINEST_TUNES_PRIVATE_NAMES, default <repo>/.mishe-tauftauf/operator/private-names, one per line.
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1 << 20
BAD_NAMES = re.compile(
    r"(^|/)(result\.json|dialogs[^/]*\.json|[^/]*\.(safetensors|gguf|bin|pt|pth|ckpt|npz|npy|pkl|pickle|onnx|h5|keras|pb|tflite|ggml|sqlite3?|session)"
    r"|[^/]*token[^/]*\.txt|\.env|id_rsa[^/]*)$"
)
SECRETS = {
    "telegram bot token": re.compile(r"(?<![0-9])\d{8,12}:[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])"),
    "hex api hash": re.compile(r"""(?i)(api_?hash|secret|password)["']?\s*[=:]\s*["']?[0-9a-f]{32}(?![0-9a-f])"""),
    "huggingface token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "github token": re.compile(r"\b(ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"),
    "api key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
# A Telegram Desktop export has per-message sender ids next to message arrays.
EXPORT_SHAPE = (re.compile(r'"messages"\s*:\s*\['), re.compile(r'"from_id"\s*:\s*"(user|channel)\d+"'))
# The simple dialogs format: an owner, a list of chats, each with a peer id (no from_id, so EXPORT_SHAPE misses it).
DIALOGS_SHAPE = (re.compile(r'"owner_id"\s*:\s*-?\d+'), re.compile(r'"peer_id"\s*:\s*-?\d+'),
                 re.compile(r'"messages"\s*:\s*\['))


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=120).stdout


def private_names(root: Path) -> list[str]:
    path = Path(os.environ.get("FINEST_TUNES_PRIVATE_NAMES", root / ".mishe-tauftauf/operator/private-names"))
    try:
        return [n.strip().lower() for n in path.read_text(encoding="utf-8").splitlines() if n.strip()]
    except OSError:
        return []


# The one synthetic export that may look like a Telegram export: exactly this path with exactly this
# digest, the output of examples/make_example_export.py. Any other content, or any other path, is a finding.
SYNTHETIC_EXPORTS = {
    "examples/telegram_desktop/result.json": "b94ff3f9dcaa51facb6dc785cba0ed7bc575a959c4fb30f67596a84b7b248ebe",
    "examples/simple_dialogs/export.json": "1550897fb72a39981ed2bf38fea92be7f3e9bc918d4daae5b23e0902c92334f3",
}


def is_reviewed_synthetic(path: str, text: str) -> bool:
    return SYNTHETIC_EXPORTS.get(path) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def scan_text(path: str, text: str, names: list[str]) -> list[str]:
    found = [f"{path}: {label}" for label, rx in SECRETS.items() if rx.search(text)]
    if (all(rx.search(text) for rx in EXPORT_SHAPE) or all(rx.search(text) for rx in DIALOGS_SHAPE)) \
            and not is_reviewed_synthetic(path, text):
        found.append(f"{path}: looks like a Telegram export")
    low = text.lower()
    # A name is a whole word only with respect to letters: "alice_x" and "alice2024" still count.
    found += [f"{path}: private name #{i + 1}" for i, n in enumerate(names)
              if re.search(r"(?<![^\W\d_])" + re.escape(n) + r"(?![^\W\d_])", low)]
    return found


def check(root: Path, paths: list[str], blobs: dict[str, bytes] | None = None) -> list[str]:
    names = private_names(root)
    findings = []
    for p in paths:
        data = blobs[p] if blobs is not None else (root / p).read_bytes()
        if len(data) > MAX_BYTES:
            findings.append(f"{p}: larger than {MAX_BYTES} bytes")
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            findings.append(f"{p}: binary file")
            continue
        if BAD_NAMES.search(p) and not is_reviewed_synthetic(p, text):
            findings.append(f"{p}: forbidden file name")
            continue
        findings += scan_text(p, text, names)
    return findings


def _toplevel(start: Path | None) -> Path | None:
    cmd = ["git", "rev-parse", "--show-toplevel"] if start is None else ["git", "-C", str(start), "rev-parse", "--show-toplevel"]
    try:
        top = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(top.stdout.strip()) if top.returncode == 0 and top.stdout.strip() else None


def repo_root() -> Path | None:
    """The repository to scan: the one around the cwd when there is one (the hook and a user both run
    from inside their clone), else the checkout this script lives in. None when neither is a checkout:
    a copy of this script on a plain folder must not silently scan that folder's parent."""
    return _toplevel(None) or _toplevel(Path(__file__).resolve().parent.parent)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--tracked", action="store_true")
    ap.add_argument("--repo", type=Path, default=None)
    args = ap.parse_args()
    root = args.repo if args.repo is not None else repo_root()
    if root is None:
        print("UNKNOWN: not inside a git checkout; pass --repo")
        return 3
    try:
        if args.staged:
            paths = [p for p in git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split("\0") if p]
            blobs = {p: subprocess.run(["git", "-C", str(root), "show", f":{p}"], capture_output=True,
                                       check=True, timeout=60).stdout for p in paths}
            findings = check(root, paths, blobs)
        else:
            paths = [p for p in git(root, "ls-files", "-z").split("\0") if p]
            findings = check(root, paths)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"UNKNOWN: {exc}")
        return 3
    for f in findings:
        print(f"LEAK {f}")
    print(f"leakcheck: {'RED' if findings else 'clean'} ({len(paths)} files)")
    return 2 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
