"""Identity of an adapter and of its training run (stdlib only). Counts and hashes, never content.

tools/eval_memorise.py computes the same values (a standalone tool, so it keeps its own copy); the
test suite checks that the two agree.
"""

import hashlib
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_sha256(adapter_dir):
    """sha256 over every file under the adapter directory: relative name, size and content hash."""
    root = Path(adapter_dir)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError("adapter directory holds no files")
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(str(p.stat().st_size).encode("ascii") + b"\0")
        h.update(file_sha256(p).encode("ascii") + b"\0")
    return h.hexdigest()
