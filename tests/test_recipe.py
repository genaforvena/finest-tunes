"""The bare-checkout commands in docs/recipe.md run as written (part of row 6.1).

Only the steps that need no packages are run here: the reader one-liner from section 1. The steps that
need torch, transformers or a tokenizer directory are not run in the gate; row 6.1 stays `todo` until CI
runs them.
"""

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RECIPE = (REPO / "docs" / "recipe.md").read_text(encoding="utf-8")


def _block_containing(needle):
    for block in re.findall(r"```sh\n(.*?)```", RECIPE, flags=re.S):
        if needle in block:
            return block.strip()
    raise AssertionError(f"docs/recipe.md has no sh block containing {needle!r}")


def test_reader_one_liner_in_recipe_runs_on_the_synthetic_export():
    command = _block_containing("read_export_file")
    assert command.startswith("python3 -c ")
    code = command[len("python3 -c "):].strip()
    if code[0] in "\"'" and code[-1] == code[0]:
        code = code[1:-1]
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "('Synthetic Group Alpha', 8)" in result.stdout
