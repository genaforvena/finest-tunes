"""The recipes under recipes/ are templates: they hold placeholders, never real paths, names or ids (row 4.3)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

RECIPES = Path(__file__).resolve().parent.parent / "recipes"
FILES = sorted(p for p in RECIPES.iterdir() if p.is_file())
SERVICES = [p for p in FILES if p.suffix == ".service"]
LOCAL_URL = re.compile(r"https?://(?!127\.0\.0\.1[:/])")


def test_the_recipes_directory_has_the_bot_unit_the_llama_unit_and_the_model_entry():
    names = {p.name for p in FILES}
    assert {"tgft-bot.service", "tgft-llama.service", "omp-model-entry.yml"} <= names


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_recipe_holds_a_real_home_path_a_user_name_or_a_long_number(path: Path):
    text = path.read_text(encoding="utf-8")
    assert "/home/" not in text
    assert "mesh-home" not in text
    assert not re.search(r"\d{6,}", text), "an id-like number: use a placeholder such as <OWNER_ID>"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_no_recipe_names_a_remote_host_or_a_token(path: Path):
    text = path.read_text(encoding="utf-8")
    assert not LOCAL_URL.search(text), "only loopback addresses in a recipe"
    assert "bot_token" not in text.lower() or "bot-token" in text
    assert not re.search(r"\d{8,}:[A-Za-z0-9_-]{20,}", text), "a bot token shape"


@pytest.mark.parametrize("path", SERVICES, ids=lambda p: p.name)
def test_each_unit_has_install_and_service_sections_and_restarts_on_failure(path: Path):
    text = path.read_text(encoding="utf-8")
    for section in ("[Unit]", "[Service]", "[Install]"):
        assert section in text
    assert "Restart=on-failure" in text
    assert "--token" not in text, "the token is never passed on the command line"
