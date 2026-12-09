"""Row 3.1: `eval likelihood` reports held-out loss of base and tuned on the same examples.

Needs torch, peft and transformers (the training environment), like tests/test_train.py:

    /path/to/venv/bin/python -m pytest tests/test_eval_likelihood.py
"""
import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from test_train import ChatMLChars  # noqa: E402

from finest_tunes import eval_likelihood, prepare, train  # noqa: E402

OWNER_ID = "user1000"


def _export(path, chats=3, messages=60):
    """A small export with hourly messages in three chats, so held-out examples do not all straddle the cut."""
    from datetime import datetime, timedelta

    start = datetime(2026, 1, 10, 8, 0)
    out = []
    for c in range(chats):
        msgs = []
        for k in range(messages):
            owner = k % 2 == 0
            msgs.append({
                "id": k + 1, "type": "message", "date": (start + timedelta(hours=k + 30 * c)).isoformat(),
                "from": "Synthetic Owner" if owner else "Synthetic Friend",
                "from_id": OWNER_ID if owner else "user2000",
                "text": f"synthetic message {k} in chat {c} about the plan", "text_entities": [],
            })
        out.append({"name": f"Synthetic {c}", "type": "personal_chat", "id": 1000 + c, "messages": msgs})
    path.write_text(json.dumps({"about": "synthetic", "chats": {"list": out}}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def prepared_with_held_out(tmp_path_factory):
    d = tmp_path_factory.mktemp("prepared_held")
    export = _export(d / "result.json")
    manifest = prepare.run(export, d / "out", OWNER_ID, ChatMLChars(), seed=1, held_out_fraction=0.3,
                           held_out_chat_fraction=0.0)
    assert manifest["held_out"]["examples"] > 0  # the test is about held-out rows, so they must exist
    return d / "out"


def test_base_and_tuned_losses_are_reported_on_the_same_held_out_rows(prepared_with_held_out, tmp_path):
    rec = train.train(prepared_with_held_out, tmp_path / "run", steps=3, seed=1)
    out = eval_likelihood.evaluate(prepared_with_held_out, tmp_path / "run")
    held = (prepared_with_held_out / "held_out.jsonl").read_text(encoding="utf-8").splitlines()
    assert out["held_out_rows"] == len(held) > 0
    assert math.isfinite(out["base_loss"]) and math.isfinite(out["tuned_loss"])
    assert out["delta"] == pytest.approx(out["tuned_loss"] - out["base_loss"])
    assert out["run_manifest_sha256"] == rec["data"]["manifest_sha256"]


def test_the_base_loss_is_the_same_for_the_same_seed(prepared_with_held_out, tmp_path):
    train.train(prepared_with_held_out, tmp_path / "run", steps=1, seed=1)
    a = eval_likelihood.evaluate(prepared_with_held_out, tmp_path / "run")
    b = eval_likelihood.evaluate(prepared_with_held_out, tmp_path / "run")
    assert a["base_loss"] == pytest.approx(b["base_loss"])
    assert a["tuned_loss"] == pytest.approx(b["tuned_loss"])


def test_an_empty_held_out_file_is_unknown_not_a_pass(tmp_path, capsys):
    data = tmp_path / "data"
    data.mkdir()
    (data / "held_out.jsonl").write_text("", encoding="utf-8")
    (data / "train.jsonl").write_text("", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": {"vocab": 8}, "seed": 1, "data": {"manifest_sha256": "x"}}),
                                  encoding="utf-8")
    assert eval_likelihood.main(["--data", str(data), "--run", str(run)]) == 3
    assert "UNKNOWN" in capsys.readouterr().err


def test_output_holds_counts_and_losses_only(prepared_with_held_out, tmp_path, capsys):
    train.train(prepared_with_held_out, tmp_path / "run", steps=1, seed=1)
    assert eval_likelihood.main(["--data", str(prepared_with_held_out), "--run", str(tmp_path / "run")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out) == {"base_loss", "delta", "held_out_rows", "loss_tokens", "run_manifest_sha256", "tuned_loss"}
