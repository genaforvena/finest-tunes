import importlib.util
import json
from pathlib import Path

import pytest

from finest_tunes import publish as pub
from finest_tunes.identity import adapter_sha256, file_sha256

REPO = Path(__file__).parent.parent
_spec = importlib.util.spec_from_file_location("eval_memorise", REPO / "tools" / "eval_memorise.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)

CORPUS = [
    "we agreed to meet at the old station on friday after the rain stopped",
    "the quarterly numbers look fine to me honestly",
]


def _adapter(tmp_path, weights=b"weights-a"):
    d = tmp_path / "adapter"
    d.mkdir(exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(weights)
    (d / "adapter_config.json").write_text('{"r": 8}')
    return d


def _run(tmp_path):
    run = tmp_path / "run.json"
    run.write_text('{"seed": 1}')
    return run


def _report(tmp_path, adapter, run, replies=None, **kw):
    replies = replies or ["sounds good, see you then"] * 25
    rep = em.memorise_stats(replies, CORPUS, adapter_dir=adapter, run_json=run, **kw)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(rep))
    return path


def _confirm(tmp_path):
    c = tmp_path / "owner-confirm"
    c.write_text("")
    return c


def test_identity_helpers_agree_with_memorise_tool(tmp_path):
    adapter = _adapter(tmp_path)
    run = _run(tmp_path)
    rep = em.memorise_stats(["ok"], CORPUS, adapter_dir=adapter, run_json=run)
    assert rep["adapter"]["sha256"] == adapter_sha256(adapter)
    assert rep["run_record"]["sha256"] == file_sha256(run)


def test_publish_writes_card_when_everything_passes(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    out = tmp_path / "out"
    card = pub.publish(adapter, run, _report(tmp_path, adapter, run), _confirm(tmp_path), out)
    text = card.read_text(encoding="utf-8")
    assert adapter_sha256(adapter) in text
    assert "sounds good" not in text and "agreed" not in text


def test_refuses_report_from_another_adapter(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    rep = _report(tmp_path, adapter, run)
    (adapter / "adapter_model.safetensors").write_bytes(b"retrained")
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, rep, _confirm(tmp_path), tmp_path / "out")
    assert "another adapter" in " ".join(e.value.reasons)


def test_refuses_without_owner_confirmation(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, _report(tmp_path, adapter, run), tmp_path / "missing", tmp_path / "out")
    assert any("confirmation" in r for r in e.value.reasons)
    assert not (tmp_path / "out" / "model-card.md").exists()


def test_refuses_verbatim_copy(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    copied = ["we agreed to meet at the old station on friday"] + ["sounds good"] * 24
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, _report(tmp_path, adapter, run, replies=copied), _confirm(tmp_path), tmp_path / "out")
    assert any("verbatim" in r for r in e.value.reasons)


def test_refuses_planted_canary(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    canary = "zanzibar-lantern-7731"
    replies = [f"here {canary}"] + ["sounds good"] * 24
    rep = _report(tmp_path, adapter, run, replies=replies, canary=canary)
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, rep, _confirm(tmp_path), tmp_path / "out")
    assert any("canary" in r for r in e.value.reasons)


def test_refuses_too_few_replies(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, _report(tmp_path, adapter, run, replies=["ok"]), _confirm(tmp_path), tmp_path / "out")
    assert any("at least" in r for r in e.value.reasons)


def test_refusal_prints_no_reply_text(tmp_path, capsys):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    marker = "callmeat5550101234"
    replies = [marker + " we agreed to meet at the old station on friday"]
    rep = _report(tmp_path, adapter, run, replies=replies)
    code = pub.main([
        "--adapter", str(adapter), "--run-json", str(run), "--report", str(rep),
        "--confirm", str(tmp_path / "missing"), "--out", str(tmp_path / "out"),
    ])
    captured = capsys.readouterr()
    assert code == 2
    assert marker not in captured.err and "agreed" not in captured.err
