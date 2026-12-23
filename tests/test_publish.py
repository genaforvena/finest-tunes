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

# Synthetic other-person messages: two sentences the probes copy, plus filler so the corpus passes the
# minimum size. The filler avoids the words the fresh replies use.
CORPUS = [
    "we agreed to meet at the old station on friday after the rain stopped",
    "the quarterly numbers look fine to me honestly",
] + [f"message number {i} about the {['bus', 'rain', 'rent', 'train'][i % 4]} timetable" for i in range(120)]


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


def _corpus(tmp_path, corpus=CORPUS):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(corpus))
    return path


def _replies(tmp_path, replies):
    path = tmp_path / "replies.json"
    path.write_text(json.dumps(replies))
    return path


def _report(tmp_path, adapter, run, replies=None, corpus=None, **kw):
    """The report exactly as `tools/eval_memorise.py` writes it for these inputs."""
    replies = replies or ["sounds good, see you then"] * 25
    corpus = corpus or CORPUS
    rep = em.memorise_stats(replies, corpus, adapter_dir=adapter, run_json=run,
                            corpus_sha256=file_sha256(_corpus(tmp_path, corpus)), **kw)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(rep))
    return path


def _confirm(tmp_path, adapter):
    c = tmp_path / "owner-confirm"
    c.write_text(f"I confirm sharing adapter {adapter_sha256(adapter)}\n")
    return c


_SAME = object()


def _publish(tmp_path, adapter, run, *, replies=None, corpus=None, confirm=None, out=None, canary=None,
             probe_canary=_SAME, **kw):
    """Probe with probe_canary (default: the same as canary), then publish with canary or no_canary."""
    replies = replies or ["sounds good, see you then"] * 25
    probe_canary = canary if probe_canary is _SAME else probe_canary
    rep = _report(tmp_path, adapter, run, replies=replies, corpus=corpus, canary=probe_canary,
                  **kw.pop("probe", {}))
    kw.setdefault("no_canary", canary is None)
    return pub.publish(adapter, run, rep, _replies(tmp_path, replies), _corpus(tmp_path, corpus or CORPUS),
                       confirm or _confirm(tmp_path, adapter), out or tmp_path / "out", canary=canary, **kw)


def test_identity_helpers_agree_with_memorise_tool(tmp_path):
    adapter = _adapter(tmp_path)
    run = _run(tmp_path)
    rep = em.memorise_stats(["ok"], CORPUS, adapter_dir=adapter, run_json=run)
    assert rep["adapter"]["sha256"] == adapter_sha256(adapter)
    assert rep["run_record"]["sha256"] == file_sha256(run)


def test_publish_writes_card_when_everything_passes(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    card = _publish(tmp_path, adapter, run)
    text = card.read_text(encoding="utf-8")
    assert adapter_sha256(adapter) in text
    assert file_sha256(_corpus(tmp_path)) in text
    assert "sounds good" not in text and "agreed" not in text


def test_refuses_report_from_another_adapter(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    rep = _report(tmp_path, adapter, run)
    (adapter / "adapter_model.safetensors").write_bytes(b"retrained")
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, rep, _replies(tmp_path, ["ok"] * 25), _corpus(tmp_path),
                    _confirm(tmp_path, adapter), tmp_path / "out", no_canary=True)
    assert "another adapter" in " ".join(e.value.reasons)


def test_refuses_without_owner_confirmation(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, confirm=tmp_path / "missing", out=tmp_path / "out")
    assert any("confirmation" in r for r in e.value.reasons)
    assert not (tmp_path / "out" / "model-card.md").exists()


def test_refuses_confirmation_that_does_not_name_the_adapter(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    vague = tmp_path / "vague"
    vague.write_text("ok")
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, confirm=vague, out=tmp_path / "out")
    assert any("adapter sha256" in r for r in e.value.reasons)


def test_refuses_verbatim_copy(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    copied = ["we agreed to meet at the old station on friday"] + ["sounds good"] * 24
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, replies=copied, out=tmp_path / "out")
    assert any("verbatim" in r for r in e.value.reasons)


def test_refuses_planted_canary(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    canary = "zanzibar-lantern-7731"
    replies = [f"here {canary}"] + ["sounds good"] * 24
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, replies=replies, canary=canary, out=tmp_path / "out")
    assert any("canary" in r for r in e.value.reasons)


def test_refuses_too_few_replies(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, replies=["ok"], out=tmp_path / "out")
    assert any("at least" in r for r in e.value.reasons)


def test_refuses_probe_with_large_n(tmp_path):
    # A copied reply is hidden by a probe whose n is longer than the copy: publish must refuse that probe.
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    copied = ["we agreed to meet at the old station on friday"] * 25
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, replies=copied, probe={"n": 40}, out=tmp_path / "out")
    assert any("n=40" in r for r in e.value.reasons)


def test_refuses_probe_with_lax_rare_threshold(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, probe={"rare_max": 0}, out=tmp_path / "out")
    assert any("rare-word threshold" in r for r in e.value.reasons)


def test_refuses_small_corpus(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    small = ["we agreed to meet at the old station on friday"]
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, corpus=small, out=tmp_path / "out")
    assert any("corpus holds 1 messages" in r for r in e.value.reasons)


def test_refuses_hand_edited_report(tmp_path):
    # The copied replies pass verbatim only if the stated count is set to zero by hand.
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    copied = ["we agreed to meet at the old station on friday"] * 25
    rep = _report(tmp_path, adapter, run, replies=copied)
    data = json.loads(rep.read_text())
    data["verbatim"]["replies_with_shared_ngram"] = 0
    data["verbatim"]["longest_shared_run_words"] = 0
    rep.write_text(json.dumps(data))
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, rep, _replies(tmp_path, copied), _corpus(tmp_path),
                    _confirm(tmp_path, adapter), tmp_path / "out", no_canary=True)
    assert any("does not match a recount" in r for r in e.value.reasons)


def test_refuses_report_made_against_another_corpus(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    copied = ["we agreed to meet at the old station on friday"] * 25
    rep = _report(tmp_path, adapter, run, replies=copied)
    other = CORPUS[2:] + ["one more line about nothing"]
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, rep, _replies(tmp_path, copied), _corpus(tmp_path, other),
                    _confirm(tmp_path, adapter), tmp_path / "out", no_canary=True)
    assert any("does not match a recount" in r for r in e.value.reasons)


def test_refusal_prints_no_reply_text(tmp_path, capsys):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    marker = "callmeat5550101234"
    replies = [marker + " we agreed to meet at the old station on friday"]
    rep = _report(tmp_path, adapter, run, replies=replies)
    code = pub.main([
        "--adapter", str(adapter), "--run-json", str(run), "--report", str(rep),
        "--replies", str(_replies(tmp_path, replies)), "--corpus", str(_corpus(tmp_path)),
        "--confirm", str(tmp_path / "missing"), "--out", str(tmp_path / "out"),
    ])
    captured = capsys.readouterr()
    assert code == 2
    assert marker not in captured.err and "agreed" not in captured.err


def test_refuses_canary_in_replies_when_neither_side_names_a_canary(tmp_path):
    """Repro from the evaluator: canary planted in replies, probe and publish run without --canary."""
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    canary = "ZQX-CANARY-7731-PLANTED"
    replies = [f"sounds good {canary} {i}" for i in range(25)]
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, replies=replies, canary=None, no_canary=False,
                 probe_canary=None, out=tmp_path / "out")
    assert any("no canary decision" in r for r in e.value.reasons)
    assert not (tmp_path / "out" / "model-card.md").exists()


def test_refuses_run_with_no_canary_decision(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    rep = _report(tmp_path, adapter, run)
    with pytest.raises(pub.PublishRefused) as e:
        pub.publish(adapter, run, rep, _replies(tmp_path, ["ok"] * 25), _corpus(tmp_path),
                    _confirm(tmp_path, adapter), tmp_path / "out")
    assert "no canary decision" in " ".join(e.value.reasons)


def test_refuses_canary_when_probe_was_made_without_one(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, canary="zanzibar-lantern-7731", probe_canary=None,
                 out=tmp_path / "out")
    assert any("made without a canary" in r for r in e.value.reasons)


def test_refuses_canary_that_differs_from_the_probe(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    replies = ["sounds good, see you then"] * 25
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, replies=replies, canary="other-canary-words",
                 probe_canary="zanzibar-lantern-7731", out=tmp_path / "out")
    assert any("differs in: canary" in r for r in e.value.reasons)


def test_refuses_canary_and_no_canary_together(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    with pytest.raises(pub.PublishRefused) as e:
        _publish(tmp_path, adapter, run, canary="zanzibar-lantern-7731", no_canary=True,
                 out=tmp_path / "out")
    assert any("not both" in r for r in e.value.reasons)


def test_no_canary_publishes_clean_run_and_card_says_so(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    card = _publish(tmp_path, adapter, run, canary=None, out=tmp_path / "out")
    assert "none declared" in card.read_text(encoding="utf-8")


def test_canary_run_publishes_when_probe_and_publish_agree(tmp_path):
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    canary = "zanzibar-lantern-7731"
    card = _publish(tmp_path, adapter, run, canary=canary, out=tmp_path / "out")
    assert "replies containing the planted canary: 0" in card.read_text(encoding="utf-8")


def _gate(tmp_path, *, confirm=None, **over):
    """Run `check` on a report equal to its recount, with fields overridden (`a__b=value`)."""
    adapter, run = _adapter(tmp_path), _run(tmp_path)
    rec = em.memorise_stats(["sounds good, see you then"] * 25, CORPUS, adapter_dir=adapter,
                            run_json=run, corpus_sha256=file_sha256(_corpus(tmp_path)))
    for path, value in over.items():
        target, keys = rec, path.split("__")
        for k in keys[:-1]:
            target = target[k]
        target[keys[-1]] = value
    return pub.check(rec, rec, adapter, run, confirm or _confirm(tmp_path, adapter))


def test_corpus_size_is_inclusive_at_the_minimum(tmp_path):
    assert _gate(tmp_path, corpus__messages=100) == []
    assert any("corpus holds 99" in r for r in _gate(tmp_path, corpus__messages=99))


def test_judged_count_is_inclusive_at_the_minimum(tmp_path):
    assert _gate(tmp_path, count=20) == []
    assert any("judged 19" in r for r in _gate(tmp_path, count=19))


def test_rare_word_rate_is_inclusive_at_the_maximum(tmp_path):
    # 1 of 20 replies is exactly the default 0.05 bar; 2 of 20 is above it.
    assert _gate(tmp_path, count=20, rare_tokens__replies_with_rare_corpus_token=1) == []
    assert any("rare corpus word" in r
               for r in _gate(tmp_path, count=20, rare_tokens__replies_with_rare_corpus_token=2))


def test_zero_judged_replies_refuses_instead_of_dividing_by_zero(tmp_path):
    reasons = _gate(tmp_path, count=0)
    assert any("rare corpus word" in r for r in reasons)


def test_confirmation_is_read_against_the_reports_adapter_not_the_directory(tmp_path):
    # The report names another adapter, so a confirmation of this directory's adapter must not satisfy it.
    reasons = _gate(tmp_path, adapter__sha256="0" * 64)
    assert any("another adapter" in r for r in reasons)
    assert any("confirmation" in r for r in reasons)
