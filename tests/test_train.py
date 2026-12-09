"""Row 2.1: a CPU smoke run of `train` on the synthetic data, with a tiny stand-in model.

These need torch, peft and transformers, so they are skipped where those are not installed (the gate's
`python3` has none of them). Run them with the training environment:

    /path/to/venv/bin/python -m pytest tests/test_train.py
"""
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from finest_tunes import prepare, train  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "examples/telegram_desktop/result.json"
OWNER_ID = "user1000"


class ChatMLChars:
    """A character tokenizer with a ChatML-like template, written here so no model download is needed."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        out = "".join(
            f"<|{m['role']}|>\n{prepare.NON_THINKING_OPEN if m['role'] == 'assistant' else ''}{m['content']}<|end|>\n"
            for m in messages
        )
        if add_generation_prompt:
            out += "<|assistant|>\n" + (prepare.NON_THINKING_OPEN if enable_thinking is False else "")
        return out

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    d = tmp_path_factory.mktemp("prepared")
    prepare.run(EXPORT, d, OWNER_ID, ChatMLChars(), seed=1)
    return d


def test_smoke_run_writes_an_adapter_and_a_run_record_with_finite_losses(prepared, tmp_path):
    rec = train.train(prepared, tmp_path / "run", steps=3, seed=1)
    assert len(rec["losses"]) == 3
    assert all(math.isfinite(x) for x in rec["losses"])
    assert (tmp_path / "run" / "adapter" / "adapter_config.json").exists()
    assert (tmp_path / "run" / "adapter" / "adapter_model.safetensors").exists()
    saved = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert saved == rec


def test_run_record_names_the_data_it_was_trained_on_by_manifest_hash(prepared, tmp_path):
    import hashlib

    rec = train.train(prepared, tmp_path / "run", steps=1, seed=1)
    digest = hashlib.sha256((prepared / "manifest.json").read_bytes()).hexdigest()
    assert rec["data"]["manifest_sha256"] == digest
    assert rec["data"]["train_rows"] == json.loads((prepared / "manifest.json").read_text())["train"]["examples"]
    for key in ("torch", "transformers", "peft", "python"):
        assert rec["versions"][key]


def test_same_seed_gives_the_same_losses(prepared, tmp_path):
    a = train.train(prepared, tmp_path / "a", steps=3, seed=7)
    b = train.train(prepared, tmp_path / "b", steps=3, seed=7)
    assert a["losses"] == pytest.approx(b["losses"])


def test_the_run_record_and_adapter_are_private(prepared, tmp_path):
    import stat

    train.train(prepared, tmp_path / "run", steps=1, seed=1)
    assert stat.S_IMODE((tmp_path / "run" / "run.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "run" / "adapter" / "adapter_model.safetensors").stat().st_mode) == 0o600


def test_a_row_with_no_loss_tokens_is_refused(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text("{}", encoding="utf-8")
    (data / "train.jsonl").write_text('{"input_ids": [1, 2], "loss_mask": [0, 0]}\n', encoding="utf-8")
    with pytest.raises(train.TrainError, match="no loss tokens"):
        train.train(data, tmp_path / "run", steps=1)


def test_gpu_run_refuses_to_start_when_free_memory_is_short_and_creates_nothing(prepared, tmp_path):
    out = tmp_path / "gpu-run"
    with pytest.raises(train.GpuMemoryError, match="not started"):
        train.train(prepared, out, steps=1, device="cuda", min_free_mib=11264, gpu_probe=lambda: "2000\n")
    assert not out.exists()


def test_gpu_run_refuses_when_free_memory_cannot_be_read(prepared, tmp_path):
    def unreadable():
        raise OSError("no nvidia-smi")

    with pytest.raises(train.GpuMemoryError, match="cannot read"):
        train.train(prepared, tmp_path / "gpu-run", steps=1, device="cuda", gpu_probe=unreadable)
    with pytest.raises(train.GpuMemoryError, match="no number"):
        train.gpu_free_mib(lambda: "N/A\n")


def test_check_passes_with_enough_free_memory_and_reports_it():
    assert train.check_gpu(11264, probe=lambda: "11600\n") == 11600
    with pytest.raises(train.GpuMemoryError):
        train.check_gpu(11264, probe=lambda: "11263\n")


def test_the_trainer_never_signals_or_stops_a_process():
    source = Path(train.__file__).read_text(encoding="utf-8")
    for word in ("os.kill", "signal.", "killpg", "pkill", "SIGKILL", "SIGTERM", "terminate(", "kill("):
        assert word not in source, word
