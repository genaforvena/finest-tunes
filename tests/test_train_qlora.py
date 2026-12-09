"""Row 2.3 helpers: the QLoRA recipe's windowing and labels, on synthetic token ids (no model, no GPU).

The refusal test needs the training stack (torch, peft, transformers) and is skipped without it. The real
run is `finest_tunes.train_qlora` on the owner's prepared examples, not a test.
"""
import pytest

from finest_tunes import train_qlora as q


def test_window_keeps_short_examples_whole():
    ids, mask = [1, 2, 3], [0, 1, 1]
    assert q.window(ids, mask, seq=8) == ([1, 2, 3], [0, 1, 1])


def test_window_keeps_the_last_tokens_of_a_long_example():
    ids = list(range(10))
    mask = [0] * 7 + [1, 1, 1]
    wi, wm = q.window(ids, mask, seq=4)
    assert wi == [6, 7, 8, 9]
    assert wm == [0, 1, 1, 1]


def test_window_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        q.window([1, 2], [1], seq=4)


def test_labels_cover_only_masked_positions_inside_the_loss_window():
    ids = list(range(100, 110))  # 10 tokens
    mask = [1, 1, 1, 1, 0, 0, 1, 1, 0, 1]
    labels = q.make_labels(ids, mask, loss_window=4)  # window starts at max(1, 10-4) = 6
    # window starts at 6: positions 6, 7 and 9 are masked in, position 8 is masked out
    assert labels == [q.IGNORE] * 6 + [106, 107, q.IGNORE, 109]


def test_labels_never_include_position_zero():
    labels = q.make_labels([5, 6], [1, 1], loss_window=256)
    assert labels == [q.IGNORE, 6]


def test_usable_indices_drop_rows_whose_loss_is_outside_the_window():
    # only the first 2 positions are masked; with loss_window=2 over 10 tokens nothing is in the window
    early = ([1] * 10, [1, 1] + [0] * 8)
    late = ([1] * 10, [0] * 8 + [1, 1])
    assert q.usable_indices([early, late], seq=10, loss_window=2) == [1]


def test_refuses_on_low_gpu_memory_before_any_file_is_written(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from finest_tunes import train

    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text('{"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]}\n', encoding="utf-8")
    (data / "manifest.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "run"
    with pytest.raises(train.GpuMemoryError):
        q.run(data, tmp_path / "no-model", out, gpu_probe=lambda: "1000\n", min_free_mib=11 * 1024)
    assert not out.exists()


def test_lr_warms_up_then_decays_to_the_floor():
    total = 100  # warmup is round(5) = 5 steps
    lrs = [q.lr_at(s, total, peak=1.0) for s in range(total)]
    assert lrs[0] == pytest.approx(0.2)  # first step is 1/5 of peak
    assert lrs[4] == pytest.approx(1.0)  # warmup ends at the peak
    assert all(a >= b for a, b in zip(lrs[4:], lrs[5:], strict=False))  # cosine never rises after the peak
    assert lrs[-1] == pytest.approx(q.MIN_LR_FRAC, abs=0.02)


def test_lr_rejects_an_empty_run():
    with pytest.raises(ValueError):
        q.lr_at(0, 0)


def test_optimiser_steps_per_epoch_group_micro_batches_by_accumulation():
    # 10 examples, micro 4 -> 3 micro-batches; accum 4 -> one partial optimiser step
    assert q.optimiser_steps_per_epoch(10, 4, 4) == 1
    # 671 steps per epoch for ~10,740 examples at micro 4, accum 4 (ceil(2685/4))
    assert q.optimiser_steps_per_epoch(10740, 4, 4) == 672
    assert q.micro_batches(list(range(10)), 4) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_pad_batch_right_pads_with_masked_attention_and_ignored_labels():
    windows = [([1, 2, 3], [0, 1, 1]), ([4, 5], [0, 1])]
    ids, att, lab = q.pad_batch(windows, pad_id=0)
    assert ids == [[1, 2, 3], [4, 5, 0]]
    assert att == [[1, 1, 1], [1, 1, 0]]
    assert lab == [[q.IGNORE, 2, 3], [q.IGNORE, 5, q.IGNORE]]


def test_cut_count_counts_rows_that_lose_their_beginning():
    rows = [([1] * 5, [1] * 5), ([1] * 9, [1] * 9)]
    assert q.cut_count(rows, seq=6) == 1
