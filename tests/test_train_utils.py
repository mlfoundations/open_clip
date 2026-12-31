"""Public trainer helper behavior across current and legacy import paths."""
import logging
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from open_clip.model_traits import CLIP_TRAITS, get_model_traits
from open_clip.task import CLIPTask, unwrap_model
from open_clip_train import file_utils, legacy_main, legacy_train, main, train
from open_clip_train.audio_data import AudioCaptionTokenizer
from open_clip_train.params import parse_args
from open_clip_train.scheduler import cosine_lr
from util_test import VariableTokenizer, create_tiny_model


def test_tuple_output_helpers_remain_callable():
    output = (torch.randn(2, 4), torch.randn(2, 4), torch.tensor(1.5))
    for helper in (train.postprocess_clip_output, legacy_train.postprocess_clip_output):
        result = helper(output)
        assert list(result) == ["image_features", "text_features", "logit_scale"]
        assert all(actual is expected for actual, expected in zip(result.values(), output))


def test_unwrap_model_supports_both_wrapper_orders():
    model = SimpleNamespace(traits=CLIP_TRAITS)
    for first, second in [("module", "_orig_mod"), ("_orig_mod", "module")]:
        wrapped = SimpleNamespace(**{first: SimpleNamespace(**{second: model})})
        assert unwrap_model(wrapped) is model
        assert get_model_traits(wrapped) == CLIP_TRAITS


def test_seed_and_meter_helpers_agree_across_trainers():
    main.random_seed(19, rank=2)
    expected = (torch.rand(2), np.random.rand(2), random.random())
    legacy_main.random_seed(19, rank=2)
    actual = (torch.rand(2), np.random.rand(2), random.random())
    torch.testing.assert_close(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2] == expected[2]
    for meter_cls in (train.AverageMeter, legacy_train.AverageMeter):
        meter = meter_cls()
        meter.update(2, 3)
        meter.update(6, 1)
        assert (meter.val, meter.avg, meter.count) == (6, 3, 4)
        meter.reset()
        assert (meter.val, meter.avg, meter.count) == (0, 0, 0)


@pytest.mark.parametrize("trainer", [train, legacy_train])
@pytest.mark.parametrize("console,metrics,console_count,metric_steps", [
    (0, 0, 0, []),
    (0, 3, 0, [0, 3, 5]),
    (2, 0, 4, []),
    (2, 3, 4, [0, 3, 5]),
])
def test_train_logging_intervals(trainer, console, metrics, console_count, metric_steps, caplog):
    args = parse_args([
        "--device", "cpu", "--precision", "fp32", "--batch-size", "2", "--skip-scheduler",
        "--log-every-n-steps", str(console), "--log-metric-every-n-steps", str(metrics),
    ])
    args.rank, args.world_size, args.distill, args.wandb = 0, 1, False, False
    model = create_tiny_model()
    task = CLIPTask(model, verbose=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.)

    class Loader(list):
        num_batches = 6
        num_samples = 12

    loader = Loader([task.create_dummy_batch(batch_size=2)] * Loader.num_batches)
    data = {"train": SimpleNamespace(dataloader=loader, set_epoch=lambda epoch: None)}
    logged_steps = []

    def add_scalar(key, value, step):
        if key == "train/loss":
            logged_steps.append(step)

    writer = SimpleNamespace(add_scalar=add_scalar)
    with caplog.at_level(logging.INFO):
        if trainer is train:
            state = train.TrainState(task=task, optimizer=optimizer)
            train.train_one_epoch(state, data, args, tb_writer=writer)
        else:
            legacy_train.train_one_epoch(model, data, task.loss, 0, optimizer, None, None, None, args, tb_writer=writer)

    assert sum(line.startswith("Train Epoch:") for line in caplog.messages) == console_count
    assert logged_steps == metric_steps


@pytest.mark.parametrize("trainer", [train, legacy_train])
def test_incomplete_accumulation_window_does_not_advance_schedule(trainer):
    args = parse_args(["--device", "cpu", "--precision", "fp32", "--batch-size", "2", "--accum-freq", "2"])
    args.rank, args.world_size, args.distill, args.wandb = 0, 1, False, False
    model = create_tiny_model()
    task = CLIPTask(model, verbose=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.)

    class Loader(list):
        num_batches = 3
        num_samples = 6

    loader = Loader([task.create_dummy_batch(batch_size=2)] * Loader.num_batches)
    data = {"train": SimpleNamespace(dataloader=loader, set_epoch=lambda epoch: None)}
    # One full window, all warmup. Scheduling the leftover batch enters a zero-length cosine decay.
    scheduler = cosine_lr(optimizer, base_lr=0.01, warmup_length=1, steps=1)
    if trainer is train:
        state = train.TrainState(task=task, optimizer=optimizer, scheduler=scheduler)
        train.train_one_epoch(state, data, args)
        assert (state.global_step, state.samples_seen) == (1, 4)
    else:
        legacy_train.train_one_epoch(model, data, task.loss, 0, optimizer, None, scheduler, None, args)
    assert optimizer.param_groups[0]["lr"] == 0.01


@pytest.mark.parametrize("entrypoint", [main, legacy_main])
def test_checkpoint_selection_ignores_interrupted_save(entrypoint, tmp_path):
    (tmp_path / "tmp.pt").write_bytes(b"partial")
    assert entrypoint.get_latest_checkpoint(str(tmp_path), False) is None
    checkpoint = tmp_path / "epoch_10.pt"
    checkpoint.touch()
    assert entrypoint.get_latest_checkpoint(str(tmp_path), False) == str(checkpoint)


def test_remote_checkpoint_selection_ignores_interrupted_save(monkeypatch):
    response = SimpleNamespace(returncode=0, stdout=b"date 100 epoch_10.pt\ndate 7 tmp.pt\n")
    monkeypatch.setattr(file_utils.subprocess, "run", lambda *args, **kwargs: response)
    assert main.get_latest_checkpoint("s3://bucket/run", True).endswith("epoch_10.pt")


def test_fsspec_sync_skips_interrupted_save(tmp_path):
    run, remote = tmp_path / "run", tmp_path / "remote"
    (run / "checkpoints").mkdir(parents=True)
    for name in ("checkpoints/epoch_10.pt", "checkpoints/epoch_latest.pt", "checkpoints/tmp.pt", "tmp.pt"):
        (run / name).write_bytes(b"data")
    assert file_utils.remote_sync(run.as_posix(), remote.as_posix(), "fsspec")
    assert (remote / "checkpoints/epoch_10.pt").read_bytes() == b"data"
    assert (remote / "tmp.pt").read_bytes() == b"data"
    assert not (remote / "checkpoints/epoch_latest.pt").exists()
    assert not (remote / "checkpoints/tmp.pt").exists()


def test_s3_sync_skips_interrupted_save(monkeypatch):
    def run(cmd, **kwargs):
        exclusions = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--exclude"]
        assert "checkpoints/tmp.pt" in exclusions
        assert "*epoch_latest.pt" in exclusions
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(file_utils.subprocess, "run", run)
    assert file_utils.remote_sync("run", "s3://bucket/run", "s3")


def test_checkpoint_selection_preserves_legacy_sharded_exclusion(tmp_path):
    checkpoint_root = str(tmp_path)
    assert main.get_latest_checkpoint(checkpoint_root, False) is None
    for epoch in (2, 10):
        (tmp_path / f"epoch_{epoch}.pt").touch()
    incomplete = tmp_path / "epoch_30"
    incomplete.mkdir()
    sharded = tmp_path / "epoch_20"
    sharded.mkdir()
    (sharded / ".metadata").touch()
    (sharded / "_metadata_extra.pt").touch()
    assert main.get_latest_checkpoint(checkpoint_root, False) == str(sharded)
    assert legacy_main.get_latest_checkpoint(checkpoint_root, False) == str(tmp_path / "epoch_10.pt")


@pytest.mark.parametrize("entrypoint", [main, legacy_main])
def test_remote_checkpoint_selection(entrypoint, monkeypatch):
    response = SimpleNamespace(returncode=0, stdout=b"date 100 epoch_2.pt\ndate 100 epoch_10.pt\n")
    monkeypatch.setattr(file_utils.subprocess, "run", lambda *args, **kwargs: response)
    assert entrypoint.get_latest_checkpoint("s3://bucket/run", True) == "s3://bucket/run/epoch_10.pt"
    response.returncode = 1
    assert entrypoint.get_latest_checkpoint("s3://bucket/run", True) is None


@pytest.mark.parametrize("variable", [False, True])
def test_audio_tokenizer_pickle(variable):
    tokenizer = VariableTokenizer()
    expected = tokenizer("a sound", pad=not variable)[0]
    encode = pickle.loads(pickle.dumps(AudioCaptionTokenizer(tokenizer, variable=variable)))
    torch.testing.assert_close(encode(b'{"caption": "a sound"}'), expected)
