"""Public trainer helper behavior across current and legacy import paths."""
import logging
import pickle
import random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from open_clip.model_traits import CLIP_TRAITS, get_model_traits
from open_clip.task import CLIPTask, unwrap_model
from open_clip_train import file_utils, legacy_main, legacy_train, main, train
from open_clip_train.audio_data import AudioCaptionTokenizer
from open_clip_train.params import parse_args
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
@pytest.mark.parametrize("console,metrics,console_steps,metric_steps", [
    (0, 0, [], []),
    (0, 3, [], [0, 3, 5]),
    (2, 0, [0, 2, 4, 5], []),
    (2, 3, [0, 2, 4, 5], [0, 3, 5]),
])
def test_train_logging_intervals(trainer, console, metrics, console_steps, metric_steps, monkeypatch, caplog):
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
    writer = Mock()
    reduce_losses = Mock(wraps=trainer.reduce_losses_for_logging)
    monkeypatch.setattr(trainer, "reduce_losses_for_logging", reduce_losses)
    with caplog.at_level(logging.INFO):
        if trainer is train:
            state = train.TrainState(task=task, optimizer=optimizer)
            train.train_one_epoch(state, data, args, tb_writer=writer)
            assert state.global_step == loader.num_batches
        else:
            legacy_train.train_one_epoch(model, data, task.loss, 0, optimizer, None, None, None, args, tb_writer=writer)

    lines = [line for line in caplog.messages if line.startswith("Train Epoch:")]
    assert len(lines) == len(console_steps)
    for step, line in zip(console_steps, lines):
        assert f"{(step + 1) * args.batch_size}/{loader.num_samples} " in line
    scalars = [call.args for call in writer.add_scalar.call_args_list]
    assert [step for key, _, step in scalars if key == "train/loss"] == metric_steps
    assert reduce_losses.call_count == len(set(console_steps + metric_steps))
    if trainer is train:
        epoch_steps = [loader.num_batches - 1] if console or metrics else []
        assert [step for key, _, step in scalars if key == "train/loss_epoch_avg"] == epoch_steps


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
