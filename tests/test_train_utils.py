"""Public trainer helper behavior across current and legacy import paths."""
import logging
import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from open_clip import factory
from open_clip.model_traits import CLIP_TRAITS, get_model_traits
from open_clip.task import CLIPTask, unwrap_model
from open_clip_train import file_utils, legacy_main, legacy_train, main, train
from open_clip_train.audio_data import AudioCaptionTokenizer
from open_clip_train.params import parse_args
from test_data_csv import _make_csv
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


@pytest.mark.parametrize("entrypoint,trainer", [(main, train), (legacy_main, legacy_train)])
def test_eval_only_run_logs_to_wandb(entrypoint, trainer, tmp_path, monkeypatch):
    monkeypatch.setitem(factory._MODEL_CONFIGS, "tiny-clip", dict(
        embed_dim=16,
        vision_cfg=dict(image_size=32, patch_size=16, width=32, head_width=16, layers=1),
        text_cfg=dict(context_length=8, vocab_size=49408, width=32, heads=2, layers=1),
    ))
    configs, logged = [], []
    wandb = SimpleNamespace(
        __name__="wandb",
        init=lambda **kwargs: configs.append(dict(kwargs["config"])),
        log=lambda values, step=None: logged.append((values, step)),
        save=lambda path: None,
    )
    monkeypatch.setattr(entrypoint, "wandb", wandb)
    monkeypatch.setattr(trainer, "wandb", wandb)
    monkeypatch.setattr(entrypoint, "setup_logging", lambda *args, **kwargs: None)

    entrypoint.main([
        "--device", "cpu", "--precision", "fp32", "--workers", "0", "--batch-size", "2",
        "--model", "tiny-clip", "--logs", str(tmp_path / "logs"), "--name", "eval", "--report-to", "wandb",
        "--val-data", str(_make_csv(tmp_path, n=4)), "--csv-caption-key", "caption",
    ])

    assert configs[0]["val_sz"] == 4 and "train_sz" not in configs[0]
    (values, step), = logged
    assert values["val/num_samples"] == 4 and step is None


@pytest.mark.parametrize("variable", [False, True])
def test_audio_tokenizer_pickle(variable):
    tokenizer = VariableTokenizer()
    expected = tokenizer("a sound", pad=not variable)[0]
    encode = pickle.loads(pickle.dumps(AudioCaptionTokenizer(tokenizer, variable=variable)))
    torch.testing.assert_close(encode(b'{"caption": "a sound"}'), expected)
