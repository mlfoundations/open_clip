import pytest

from open_clip_train.params import parse_args


@pytest.mark.parametrize("value,accum,interval", [(-1, 1, 0), (0, 1, 0), (1, 1, 1), (7, 7, 7)])
def test_training_intervals(value, accum, interval):
    args = parse_args([
        "--accum-freq", str(value),
        "--log-every-n-steps", str(value),
        "--log-metric-every-n-steps", str(value),
    ])
    assert args.accum_freq == accum
    assert args.log_every_n_steps == args.log_metric_every_n_steps == interval


def test_distributed_clip_flags_are_optional():
    defaults = parse_args([])
    assert defaults.local_loss and defaults.gather_with_grad
    assert parse_args(["--local-loss", "--gather-with-grad"]) == defaults


@pytest.mark.parametrize("impl", ["reduce", "shift"])
def test_legacy_siglip_cli_choices(impl):
    assert parse_args(["--siglip", "--loss-dist-impl", impl]).loss_dist_impl == impl


def test_opt_kwargs_parse_timm_style_key_values():
    args = parse_args([
        "--opt-kwargs",
        "foreach=False",
        "amsgrad=True",
        "max_grad_norm=1.0",
        "mode=fast",
    ])

    assert args.opt_kwargs == {
        "foreach": False,
        "amsgrad": True,
        "max_grad_norm": 1.0,
        "mode": "fast",
    }


def test_val_retrieval_chunk_size_parse():
    args = parse_args(["--val-retrieval-chunk-size", "128"])

    assert args.val_retrieval_chunk_size == 128


def test_val_retrieval_precision_parse():
    args = parse_args(["--val-retrieval-precision", "model"])

    assert args.val_retrieval_precision == "model"


def test_caption_loss_options_parse():
    args = parse_args([
        "--caption-z-loss-weight", "1e-4",
        "--caption-loss-compute-dtype", "model",
        "--caption-loss-chunk-size", "512",
    ])

    assert args.caption_z_loss_weight == 1e-4
    assert args.caption_loss_compute_dtype == "model"
    assert args.caption_loss_chunk_size == 512


def test_contrastive_loss_compute_dtype_parse():
    assert parse_args([]).contrastive_loss_compute_dtype == "model"
    assert parse_args(["--contrastive-loss-compute-dtype", "float32"]).contrastive_loss_compute_dtype == "float32"
    assert parse_args(["--contrastive-loss-compute-dtype", "model"]).contrastive_loss_compute_dtype == "model"


@pytest.mark.parametrize("option", [
    ["--caption-z-loss-weight=-1e-4"],
    ["--caption-loss-chunk-size", "0"],
])
def test_caption_loss_options_reject_invalid_values(option):
    with pytest.raises(ValueError):
        parse_args(option)


def test_siglip_chunk_size_rejects_negative_values():
    with pytest.raises(ValueError, match="--siglip-chunk-size must be >= 0"):
        parse_args(["--siglip", "--siglip-chunk-size", "-1"])


def test_lock_text_freeze_layer_norm_defaults_true():
    assert parse_args([]).lock_text_freeze_layer_norm is True
    assert parse_args(["--lock-text-freeze-layer-norm"]).lock_text_freeze_layer_norm is True
    assert parse_args(["--no-lock-text-freeze-layer-norm"]).lock_text_freeze_layer_norm is False


def test_opt_kwargs_preserve_equals_in_value():
    args = parse_args(["--opt-kwargs", "mode='a=b'", "foreach=False"])
    assert args.opt_kwargs == {"mode": "a=b", "foreach": False}


def test_aug_cfg_missing_assignment(capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["--aug-cfg", "scale"])
    assert exc.value.code == 2
    assert "--aug-cfg" in capsys.readouterr().err
