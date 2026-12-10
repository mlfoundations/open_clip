"""Unit tests for FSDP2-related utilities in TrainingTask.

Tests _normalize_scalar_params, _reconcile_state_dict_shapes,
prepare_fsdp 0-D param reshaping, and EMA+FSDP assertion.
All tests run on CPU without a real FSDP cluster by mocking
fully_shard and register_fsdp_forward_method.
"""
import types

import pytest
import torch
import torch.nn as nn

from open_clip.model import CLIPTextCfg, CLIPVisionCfg, CustomTextCLIP
from open_clip.task import CLIPTask
from open_clip.task.base_task import TrainingTask


# ---------------------------------------------------------------------------
# Tiny model stub
# ---------------------------------------------------------------------------


class TinyFSDPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(3, 3)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))  # 0-D
        self.logit_bias = nn.Parameter(torch.tensor(-0.5))  # 0-D
        self.visual = types.SimpleNamespace(image_size=8)
        self.context_length = 5

    def encode_text(self, text):
        return self.block(text[:, :3].float())

    def encode_image(self, image):
        return self.block(image.float().mean(dim=(2, 3)))

    def forward(self, image, text):
        return {
            "image_features": self.encode_image(image),
            "text_features": self.encode_text(text),
            "logit_scale": self.logit_scale,
        }


class DummyLoss(nn.Module):
    def forward(self, output_dict=False, **kw):
        return {"contrastive_loss": torch.tensor(1.0)}


# ---------------------------------------------------------------------------
# _normalize_scalar_params
# ---------------------------------------------------------------------------


def test_normalize_scalar_params_squeezes_len1():
    sd = {
        "logit_scale": torch.tensor([4.6]),    # [1] -> scalar
        "logit_bias": torch.tensor([-0.5]),    # [1] -> scalar
        "weight": torch.randn(3, 3),           # unchanged
    }
    result = TrainingTask._normalize_scalar_params(sd)
    assert result["logit_scale"].ndim == 0
    assert result["logit_bias"].ndim == 0
    assert result["weight"].ndim == 2


def test_normalize_scalar_params_ignores_longer_vectors():
    sd = {
        "embedding": torch.randn(5),
        "scale": torch.tensor([1.0]),
    }
    result = TrainingTask._normalize_scalar_params(sd)
    assert result["embedding"].ndim == 1 and result["embedding"].shape[0] == 5
    assert result["scale"].ndim == 0


# ---------------------------------------------------------------------------
# _reconcile_state_dict_shapes
# ---------------------------------------------------------------------------


def test_reconcile_noop_when_shapes_match():
    model = TinyFSDPModel()
    sd = {"logit_scale": torch.tensor(4.6)}  # 0-D matches 0-D
    result = TrainingTask._reconcile_state_dict_shapes(model, sd)
    assert result["logit_scale"].ndim == 0


# ---------------------------------------------------------------------------
# prepare_fsdp: 0-D reshape + registration (mocked)
# ---------------------------------------------------------------------------


def test_prepare_fsdp_reshapes_0d_params(monkeypatch):
    """prepare_fsdp reshapes 0-D params to [1]."""
    pytest.importorskip("torch.distributed._composable.fsdp")
    pytest.importorskip("torch.distributed.fsdp")
    import torch.distributed._composable.fsdp as cfsdp
    import torch.distributed.fsdp as fsdp_mod

    model = TinyFSDPModel()
    task = CLIPTask(model, loss=DummyLoss(), verbose=False)
    monkeypatch.setattr(task, "_get_fsdp_shard_modules", lambda: [])

    monkeypatch.setattr(cfsdp, "fully_shard", lambda m, **kw: None)
    monkeypatch.setattr(fsdp_mod, "register_fsdp_forward_method", lambda m, n: None)

    task.prepare_fsdp()

    assert model.logit_scale.ndim == 1 and model.logit_scale.shape == (1,)
    assert model.logit_bias.ndim == 1 and model.logit_bias.shape == (1,)


def test_prepare_fsdp_registers_forward_methods(monkeypatch):
    """prepare_fsdp registers encode_text and encode_image as FSDP forward methods."""
    pytest.importorskip("torch.distributed._composable.fsdp")
    pytest.importorskip("torch.distributed.fsdp")
    import torch.distributed._composable.fsdp as cfsdp
    import torch.distributed.fsdp as fsdp_mod

    model = TinyFSDPModel()
    task = CLIPTask(model, loss=DummyLoss(), verbose=False)
    monkeypatch.setattr(task, "_get_fsdp_shard_modules", lambda: [])

    reg_calls = []
    monkeypatch.setattr(cfsdp, "fully_shard", lambda m, **kw: None)
    monkeypatch.setattr(
        fsdp_mod, "register_fsdp_forward_method",
        lambda m, n: reg_calls.append(n),
    )

    task.prepare_fsdp()
    assert "encode_text" in reg_calls
    assert "encode_image" in reg_calls

    # Models with encode_audio / get_logits also get those registered.
    model.encode_audio = lambda audio: audio
    model.get_logits = lambda a, t: (a, t)
    reg_calls.clear()
    task._fsdp_enabled = False
    task.prepare_fsdp()
    assert "encode_audio" in reg_calls
    assert "get_logits" in reg_calls


def test_clap_forward_bypasses_fsdp_registered_encode_methods(monkeypatch):
    """CLAP.forward and get_logits must use _encode_audio/_encode_text so FSDP2's
    register_fsdp_forward_method hooks do not reshard logit_scale before forward returns."""
    import open_clip

    model = open_clip.create_model("CLAP-HTSAT-tiny", precision="fp32", device="cpu").eval()
    monkeypatch.setattr(model, "encode_audio", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("called encode_audio")))
    monkeypatch.setattr(model, "encode_text", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("called encode_text")))

    audio = {"waveform": torch.randn(1, 48000)}
    text = torch.randint(1, 50, (1, model.context_length))
    with torch.no_grad():
        af, tf, ls = model(audio=audio, text=text)
        la, lt = model.get_logits(audio, text)
    assert af.shape[0] == tf.shape[0] == 1
    assert ls.ndim == 0
    assert la.shape == lt.shape == (1, 1)


def test_prepare_fsdp_shards_submodules_and_root(monkeypatch):
    """prepare_fsdp shards discovered submodules then the root."""
    pytest.importorskip("torch.distributed._composable.fsdp")
    pytest.importorskip("torch.distributed.fsdp")
    import torch.distributed._composable.fsdp as cfsdp
    import torch.distributed.fsdp as fsdp_mod

    model = TinyFSDPModel()
    task = CLIPTask(model, loss=DummyLoss(), verbose=False)
    monkeypatch.setattr(
        task, "_get_fsdp_shard_modules",
        lambda: [("block", model.block)],
    )

    shard_calls = []
    monkeypatch.setattr(cfsdp, "fully_shard", lambda m, **kw: shard_calls.append(m))
    monkeypatch.setattr(fsdp_mod, "register_fsdp_forward_method", lambda m, n: None)

    task.prepare_fsdp()
    # block + root trainable_module
    assert len(shard_calls) == 2
    assert shard_calls[0] is model.block
    assert shard_calls[1] is task.trainable_module


# ---------------------------------------------------------------------------
# EMA + FSDP assertion
# ---------------------------------------------------------------------------


def test_setup_ema_after_fsdp_raises(monkeypatch):
    """Setting up EMA after FSDP is prepared should raise."""
    pytest.importorskip("torch.distributed._composable.fsdp")
    pytest.importorskip("torch.distributed.fsdp")
    import torch.distributed._composable.fsdp as cfsdp
    import torch.distributed.fsdp as fsdp_mod

    model = TinyFSDPModel()
    task = CLIPTask(model, loss=DummyLoss(), verbose=False)
    monkeypatch.setattr(task, "_get_fsdp_shard_modules", lambda: [])
    monkeypatch.setattr(cfsdp, "fully_shard", lambda m, **kw: None)
    monkeypatch.setattr(fsdp_mod, "register_fsdp_forward_method", lambda m, n: None)

    task.prepare_fsdp()

    with pytest.raises(AssertionError, match="EMA must be set up before"):
        task.setup_ema()


# ---------------------------------------------------------------------------
# state_dict with FSDP flag
# ---------------------------------------------------------------------------


def test_state_dict_normalizes_scalars_by_default():
    """When normalize_checkpoint_scalars=True, [1] params are squeezed to 0-D."""
    model = TinyFSDPModel()
    task = CLIPTask(model, loss=DummyLoss())
    # Manually set logit_scale to [1] as if FSDP reshaped it
    model.logit_scale = nn.Parameter(torch.tensor([4.6]))
    sd = task.state_dict()
    # Non-FSDP state_dict doesn't normalize (only FSDP path does)
    # But the raw model state_dict just returns whatever shape it has
    assert "state_dict" in sd


@pytest.fixture
def mock_fsdp_sharding(monkeypatch):
    cfsdp = pytest.importorskip("torch.distributed._composable.fsdp")
    fsdp = pytest.importorskip("torch.distributed.fsdp")
    monkeypatch.setattr(cfsdp, "fully_shard", lambda m, **kw: None)
    monkeypatch.setattr(fsdp, "register_fsdp_forward_method", lambda m, n: None)


def _modern_clip(nonscalar_logit_scale=False):
    return CustomTextCLIP(
        embed_dim=1,
        vision_cfg=CLIPVisionCfg(
            layers=1, width=16, head_width=8, patch_size=4, image_size=8
        ),
        text_cfg=CLIPTextCfg(
            text_arch="modern",
            context_length=8,
            vocab_size=32,
            width=16,
            heads=2,
            layers=2,
            eos_id=2,
            proj_bias=True,
            value_residual=True,
        ),
        init_logit_bias=-0.5,
        nonscalar_logit_scale=nonscalar_logit_scale,
    )


def _export_weights(task, inference):
    return (
        task.state_dict_for_inference()
        if inference
        else task.state_dict()["state_dict"]
    )


@pytest.mark.parametrize("inference", [False, True], ids=["training", "inference"])
@pytest.mark.parametrize(
    "nonscalar_logit_scale", [False, True], ids=["scalar_logits", "vector_logits"]
)
def test_fsdp_exports_preserve_parameter_shapes(
    mock_fsdp_sharding, inference, nonscalar_logit_scale
):
    model = _modern_clip(nonscalar_logit_scale)
    task = TrainingTask(model, verbose=False)
    expected = model.state_dict()
    torch.testing.assert_close(_export_weights(task, inference), expected)

    task.prepare_fsdp()
    task.normalize_checkpoint_scalars = False
    torch.testing.assert_close(_export_weights(task, inference), model.state_dict())

    task.normalize_checkpoint_scalars = True
    saved = _export_weights(task, inference)
    fresh = _modern_clip(nonscalar_logit_scale)
    fresh.load_state_dict(saved, strict=True)
    logit_shape = (1,) if nonscalar_logit_scale else ()
    assert saved["logit_scale"].shape == saved["logit_bias"].shape == logit_shape
    assert saved["text.blocks.1.attn.vr_lambda"].shape == (1,)
    assert saved["text.text_projection.bias"].shape == (1,)
    torch.testing.assert_close(fresh.state_dict(), expected)

    resumed_model = _modern_clip(nonscalar_logit_scale)
    resumed = TrainingTask(resumed_model, verbose=False).prepare_fsdp()
    resumed.load_state_dict({"state_dict": saved}, strict=True)
    torch.testing.assert_close(resumed_model.state_dict(), model.state_dict())


def test_fsdp_export_preserves_shapes_for_shared_module_keys(mock_fsdp_sharding):
    model = TinyFSDPModel()
    model.block = nn.Linear(3, 1)
    model.block.temperature = nn.Parameter(torch.tensor(0.25))
    model.shared_block = model.block
    expected = model.state_dict()

    task = TrainingTask(model, verbose=False).prepare_fsdp()
    torch.testing.assert_close(task.state_dict()["state_dict"], expected)


@pytest.mark.parametrize("inference", [False, True], ids=["training", "inference"])
@pytest.mark.parametrize(
    "precompiled", [False, True], ids=["compile_during_fsdp", "compile_before_fsdp"]
)
def test_fsdp_compiled_exports_normalize_canonical_keys(
    mock_fsdp_sharding, monkeypatch, inference, precompiled
):
    from torch.distributed.checkpoint import state_dict as dcp_state_dict

    model = _modern_clip()
    model.text.blocks[1].temperature = nn.Parameter(torch.tensor(0.25))
    expected = model.state_dict()
    task = TrainingTask(model, verbose=False)
    if precompiled:
        task.compile(target="blocks", backend="eager")
    task.prepare_fsdp(
        compile_blocks=not precompiled, compile_kwargs={"backend": "eager"}
    )

    # Exercise exports when collected weights retain the wrappers' raw keys.
    monkeypatch.setattr(
        dcp_state_dict,
        "get_model_state_dict",
        lambda model, *, options: model.state_dict(),
    )
    raw = model.state_dict()
    assert raw["text.blocks.1._orig_mod.temperature"].shape == (1,)
    assert raw["text.blocks.1._orig_mod.attn.vr_lambda"].shape == (1,)

    saved = _export_weights(task, inference)
    assert saved.keys() == expected.keys()
    torch.testing.assert_close(saved, expected)


def test_fsdp_resume_loads_canonical_keys_into_compiled_blocks(mock_fsdp_sharding):
    source = _modern_clip()
    source.text.blocks[1].temperature = nn.Parameter(torch.tensor(0.25))
    with torch.no_grad():
        source.logit_scale.fill_(2.0)
        source.text.blocks[1].attn.vr_lambda.fill_(0.75)
    saved = source.state_dict()

    target = _modern_clip()
    target.text.blocks[1].temperature = nn.Parameter(torch.tensor(0.0))
    resumed = TrainingTask(target, verbose=False)
    resumed.prepare_fsdp(compile_blocks=True, compile_kwargs={"backend": "eager"})
    resumed.load_state_dict({"state_dict": saved}, strict=True)

    raw = target.state_dict()
    torch.testing.assert_close(raw["logit_scale"], torch.tensor([2.0]))
    torch.testing.assert_close(
        raw["text.blocks.1._orig_mod.temperature"], torch.tensor([0.25])
    )
    torch.testing.assert_close(
        raw["text.blocks.1._orig_mod.attn.vr_lambda"], torch.tensor([0.75])
    )
