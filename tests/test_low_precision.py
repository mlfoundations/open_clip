"""Tests for static low-precision (bf16/fp16) conversion across model families and options."""
from copy import deepcopy

import pytest
import torch

import open_clip
from open_clip.audio.naflex_audio import mel_to_patches
from open_clip.layers import LayerNormFp32, RmsNormFp32
from open_clip.model import CLIP, convert_weights_to_lp
from open_clip.transformer import VisionTransformer


DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("norm_cls,fp32_cls", [
    (torch.nn.LayerNorm, LayerNormFp32),
    (torch.nn.RMSNorm, RmsNormFp32),
])
@pytest.mark.parametrize("affine", [False, True])
def test_convert_weights_to_lp_force_fp32_norms(dtype, norm_cls, fp32_cls, affine):
    class CustomNorm(norm_cls):
        pass

    norm = norm_cls(4, eps=1e-4, elementwise_affine=affine).eval()
    with torch.no_grad():
        for param in norm.parameters():
            param.fill_(1.0001234)  # must not round through fp16/bf16
    reference = deepcopy(norm)
    parameters = dict(norm.named_parameters())

    default = deepcopy(norm)
    convert_weights_to_lp(default, dtype=dtype)
    assert type(default) is norm_cls
    assert all(p.dtype == dtype for p in default.parameters())

    hook_outputs = []
    norm.register_forward_hook(lambda module, args, output: hook_outputs.append(output))
    model = torch.nn.ModuleDict(dict(norm=norm, alias=norm, custom=CustomNorm(4), proj=torch.nn.Linear(4, 4)))
    convert_weights_to_lp(model, dtype=dtype, force_fp32_norms=True)

    assert model["norm"] is model["alias"] is norm
    assert type(norm) is fp32_cls and not norm.training
    assert type(model["custom"]) is CustomNorm
    assert model["custom"].weight.dtype == model["proj"].weight.dtype == dtype
    assert norm.state_dict().keys() == reference.state_dict().keys()
    for name, param in norm.named_parameters():
        assert param is parameters[name] and param.dtype == torch.float32
        torch.testing.assert_close(param, reference.get_parameter(name), atol=0, rtol=0)

    x = torch.randn(2, 4, dtype=dtype, requires_grad=True)
    ref_x = x.detach().float().requires_grad_()
    out = norm(x)
    expected = reference(ref_x).to(dtype)
    assert out.dtype == dtype and hook_outputs[0] is out
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    out.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad.to(dtype), atol=0, rtol=0)
    for name, param in norm.named_parameters():
        torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("nonscalar", [False, True], ids=["scalar_scale", "1d_scale"])
def test_convert_weights_to_lp_keeps_fp32_norms_bn_and_logit_scales(dtype, nonscalar):
    """convert_weights_to_lp casts weights/params to dtype while preserving LayerNormFp32,
    RmsNormFp32, BatchNorm, and top-level logit_scale/logit_bias in fp32."""
    for device in DEVICES:
        model = CLIP(
            embed_dim=32,
            vision_cfg=dict(image_size=64, layers=[1, 1, 1, 1], width=16),
            text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
            init_logit_bias=-1.0,
            nonscalar_logit_scale=nonscalar,
            cast_dtype=dtype,
        ).to(device).eval()
        convert_weights_to_lp(model, dtype=dtype)

        assert model.visual.conv1.weight.dtype == dtype
        assert model.visual.bn1.weight.dtype == torch.float32
        assert model.visual.bn1.running_mean.dtype == torch.float32
        assert isinstance(model.ln_final, LayerNormFp32)
        assert model.ln_final.weight.dtype == torch.float32
        assert model.logit_scale.dtype == torch.float32
        assert model.logit_bias.dtype == torch.float32

        img = torch.randn(2, 3, 64, 64, device=device, dtype=dtype)
        txt = torch.randint(1, 50, (2, 8), device=device)
        with torch.no_grad():
            img_logits, txt_logits = model.get_logits(img, txt)
        assert torch.isfinite(img_logits.float()).all()
        assert torch.isfinite(txt_logits.float()).all()


@pytest.mark.parametrize("flag_kw", [
    pytest.param(dict(ls_init_value=0.1), id="layer_scale"),
    pytest.param(dict(block_type="custom", scaled_cosine_attn=True), id="scaled_cosine_attn"),
    pytest.param(dict(block_type="custom", scale_heads=True), id="scale_heads"),
])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_vit_optional_params_low_precision(flag_kw, dtype):
    """Standalone VisionTransformer params (LayerScale.gamma, Attention.logit_scale/head_scale)
    work under static bf16/fp16 conversion on CPU and CUDA."""
    for device in DEVICES:
        visual = VisionTransformer(
            image_size=64, patch_size=32, width=32, layers=2, heads=2, mlp_ratio=2.0,
            norm_layer=LayerNormFp32, **flag_kw,
        ).to(device).eval()
        convert_weights_to_lp(visual, dtype=dtype)
        x = torch.randn(2, 3, 64, 64, device=device, dtype=dtype)
        with torch.no_grad():
            out = visual(x)
        assert out.dtype == dtype
        assert torch.isfinite(out.float()).all()


@pytest.mark.parametrize("model_type", ["roberta", "mt5", "modernbert"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_hf_text_encoder_low_precision(model_type, dtype):
    """HFTextEncoder (encoder-only, encoder-decoder, and RoPE-based) converts cleanly under
    convert_weights_to_lp while keeping RoPE inv_freq buffers in fp32 without round-trip."""
    transformers = pytest.importorskip("transformers")
    from open_clip.hf_model import HFTextEncoder

    cfgs = {
        "roberta": dict(
            vocab_size=128, hidden_size=32, num_hidden_layers=2,
            num_attention_heads=2, intermediate_size=64, max_position_embeddings=32,
        ),
        "mt5": dict(
            vocab_size=128, d_model=32, d_ff=64, d_kv=8, num_layers=1, num_heads=4,
        ),
        "modernbert": dict(
            vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, max_position_embeddings=32, global_attn_every_n_layers=2,
            global_rope_theta=160000.0, pad_token_id=0, bos_token_id=1, eos_token_id=2,
            cls_token_id=1, sep_token_id=2,
        ),
    }
    cfg = transformers.AutoConfig.for_model(model_type, **cfgs[model_type])
    for device in DEVICES:
        text = HFTextEncoder(
            model_type, output_dim=32, config=cfg,
            pooler_type="mean_pooler", proj_type="mlp", pretrained=False,
        ).to(device).eval()
        orig_inv_freqs = {
            name: buf.detach().clone()
            for name, buf in text.named_buffers()
            if name.endswith("inv_freq")
        }
        convert_weights_to_lp(text, dtype=dtype)
        for name, orig in orig_inv_freqs.items():
            got = dict(text.named_buffers())[name]
            assert got.dtype == torch.float32
            assert torch.equal(got, orig)
        if model_type == "modernbert":
            assert orig_inv_freqs, "expected modernbert rotary inv_freq buffers"
        tokens = torch.randint(3, 60, (2, 12), device=device)
        with torch.no_grad():
            out = text(tokens)
        assert out.dtype == dtype
        assert torch.isfinite(out.float()).all()
        assert all(p.dtype == dtype for p in text.parameters())


@pytest.mark.parametrize("load_dtype,expected", [
    (None, torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
])
def test_hf_text_encoder_from_pretrained_honors_target_dtype(tmp_path, load_dtype, expected):
    """HFTextEncoder(pretrained=True) loads fp16 HF checkpoints directly in the requested target dtype
    (fp32 for default/amp, half precision directly for bf16/fp16/pure_* without inflating to fp32)."""
    transformers = pytest.importorskip("transformers")
    from open_clip.hf_model import HFTextEncoder

    cfg = transformers.AutoConfig.for_model(
        "modernbert", vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=32,
        global_attn_every_n_layers=2, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        cls_token_id=1, sep_token_id=2,
    )
    transformers.AutoModel.from_config(cfg).half().save_pretrained(tmp_path)

    text = HFTextEncoder(
        str(tmp_path), output_dim=16, pooler_type="mean_pooler", proj_type="linear",
        pretrained=True, dtype=load_dtype,
    ).eval()
    assert all(p.dtype == expected for p in text.parameters())
    assert all(b.dtype == torch.float32 for n, b in text.named_buffers() if n.endswith("inv_freq"))
    with torch.no_grad():
        out = text(torch.randint(3, 50, (2, 8)))
    assert out.dtype == expected and torch.isfinite(out.float()).all()


@pytest.mark.parametrize("model_name", ["naflexclap_test", "naflexclap_xxs"])
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_naflexclap_low_precision(model_name, precision):
    """NaFlexClap (timm NaFlexVit audio encoder + classic/modern text) runs under precision='bf16'/'fp16'."""
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    for device in DEVICES:
        model = open_clip.create_model(model_name, precision=precision, device=device).eval()
        d = mel_to_patches(
            torch.randn(40, 64),
            patch_freq=model.audio.cfg.patch_freq,
            patch_time=model.audio.cfg.patch_time,
        )
        audio = {
            "patches": d["patches"].unsqueeze(0).to(device=device, dtype=dtype),
            "patch_coord": d["patch_coord"].unsqueeze(0).to(device=device),
            "patch_valid": torch.ones(1, d["patches"].shape[0], dtype=torch.bool, device=device),
        }
        text = torch.randint(1, 50, (1, model.context_length), device=device)
        with torch.no_grad():
            audio_features, text_features, logit_scale = model(audio=audio, text=text)
        assert audio_features.dtype == text_features.dtype == dtype
        assert logit_scale.dtype == torch.float32
        assert torch.isfinite(audio_features.float()).all()
        assert torch.isfinite(text_features.float()).all()


@pytest.mark.parametrize("norm_type", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_naflexgenlip_low_precision_uses_fp32_norms(norm_type, precision):
    """NaFlexGenLip/NaFlexGenLap select LayerNormFp32/RmsNormFp32 via cast_dtype without converting
    weights in __init__, and create_model(..., precision='bf16'/'fp16') keeps norm scales fp32."""
    from open_clip.naflex_genlip_model import NaFlexGenLip
    from open_clip.naflex_genlap_model import NaFlexGenLap

    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    expected_norm = RmsNormFp32 if norm_type == "rmsnorm" else LayerNormFp32
    cfg = open_clip.get_model_config("naflexgenlip_test")
    genlip_cfg = dict(cfg["genlip_cfg"], norm_type=norm_type)

    # Direct constructor selects fp32-safe norms without casting weights (factory owns weight conversion).
    direct_lip = NaFlexGenLip(**{**cfg, "genlip_cfg": genlip_cfg}, cast_dtype=dtype)
    assert isinstance(direct_lip.trunk.ln_post, expected_norm)
    assert direct_lip.trunk.layers[0].self_attn.out_proj.weight.dtype == torch.float32
    lap_cfg = open_clip.get_model_config("naflexgenlap_test_2d")
    direct_lap = NaFlexGenLap(**{**lap_cfg, "genlap_cfg": dict(lap_cfg["genlap_cfg"], norm_type=norm_type)}, cast_dtype=dtype)
    assert isinstance(direct_lap.trunk.ln_post, expected_norm)
    assert direct_lap.trunk.layers[0].self_attn.out_proj.weight.dtype == torch.float32

    for device in DEVICES:
        model = open_clip.create_model(
            "naflexgenlip_test", precision=precision, device=device, genlip_cfg=genlip_cfg,
        ).eval()
        assert isinstance(model.trunk.ln_post, expected_norm)
        assert model.trunk.ln_post.weight.dtype == torch.float32
        assert model.trunk.layers[0].self_attn.out_proj.weight.dtype == dtype
        patches = torch.randn(1, 8, 16 * 16 * 3, device=device, dtype=dtype)
        coords = torch.tensor([[[i // 4, i % 4] for i in range(8)]], device=device)
        image = {
            "patches": patches,
            "patch_coord": coords,
            "patch_valid": torch.ones(1, 8, dtype=torch.bool, device=device),
        }
        text = torch.randint(1, 50, (1, 6), device=device)
        with torch.no_grad():
            out = model(image=image, text=text, text_valid=torch.ones(1, 6, dtype=torch.bool, device=device))
        assert out["logits"].dtype == dtype
        assert torch.isfinite(out["logits"].float()).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_convert_weights_to_lp_no_fp32_roundtrip(dtype):
    """fp32-kept norms (LayerNormFp32, RmsNormFp32, BatchNorm) and top-level logit_scale/logit_bias
    must not lose fp32 precision to an lp round-trip."""
    exact_val = 1.0001234  # rounds to 1.0 in both fp16 and bf16
    assert torch.tensor(exact_val, dtype=torch.float32).to(dtype).float().item() != exact_val

    class _Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = LayerNormFp32(4)
            self.rms = RmsNormFp32(4)
            self.bn = torch.nn.BatchNorm2d(2)
            self.proj = torch.nn.Linear(4, 4)
            self.logit_scale = torch.nn.Parameter(torch.tensor(exact_val))
            self.logit_bias = torch.nn.Parameter(torch.tensor([exact_val]))
            with torch.no_grad():
                self.ln.weight.fill_(exact_val)
                self.rms.weight.fill_(exact_val)
                self.bn.weight.fill_(exact_val)
                self.bn.running_mean.fill_(exact_val)

    m = _Dummy()
    convert_weights_to_lp(m, dtype=dtype)

    assert m.proj.weight.dtype == dtype
    for tensor in (
        m.ln.weight,
        m.rms.weight,
        m.bn.weight,
        m.bn.running_mean,
        m.logit_scale,
        m.logit_bias,
    ):
        assert tensor.dtype == torch.float32
        assert torch.equal(tensor.detach(), torch.full_like(tensor, exact_val))


@pytest.mark.parametrize("precision", ["bf16", "fp16", "pure_bf16", "pure_fp16"])
def test_clap_htsat_low_precision(precision):
    """CLAP-HTSAT keeps its LogMelFrontend buffers fp32 across bf16/fp16/pure_bf16/pure_fp16,
    avoiding fp16 log10 underflow on quiet/zero-padded audio."""
    dtype = torch.bfloat16 if "bf16" in precision else torch.float16
    for device in DEVICES:
        model = open_clip.create_model("CLAP-HTSAT-tiny", precision=precision, device=device).eval()
        frontend = model.audio.encoder.logmel_frontend
        assert frontend.window.dtype == torch.float32
        assert frontend.mel_fb.dtype == torch.float32
        # Include a quiet + zero-padded sample to catch fp16 log10(clamp(..., 1e-10)) underflow.
        waveform = torch.stack([
            torch.randn(48000, device=device) * 0.1,
            torch.cat([torch.randn(16000, device=device) * 1e-4, torch.zeros(32000, device=device)]),
        ])
        text = torch.randint(1, 50, (2, model.context_length), device=device)
        with torch.no_grad():
            audio_features, text_features, logit_scale = model(audio={"waveform": waveform}, text=text)
        assert audio_features.dtype == text_features.dtype == dtype
        if not precision.startswith("pure_"):
            assert logit_scale.dtype == torch.float32
        assert torch.isfinite(audio_features.float()).all()
        assert torch.isfinite(text_features.float()).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("nonscalar", [False, True], ids=["scalar_scale", "1d_scale"])
def test_convert_weights_to_lp_preserves_fp32_param_grads(dtype, nonscalar):
    """Converting a model after backward() keeps fp32-preserved param grads in fp32 so AdamW.step() succeeds."""
    from open_clip.loss import ClipLoss

    for device in DEVICES:
        model = CLIP(
            embed_dim=32,
            vision_cfg=dict(image_size=64, layers=[1, 1, 1, 1], width=16),
            text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
            init_logit_bias=-1.0,
            nonscalar_logit_scale=nonscalar,
            cast_dtype=dtype,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        img = torch.randn(2, 3, 64, 64, device=device)
        txt = torch.randint(1, 50, (2, 8), device=device)
        img_f, txt_f, ls, lb = model(img, txt)
        ClipLoss()(img_f, txt_f, ls, lb).backward()

        convert_weights_to_lp(model, dtype=dtype)
        assert model.logit_scale.dtype == model.logit_scale.grad.dtype == torch.float32
        assert model.logit_bias.dtype == model.logit_bias.grad.dtype == torch.float32
        assert model.ln_final.weight.dtype == model.ln_final.weight.grad.dtype == torch.float32
        assert model.visual.conv1.weight.dtype == model.visual.conv1.weight.grad.dtype == dtype
        opt.step()


@pytest.mark.parametrize("precision", ["bf16", "fp16", "pure_bf16", "pure_fp16"])
def test_factory_casts_before_device_transfer(precision):
    """_set_model_device_and_precision casts weights on CPU before moving to the target device."""
    from open_clip.factory import _set_model_device_and_precision

    expected_dtype = torch.bfloat16 if "bf16" in precision else torch.float16
    seen_device_transfer_dtypes = []

    class _Tracker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8)
            self.ln = LayerNormFp32(8)

        def to(self, *args, **kwargs):
            if kwargs.get("device") is not None:
                seen_device_transfer_dtypes.append((self.linear.weight.dtype, self.ln.weight.dtype))
            return super().to(*args, **kwargs)

    m = _Tracker()
    _set_model_device_and_precision(m, device=torch.device("cpu"), precision=precision)
    expected_ln = expected_dtype if precision.startswith("pure_") else torch.float32
    assert seen_device_transfer_dtypes == [(expected_dtype, expected_ln)]


@pytest.mark.parametrize("precision,expected_hint", [
    ("bf16", "amp_bf16"),
    ("fp16", "amp"),
])
def test_main_fsdp_rejects_static_mixed_precision(monkeypatch, precision, expected_hint):
    """--fsdp with static mixed bf16/fp16 fails fast with a clear message before model creation."""
    from open_clip_train import main as train_main

    def _fake_init_dist(args):
        args.distributed = True
        args.rank = 0
        args.local_rank = 0
        args.world_size = 2
        args.device = "cpu"
        return torch.device("cpu")

    monkeypatch.setattr(train_main, "init_distributed_device", _fake_init_dist)
    with pytest.raises(ValueError, match=expected_hint) as exc_info:
        train_main.main(["--fsdp", "--precision", precision, "--model", "ViT-B-32"])
    if precision == "bf16":
        assert "pure_bf16" in str(exc_info.value)
    else:
        assert "pure_fp16" not in str(exc_info.value)


@pytest.mark.parametrize("precision", ["amp", "pure_fp16", "amp_bf16", "pure_bf16", "fp32"])
def test_create_grad_scaler_selection(precision):
    """GradScaler is enabled only for precision='amp' (never pure_fp16); FSDP2 DTensor syncs found_inf natively."""
    from open_clip_train.main import _create_grad_scaler

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    scaler = _create_grad_scaler(precision, device)
    if precision == "amp":
        assert type(scaler) is torch.amp.GradScaler
    else:
        assert scaler is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_frozen_batch_norm_low_precision(dtype):
    """Frozen BN keeps fp32 stats but returns the input dtype, and keeps a timm BatchNormAct2d's activation."""
    from open_clip.layers import FrozenBatchNorm2dFp32
    from open_clip.utils import freeze_batch_norm_2d

    model = CLIP(
        embed_dim=32,
        vision_cfg=dict(image_size=64, layers=[1, 1, 1, 1], width=16),
        text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
        cast_dtype=dtype,
    ).eval()
    convert_weights_to_lp(model, dtype=dtype)
    with torch.no_grad():
        x = torch.randn(2, 3, 64, 64, dtype=dtype)
        expected = model.encode_image(x)
        model.lock_image_tower(unlocked_groups=0, freeze_bn_stats=True)
        assert isinstance(model.visual.bn1, FrozenBatchNorm2dFp32)
        assert model.visual.bn1.running_var.dtype == torch.float32
        out = model.encode_image(x)
    assert out.dtype == dtype
    torch.testing.assert_close(out.float(), expected.float(), atol=5e-2, rtol=5e-2)

    norm_act = pytest.importorskip("timm.layers").BatchNormAct2d(4).eval()
    frozen = freeze_batch_norm_2d(norm_act)
    assert frozen.act is norm_act.act
    x = torch.randn(2, 4, 3, 3)
    torch.testing.assert_close(frozen(x), norm_act(x), atol=1e-5, rtol=1e-5)
    assert frozen(x.to(dtype)).dtype == dtype
