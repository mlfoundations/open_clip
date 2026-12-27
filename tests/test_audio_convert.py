import torch
import pytest

import open_clip
from open_clip.audio.convert import convert_hf_clap_state_dict
from open_clip.hf_model import HFTextEncoder


def test_convert_hf_clap_state_dict_maps_audio_qkv_and_projection():
    state_dict = {
        "logit_scale_a": torch.tensor(2.0),
        "audio_model.audio_encoder.layers.0.blocks.0.attention.self.query.weight": torch.ones(2, 3),
        "audio_model.audio_encoder.layers.0.blocks.0.attention.self.key.weight": torch.ones(2, 3) * 2,
        "audio_model.audio_encoder.layers.0.blocks.0.attention.self.value.weight": torch.ones(2, 3) * 3,
        "audio_model.audio_encoder.layers.0.blocks.0.attention.self.query.bias": torch.ones(2),
        "audio_model.audio_encoder.layers.0.blocks.0.attention.self.key.bias": torch.ones(2) * 2,
        "audio_model.audio_encoder.layers.0.blocks.0.attention.self.value.bias": torch.ones(2) * 3,
        "audio_model.audio_encoder.layers.0.blocks.0.layernorm_before.weight": torch.ones(3),
        "audio_model.audio_encoder.layers.0.blocks.0.attention.output.dense.weight": torch.ones(3, 3),
        "audio_model.audio_encoder.layers.0.downsample.reduction.weight": torch.ones(6, 12),
        "audio_model.audio_encoder.batch_norm.weight": torch.ones(64),
        "audio_projection.linear1.weight": torch.ones(4, 6),
        "audio_projection.linear2.bias": torch.ones(4),
    }

    converted = convert_hf_clap_state_dict(state_dict)

    assert torch.equal(converted["logit_scale"], torch.tensor(2.0))
    assert converted["audio.encoder.layers.0.blocks.0.attn.qkv.weight"].shape == (6, 3)
    assert torch.equal(
        converted["audio.encoder.layers.0.blocks.0.attn.qkv.bias"],
        torch.tensor([1.0, 1.0, 2.0, 2.0, 3.0, 3.0]),
    )
    assert "audio.encoder.layers.0.blocks.0.norm1.weight" in converted
    assert "audio.encoder.layers.0.blocks.0.attn.proj.weight" in converted
    assert "audio.encoder.layers.0.downsample.reduction.weight" in converted
    assert "audio.encoder.bn0.weight" in converted
    assert "audio.proj.0.weight" in converted
    assert "audio.proj.2.bias" in converted


def test_convert_hf_clap_state_dict_maps_text_tower_and_projection():
    state_dict = {
        "text_model.embeddings.word_embeddings.weight": torch.ones(8, 4),
        "text_model.embeddings.position_ids": torch.arange(4),
        "text_model.encoder.layer.0.attention.self.query.weight": torch.ones(4, 4),
        "text_projection.linear1.weight": torch.ones(3, 4),
        "text_projection.linear1.bias": torch.ones(3),
        "text_projection.linear2.weight": torch.ones(3, 3),
    }

    converted = convert_hf_clap_state_dict(state_dict)

    assert "text.transformer.embeddings.word_embeddings.weight" in converted
    assert "text.transformer.embeddings.position_ids" not in converted
    assert "text.transformer.encoder.layer.0.attention.self.query.weight" in converted
    assert "text.proj.0.weight" in converted
    assert "text.proj.0.bias" in converted
    assert "text.proj.2.weight" in converted


def test_hf_text_encoder_clap_mlp_projection_matches_transformers_clap_shape():
    transformers = pytest.importorskip("transformers")
    config = transformers.RobertaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=8,
    )

    encoder = HFTextEncoder(
        "unused",
        output_dim=4,
        config=config,
        pooler_type="cls_pooler",
        proj_type="clap_mlp",
    )

    assert encoder.proj[0].weight.shape == (4, 8)
    assert encoder.proj[0].bias.shape == (4,)
    assert isinstance(encoder.proj[1], torch.nn.ReLU)
    assert encoder.proj[2].weight.shape == (4, 4)
    assert encoder.proj[2].bias.shape == (4,)


@pytest.mark.parametrize(
    "enable_fusion, model_name",
    [
        (False, "CLAP-HTSAT-tiny-Roberta-base"),
        (True, "CLAP-HTSAT-tiny-Roberta-base-fused"),
    ],
)
def test_random_transformers_clap_state_dict_loads_into_native(enable_fusion, model_name):
    transformers = pytest.importorskip("transformers")

    hf_model = transformers.ClapModel(transformers.ClapConfig(audio_config={"enable_fusion": enable_fusion}))
    converted = convert_hf_clap_state_dict(hf_model.state_dict())
    native = open_clip.create_model(
        model_name,
        pretrained=None,
        load_weights=False,
        pretrained_text=False,
    )
    incompatible = native.load_state_dict(converted, strict=False)

    assert not incompatible.unexpected_keys
    assert set(incompatible.missing_keys) == {
        "audio.encoder.layers.0.blocks.1.attn_mask",
        "audio.encoder.layers.1.blocks.1.attn_mask",
        "audio.encoder.layers.2.blocks.1.attn_mask",
        "audio.encoder.layers.2.blocks.3.attn_mask",
        "audio.encoder.layers.2.blocks.5.attn_mask",
        "audio.encoder.tscam_conv.weight",
        "audio.encoder.tscam_conv.bias",
        "audio.encoder.head.weight",
        "audio.encoder.head.bias",
    }


@pytest.mark.parametrize("fusion_type", ["iaff_2d", "daf_2d", "aff_1d", "channel_map", "None"])
def test_htsat_rejects_unsupported_fusion_type(fusion_type):
    from open_clip.audio.config import CLIPAudioCfg
    from open_clip.audio.htsat import HTSATEncoder, PatchEmbed

    with pytest.raises(ValueError, match="aff_2d"):
        PatchEmbed(enable_fusion=True, fusion_type=fusion_type)
    with pytest.raises(ValueError, match="aff_2d"):
        HTSATEncoder(config=CLIPAudioCfg(), enable_fusion=True, fusion_type=fusion_type)


def test_htsat_loads_legacy_torchlibrosa_checkpoint_strict(tmp_path):
    """HTSATEncoder's load_state_dict pre-hook drops legacy frozen torchlibrosa frontend keys under strict=True."""
    model = open_clip.create_model("CLAP-HTSAT-tiny", pretrained=None, load_weights=False).eval()
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    sd["audio.encoder.spectrogram_extractor.stft.conv_real.weight"] = torch.zeros(513, 1, 1024)
    sd["audio.encoder.spectrogram_extractor.stft.conv_imag.weight"] = torch.zeros(513, 1, 1024)
    sd["audio.encoder.logmel_extractor.melW"] = torch.zeros(513, 64)

    incompatible = model.load_state_dict(dict(sd), strict=True)
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys

    ckpt_path = tmp_path / "legacy_htsat.pt"
    torch.save(sd, ckpt_path)
    incompatible2 = open_clip.load_checkpoint(model, str(ckpt_path), strict=True)
    assert not incompatible2.missing_keys
    assert not incompatible2.unexpected_keys


def test_spec_augmentation_masking_and_eval_noop():
    from open_clip.audio.dsp import SpecAugmentation

    aug = SpecAugmentation(time_drop_width=16, time_stripes_num=2, freq_drop_width=8, freq_stripes_num=2)
    x = torch.ones(2, 1, 32, 16)

    aug.eval()
    assert torch.equal(aug(x), x)

    aug.train()
    torch.manual_seed(0)
    y = aug(x)
    assert torch.equal(x, torch.ones_like(x))  # does not mutate caller tensor
    assert y.shape == x.shape
    assert (y == 0).any() and (y == 1).any()

    # Short spectrograms smaller than drop_width must not fail; low-precision inputs keep their dtype.
    short = torch.ones(1, 1, 4, 4, dtype=torch.bfloat16)
    short_out = aug(short)
    assert short_out.shape == short.shape and short_out.dtype == torch.bfloat16

    # LogMelFrontend top_db floor works without .item() host sync.
    from open_clip.audio.dsp import LogMelFrontend
    fe = LogMelFrontend(sample_rate=16000, n_fft=256, hop_length=128, n_mels=16, top_db=80.0)
    wav = torch.randn(1, 1600) * 0.1
    spec = fe(wav)
    assert spec.min().item() >= spec.max().item() - 80.0 - 1e-4


def test_logmel_frontend_top_db_is_per_sample_and_validated():
    from open_clip.audio.dsp import LogMelFrontend, resample

    with pytest.raises(ValueError, match="top_db"):
        LogMelFrontend(sample_rate=16000, n_fft=256, hop_length=128, n_mels=16, top_db=-1.0)

    torch.manual_seed(0)
    fe = LogMelFrontend(sample_rate=16000, n_fft=256, hop_length=128, n_mels=16, top_db=80.0)
    loud = torch.randn(1, 3200)
    quiet = torch.randn(1, 3200) * 1e-4
    solo_loud = fe(loud)
    solo_quiet = fe(quiet)
    batched = fe(torch.cat([loud, quiet], dim=0))

    torch.testing.assert_close(batched[0], solo_loud[0])
    torch.testing.assert_close(batched[1], solo_quiet[0])

    for shape in ((0,), (1, 0), (2, 0)):
        empty = torch.zeros(shape, dtype=torch.float32)
        out = resample(empty, 16000, 48000)
        assert out.shape == shape
        assert out.dtype == empty.dtype


def test_logmel_frontend_reference_and_buffer_lifecycle():
    """Unconditional CI check against golden librosa/torchlibrosa values, plus buffer lifecycle and edge cases."""
    import math
    from open_clip.audio.dsp import LogMelFrontend, _hann_window, mel_filterbank_slaney

    sr, n_fft, hop, n_mels, fmin, fmax = 48000, 1024, 480, 64, 50.0, 14000.0
    fb = mel_filterbank_slaney(n_fft, fmin, fmax, n_mels, sr)
    assert fb.shape == (513, 64)
    torch.testing.assert_close(fb.sum(), torch.tensor(1.364433), atol=1e-5, rtol=0)
    torch.testing.assert_close(fb.norm(), torch.tensor(0.093207), atol=1e-5, rtol=0)
    # Sampled peak bins across linear (<1 kHz) and log (>=1 kHz) Slaney regions (librosa.filters.mel reference)
    for row, col, expected in (
        (2, 0, 0.0150118),
        (9, 6, 0.0164583),
        (19, 15, 0.0105859),
        (50, 32, 0.0068085),
        (283, 63, 0.0013133),
    ):
        torch.testing.assert_close(fb[row, col], torch.tensor(expected), atol=1e-6, rtol=0)

    # Odd n_fft: final rfftfreq bin sits below Nyquist, so the top mel bin weight is non-zero (matches librosa).
    odd_fb = mel_filterbank_slaney(511, 50.0, 24000.0, 64, sr)
    assert odd_fb.shape == (256, 64)
    torch.testing.assert_close(odd_fb.sum(), torch.tensor(0.6824585), atol=1e-5, rtol=0)
    torch.testing.assert_close(odd_fb[-1, 63], torch.tensor(2.1916645e-05), atol=1e-7, rtol=0)

    t = torch.arange(4800, dtype=torch.float32) / sr
    wavs = torch.stack([
        0.2 * torch.sin(2 * math.pi * 440.0 * t) + 0.1 * torch.cos(2 * math.pi * 3500.0 * t),
        torch.cat([1e-4 * torch.sin(2 * math.pi * 1000.0 * t[:1600]), torch.zeros(3200)]),
    ])
    frontend = LogMelFrontend(
        sample_rate=sr, n_fft=n_fft, hop_length=hop, win_length=n_fft,
        n_mels=n_mels, f_min=fmin, f_max=fmax,
    )
    out = frontend(wavs)
    assert out.shape == (2, 1, 11, 64) and out.dtype == torch.float32
    torch.testing.assert_close(out[0, 0, 5, [5, 6, 14, 39]], torch.tensor([8.47995, 16.30908, -49.70747, 6.36382]), atol=1e-3, rtol=0)
    torch.testing.assert_close(out[1, 0, 1, [17, 16, 15, 30]], torch.tensor([-50.70902, -51.17132, -63.13342, -100.0]), atol=1e-3, rtol=0)
    torch.testing.assert_close(out[0].mean(), torch.tensor(-55.22779), atol=1e-2, rtol=0)
    torch.testing.assert_close(out[1, 0, 9], torch.full((64,), -100.0), atol=1e-4, rtol=0)

    # Active autocast must be disabled inside LogMelFrontend using the waveform's own device type.
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(frontend(wavs), out, atol=0, rtol=0)

    # Cold cache under bf16 default dtype must still construct fp32 Hann window & filterbank.
    prev_dtype = torch.get_default_dtype()
    _hann_window.cache_clear()
    mel_filterbank_slaney.cache_clear()
    try:
        torch.set_default_dtype(torch.bfloat16)
        bf16_default_fe = LogMelFrontend(
            sample_rate=sr, n_fft=n_fft, hop_length=hop, win_length=n_fft,
            n_mels=n_mels, f_min=fmin, f_max=fmax,
        )
    finally:
        torch.set_default_dtype(prev_dtype)
    assert bf16_default_fe.window.dtype == torch.float32
    assert bf16_default_fe.mel_fb.dtype == torch.float32
    torch.testing.assert_close(bf16_default_fe(wavs), out, atol=0, rtol=0)

    # meta -> to_empty() must rebuild buffers rather than leaving uninitialized fp32 memory (even on cold cache).
    _hann_window.cache_clear()
    mel_filterbank_slaney.cache_clear()
    with torch.device("meta"):
        meta_fe = LogMelFrontend(
            sample_rate=sr, n_fft=n_fft, hop_length=hop, win_length=n_fft,
            n_mels=n_mels, f_min=fmin, f_max=fmax,
        )
    assert meta_fe.window.is_meta and meta_fe.mel_fb.is_meta
    meta_fe.to_empty(device="cpu")
    assert not meta_fe.window.is_meta and not meta_fe.mel_fb.is_meta
    torch.testing.assert_close(meta_fe(wavs), out, atol=0, rtol=0)

    # Buffers must not alias the lru_cache tensors (mutating one instance cannot corrupt others).
    other = LogMelFrontend(
        sample_rate=sr, n_fft=n_fft, hop_length=hop, win_length=n_fft,
        n_mels=n_mels, f_min=fmin, f_max=fmax,
    )
    frontend.window.zero_()
    frontend.mel_fb.zero_()
    torch.testing.assert_close(other(wavs), out, atol=0, rtol=0)


def test_logmel_frontend_disables_autocast_for_input_device_type(monkeypatch):
    """LogMelFrontend must disable autocast for waveform.device.type (not remap e.g. 'mps' to 'cpu')."""
    from open_clip.audio.dsp import LogMelFrontend

    seen = []
    real_autocast = torch.amp.autocast

    def _recording_autocast(*, device_type, enabled=True, **kwargs):
        seen.append((device_type, enabled))
        return real_autocast(device_type=device_type, enabled=enabled, **kwargs)

    monkeypatch.setattr(torch.amp, "autocast", _recording_autocast)
    frontend = LogMelFrontend(sample_rate=16000, n_fft=256, hop_length=128, n_mels=16)
    frontend(torch.randn(1, 1024))
    assert seen == [("cpu", False)]

    # Verify MPS autocast context is accepted directly (no MPS->CPU workaround needed on PyTorch >=2.6).
    with torch.amp.autocast(device_type="mps", enabled=False):
        assert not torch.is_autocast_enabled("mps")


def test_logmel_frontend_parity_with_torchlibrosa():
    """Verify pure-torch Slaney mel_filterbank and LogMelFrontend match librosa/torchlibrosa (incl. after lp casts)."""
    pytest.importorskip("torchlibrosa")
    librosa = pytest.importorskip("librosa")
    from torchlibrosa.stft import LogmelFilterBank, Spectrogram
    from open_clip.audio.dsp import LogMelFrontend, mel_filterbank_slaney

    sr, n_fft, hop, n_mels, fmin, fmax = 48000, 1024, 480, 64, 50.0, 14000.0
    ref_fb = torch.from_numpy(librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax).T)
    got_fb = mel_filterbank_slaney(n_fft, fmin, fmax, n_mels, sr)
    torch.testing.assert_close(got_fb, ref_fb, atol=1e-6, rtol=0)

    # Odd n_fft parity against librosa and torchlibrosa.
    odd_ref_fb = torch.from_numpy(librosa.filters.mel(sr=sr, n_fft=511, n_mels=n_mels, fmin=fmin, fmax=24000.0).T)
    torch.testing.assert_close(mel_filterbank_slaney(511, fmin, 24000.0, n_mels, sr), odd_ref_fb, atol=1e-6, rtol=0)
    torch.manual_seed(0)
    odd_wav = torch.randn(1, 4800) * 0.1
    odd_ref = LogmelFilterBank(
        sr=sr, n_fft=511, n_mels=n_mels, fmin=fmin, fmax=24000.0,
        ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True,
    )(Spectrogram(
        n_fft=511, hop_length=256, win_length=511,
        window="hann", center=True, pad_mode="reflect", freeze_parameters=True,
    )(odd_wav))
    odd_fe = LogMelFrontend(
        sample_rate=sr, n_fft=511, hop_length=256, win_length=511,
        n_mels=n_mels, f_min=fmin, f_max=24000.0,
    )
    torch.testing.assert_close(odd_fe(odd_wav), odd_ref, atol=1e-3, rtol=0)

    spec_tl = Spectrogram(
        n_fft=n_fft, hop_length=hop, win_length=n_fft,
        window="hann", center=True, pad_mode="reflect", freeze_parameters=True,
    )
    mel_tl = LogmelFilterBank(
        sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax,
        ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True,
    )
    frontend = LogMelFrontend(
        sample_rate=sr, n_fft=n_fft, hop_length=hop, win_length=n_fft,
        n_mels=n_mels, f_min=fmin, f_max=fmax,
    )

    torch.manual_seed(0)
    wavs = torch.stack([
        torch.randn(48000) * 0.1,                                      # normal audio
        torch.randn(48000) * 1e-4,                                     # quiet audio
        torch.cat([torch.randn(16000) * 0.1, torch.zeros(32000)]),     # zero-padded tail
    ])
    ref = mel_tl(spec_tl(wavs))
    torch.testing.assert_close(frontend(wavs), ref, atol=1e-4, rtol=0)

    # _apply must rebuild buffers in fp32 so pure_bf16/pure_fp16 casts preserve exact parity.
    for dt in (torch.bfloat16, torch.float16):
        frontend.to(dtype=dt)
        assert frontend.window.dtype == torch.float32
        assert frontend.mel_fb.dtype == torch.float32
        torch.testing.assert_close(frontend(wavs), ref, atol=1e-4, rtol=0)
