import pickle

import pytest
import torch
import torch.nn.functional as F

from open_clip.audio import AudioAugmentationCfg, CLIPAudioCfg, audio_transform_v2
from open_clip.audio.transform import _get_mel, get_audio_frame_count, make_audio_preprocess



def _cfg():
    return CLIPAudioCfg(
        sample_rate=8,
        clip_samples=8,
        window_size=4,
        hop_size=2,
        mel_bins=3,
        fmin=0,
        fmax=4,
    )


def _waveform(values):
    return torch.tensor(values, dtype=torch.float32).unsqueeze(0)


def test_audio_preprocess_truncates_deterministically():
    preprocess = make_audio_preprocess(_cfg(), data_trunc="trunc")
    out = preprocess((_waveform(range(12)), 8))

    assert out["longer"] is True
    assert torch.equal(out["waveform"], torch.arange(8, dtype=torch.float32))
    assert "mel_fusion" not in out


@pytest.mark.parametrize("mode", ["trunc", "rand_trunc", "fusion"])
def test_truncated_audio_does_not_keep_full_recording(mode):
    preprocess = make_audio_preprocess(_cfg(), data_trunc=mode)
    clip = preprocess((_waveform(range(128)), 8))["waveform"]

    assert clip.numel() == 8
    assert clip.untyped_storage().nbytes() == clip.numel() * clip.element_size()


def test_audio_preprocess_is_picklable():
    preprocess = make_audio_preprocess(_cfg(), data_trunc="trunc")
    restored = pickle.loads(pickle.dumps(preprocess))

    out = restored((_waveform(range(12)), 8))

    assert out["longer"] is True
    assert torch.equal(out["waveform"], torch.arange(8, dtype=torch.float32))


def test_audio_preprocess_random_truncation_uses_sampled_offset(monkeypatch):
    monkeypatch.setattr("open_clip.audio.transform.random.randint", lambda start, end: 2)
    preprocess = make_audio_preprocess(_cfg(), data_trunc="rand_trunc")
    out = preprocess((_waveform(range(12)), 8))

    assert out["longer"] is True
    assert torch.equal(out["waveform"], torch.arange(2, 10, dtype=torch.float32))


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("pad", [1, 2, 3, 0, 0, 0, 0, 0]),
        ("repeat", [1, 2, 3, 1, 2, 3, 1, 2]),
        ("repeatpad", [1, 2, 3, 1, 2, 3, 0, 0]),
    ],
)
def test_audio_preprocess_fill_modes(mode, expected):
    preprocess = make_audio_preprocess(_cfg(), data_fill=mode)
    out = preprocess((_waveform([1, 2, 3]), 8))

    assert out["longer"] is False
    assert torch.equal(out["waveform"], torch.tensor(expected, dtype=torch.float32))


def test_audio_preprocess_fusion_shape_for_long_audio():
    cfg = _cfg()
    preprocess = make_audio_preprocess(cfg, data_trunc="fusion")
    out = preprocess((_waveform(range(16)), 8))

    assert out["longer"] is True
    assert out["waveform"].shape == (8,)
    assert out["mel_fusion"].shape == (4, get_audio_frame_count(cfg), cfg.mel_bins)


def test_audio_preprocess_fusion_global_view_is_whole_clip():
    cfg = _cfg()
    preprocess = make_audio_preprocess(cfg, data_trunc="fusion")
    waveform = _waveform(range(40))
    out = preprocess((waveform, 8))

    mel = _get_mel(waveform[0], preprocess.cfg)
    expected = F.interpolate(mel[None, None], size=out["mel_fusion"].shape[1:], mode="bilinear", align_corners=False)
    torch.testing.assert_close(out["mel_fusion"][0], expected[0, 0])


def test_audio_transform_eval_uses_fixed_truncation_policy():
    cfg = _cfg()
    transform = audio_transform_v2(
        cfg,
        is_train=False,
        audio_aug_cfg=AudioAugmentationCfg(data_trunc="rand_trunc", data_fill="repeat"),
    )
    out = transform((_waveform(range(12)), 8))

    assert torch.equal(out["waveform"], torch.arange(8, dtype=torch.float32))


def test_audio_transform_eval_respects_fill_policy():
    cfg = _cfg()
    transform = audio_transform_v2(
        cfg,
        is_train=False,
        audio_aug_cfg=AudioAugmentationCfg(data_fill="repeatpad"),
    )
    out = transform((_waveform([1, 2, 3]), 8))

    assert torch.equal(out["waveform"], torch.tensor([1, 2, 3, 1, 2, 3, 0, 0], dtype=torch.float32))


@pytest.mark.parametrize("mode", ["pad", "repeat", "repeatpad"])
def test_audio_preprocess_empty_waveform_fill_modes(mode):
    cfg = _cfg()
    preprocess = make_audio_preprocess(cfg, data_fill=mode)
    out = preprocess((torch.zeros((1, 0), dtype=torch.float32), cfg.sample_rate))

    assert out["longer"] is False
    assert torch.equal(out["waveform"], torch.zeros(cfg.clip_samples, dtype=torch.float32))


def test_audio_preprocess_empty_waveform_with_resampling():
    cfg = _cfg()
    preprocess = make_audio_preprocess(cfg, data_fill="repeatpad")
    out = preprocess((torch.zeros((1, 0), dtype=torch.float32), cfg.sample_rate * 2))

    assert out["longer"] is False
    assert torch.equal(out["waveform"], torch.zeros(cfg.clip_samples, dtype=torch.float32))
