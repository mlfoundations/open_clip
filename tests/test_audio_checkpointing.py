import pytest
import torch


def test_whisper_encoder_uses_gradient_checkpointing(monkeypatch):
    from open_clip.audio import whisper
    from open_clip.audio.whisper import WhisperEncoder

    def fake_log_mel_spectrogram(audio, n_mels=80, padding=0, device=None):
        return torch.randn(audio.shape[0], n_mels, 6, device=device or audio.device)

    checkpoint_calls = []
    real_checkpoint = whisper.checkpoint.checkpoint

    def wrapped_checkpoint(function, *args, **kwargs):
        checkpoint_calls.append(function)
        return real_checkpoint(function, *args, **kwargs)

    monkeypatch.setattr(whisper, "log_mel_spectrogram", fake_log_mel_spectrogram)
    monkeypatch.setattr(whisper.checkpoint, "checkpoint", wrapped_checkpoint)

    model = WhisperEncoder(
        n_mels=80,
        n_ctx=3,
        n_state=8,
        n_head=2,
        n_layer=1,
        output_dim=4,
        avg_pool=False,
        add_audio_bos_eos_token=False,
    )
    model.train()
    model.set_grad_checkpointing(True)

    out = model({"waveform": torch.randn(2, 32)})["embedding"]
    out.sum().backward()

    assert out.shape == (2, 3, 4)
    assert len(checkpoint_calls) == 1


def test_htsat_basic_layer_checkpointing_handles_tuple_output():
    from open_clip.audio.htsat import BasicLayer

    layer = BasicLayer(
        dim=4,
        input_resolution=(2, 2),
        depth=2,
        num_heads=1,
        window_size=2,
        use_checkpoint=True,
    )
    layer.train()

    x = torch.randn(2, 4, 4, requires_grad=True)
    out, attn = layer(x)
    out.sum().backward()

    assert out.shape == (2, 4, 4)
    assert attn is not None
    assert x.grad is not None


@pytest.mark.parametrize("use_sdpa", [True, False], ids=["sdpa", "eager"])
def test_whisper_attention_padding_mask(monkeypatch, use_sdpa):
    from open_clip.audio.whisper import MultiHeadAttention

    monkeypatch.setattr(MultiHeadAttention, "use_sdpa", use_sdpa)
    attention = MultiHeadAttention(n_state=8, n_head=4)
    rng = torch.Generator().manual_seed(0)
    q, k, v = torch.randn(3, 4, 3, 8, generator=rng)
    padded = torch.tensor([
        [False, True, False],
        [True, False, False],
        [False, False, True],
        [False, True, False],
    ])
    mask = torch.zeros(4, 4, 1, 3).masked_fill(padded[:, None, None, :], float("-inf"))

    out, _ = attention.qkv_attention(q, k, v, mask)
    masked_change = padded[..., None] * 7.0
    out_padded, _ = attention.qkv_attention(
        q, k + masked_change, v + masked_change, mask
    )
    torch.testing.assert_close(out_padded[~padded], out[~padded], rtol=0, atol=0)

    future_values = v.clone()
    future_values[0, 2] += 7.0
    out_future, _ = attention.qkv_attention(q, k, future_values, mask)
    assert not torch.allclose(out_future[0, 0], out[0, 0])


def test_whisper_log_mel_dynamic_range_is_per_sample():
    """The log-mel floor must come from each waveform, not from the loudest one in the batch."""
    from open_clip.audio.whisper import log_mel_spectrogram

    torch.manual_seed(0)
    loud = torch.randn(1, 16000)
    quiet = torch.randn(1, 16000) * 1e-4
    batched = log_mel_spectrogram(torch.cat([loud, quiet], dim=0))

    torch.testing.assert_close(batched[0], log_mel_spectrogram(loud)[0])
    torch.testing.assert_close(batched[1], log_mel_spectrogram(quiet)[0])
    # unbatched input keeps the same values as a single-row batch
    torch.testing.assert_close(log_mel_spectrogram(quiet[0]), log_mel_spectrogram(quiet)[0])
