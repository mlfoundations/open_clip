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


@pytest.mark.parametrize("avg_pool", [True, False], ids=["pooled", "unpooled"])
@torch.no_grad()
def test_whisper_encoder_padding_mask_matches_between_backends(monkeypatch, avg_pool):
    from open_clip.audio.whisper import HOP_LENGTH, MultiHeadAttention, WhisperEncoder

    encoder = WhisperEncoder(
        n_mels=80,
        n_ctx=3,
        n_state=8,
        n_head=4,
        n_layer=2,
        output_dim=4,
        avg_pool=avg_pool,
        add_audio_bos_eos_token=False,
    ).eval()
    rng = torch.Generator().manual_seed(0)
    audio = {"waveform": torch.randn(4, 6 * HOP_LENGTH, generator=rng)}
    padded = torch.tensor([
        [False, True, False],
        [True, False, False],
        [False, False, True],
        [False, True, False],
    ])

    monkeypatch.setattr(MultiHeadAttention, "use_sdpa", True)
    sdpa = encoder(audio, padding_mask=padded)["embedding"]
    monkeypatch.setattr(MultiHeadAttention, "use_sdpa", False)
    eager = encoder(audio, padding_mask=padded)["embedding"]

    assert sdpa.shape == (4, 1 if avg_pool else 3, 4)
    torch.testing.assert_close(sdpa, eager, rtol=0, atol=1e-5)


@pytest.mark.parametrize("use_sdpa", [True, False], ids=["sdpa", "eager"])
@pytest.mark.parametrize(
    ("dtype", "mask_dtype", "bias"),
    [
        (torch.float32, torch.float32, 0.0),
        (torch.bfloat16, torch.float16, 0.0),
        (torch.float16, torch.bfloat16, -1e5),
    ],
    ids=["fp32", "bf16", "fp16"],
)
def test_whisper_attention_rectangular_causal_mask(
    monkeypatch, use_sdpa, dtype, mask_dtype, bias
):
    from open_clip.audio.whisper import MultiHeadAttention

    monkeypatch.setattr(MultiHeadAttention, "use_sdpa", use_sdpa)
    attention = MultiHeadAttention(n_state=8, n_head=2)
    q = torch.zeros(1, 1, 8, dtype=dtype)
    v = torch.arange(24, dtype=dtype).reshape(1, 3, 8)
    k = torch.zeros_like(v)
    mask = torch.full((5, 5), float("-inf"), dtype=mask_dtype).triu(diagonal=1) + bias

    out, _ = attention.qkv_attention(q, k, v, mask)

    torch.testing.assert_close(out, v[:, :1], rtol=0, atol=0)


@pytest.mark.parametrize("use_sdpa", [True, False], ids=["sdpa", "eager"])
def test_whisper_attention_all_masked_row(monkeypatch, use_sdpa):
    from open_clip.audio.whisper import MultiHeadAttention

    monkeypatch.setattr(MultiHeadAttention, "use_sdpa", use_sdpa)
    attention = MultiHeadAttention(n_state=8, n_head=2)
    rng = torch.Generator().manual_seed(0)
    q, k, v = (
        torch.randn(1, 2, 8, generator=rng, requires_grad=True) for _ in range(3)
    )
    mask = torch.tensor([[float("-inf"), float("-inf")], [0.0, 0.0]])

    out, _ = attention.qkv_attention(q, k, v, mask)
    out.sum().backward()

    assert torch.count_nonzero(out[:, 0]) == 0
    assert all(torch.isfinite(tensor.grad).all() for tensor in (q, k, v))
