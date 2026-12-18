from types import SimpleNamespace

import pytest
import torch

from open_clip import loss as loss_module


def test_all_gather_with_grad_uses_functional_collective(monkeypatch):
    calls = []

    def fake_gather(tensor, gather_dim, group):
        calls.append((tensor, gather_dim, group))
        return torch.cat([tensor, tensor + 1], dim=0)

    monkeypatch.setattr(
        loss_module,
        "dist_fcol",
        SimpleNamespace(all_gather_single=fake_gather),
    )

    x = torch.randn(2, 3).t()
    out = loss_module._all_gather_with_grad(x)

    assert out.shape == (6, 2)
    assert calls[0][0].is_contiguous()
    assert calls[0][1] == 0


@pytest.mark.parametrize("old,new", [("reduce", "gather"), ("shift", "bidir")])
def test_siglip_deprecated_exchange(old, new):
    with pytest.warns(FutureWarning, match=f"deprecated.*{new}"):
        loss = loss_module.SigLipLoss(dist_impl=old)
    assert loss.dist_impl == new


def test_siglip_permute_requires_public_collectives(monkeypatch):
    monkeypatch.setattr(loss_module, "dist_fcol", None)
    with pytest.raises(RuntimeError, match="2.16"):
        loss_module.SigLipLoss(dist_impl="permute")


@pytest.mark.parametrize("impl", ["gather", "permute", "a2a"])
def test_siglip_scores_each_block_once(monkeypatch, impl):
    # Simulate rank 0 of 4. Each text block is filled with its source rank.
    blocks = [torch.full((2, 3), float(rank)) for rank in range(4)]
    calls = []

    def score(image, text, scale, bias, negative_only=False):
        rank = int(text[0, 0])
        torch.testing.assert_close(text, blocks[rank])
        calls.append((rank, negative_only))
        return torch.tensor(0.)

    def gather(x):
        assert not calls, "Start the gather before scoring the local block"
        return torch.cat(blocks)

    def permute(x, destinations, group):
        assert destinations == [1, 2, 3, 0]
        assert x.shape == (6,)
        return (x - 1) % 4

    def all_to_all(x, output_splits, input_splits, group):
        if len(x) == 4:
            assert input_splits == output_splits == [0, 2, 0, 2]
            return torch.cat((blocks[1], blocks[3]))
        # Forward the block from the left to the right for the final hop.
        assert input_splits == [0, 2, 0, 0] and output_splits == [0, 0, 0, 2]
        torch.testing.assert_close(x, blocks[3])
        return blocks[2]

    monkeypatch.setattr(loss_module, "_all_gather_with_grad", gather)
    monkeypatch.setattr(loss_module, "dist_fcol", SimpleNamespace(permute_tensor=permute, all_to_all_single=all_to_all))
    loss = loss_module.SigLipLoss(rank=0, world_size=4, dist_impl=impl)
    monkeypatch.setattr(loss, "_loss", score)
    loss(blocks[0], blocks[0], torch.tensor(1.), None)
    assert sorted(calls) == [(0, False), (1, True), (2, True), (3, True)]


def test_all_gather_with_grad_falls_back_to_distributed_nn(monkeypatch):
    import torch.distributed.nn

    monkeypatch.setattr(loss_module, "_legacy_gather", None)
    monkeypatch.setattr(loss_module, "dist_fcol", None)
    monkeypatch.setattr(
        torch.distributed.nn,
        "all_gather",
        lambda tensor: (tensor, tensor + 1),
    )

    x = torch.randn(2, 3)
    out = loss_module._all_gather_with_grad(x)

    assert torch.equal(out, torch.cat([x, x + 1], dim=0))


def test_contrastive_loss_compute_dtype_default_preserves_model_dtype():
    """Default model mode leaves native CE dtype untouched; float32 upcasts logits before CE."""
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(2, 16, 8, generator=generator)
    image, text = torch.nn.functional.normalize(features, dim=-1).bfloat16()
    scale = torch.tensor(20.0)

    model_loss_fn = loss_module.ClipLoss()
    fp32_loss_fn = loss_module.ClipLoss(contrastive_loss_compute_dtype="float32")
    assert model_loss_fn.contrastive_loss_compute_dtype is None
    assert fp32_loss_fn.contrastive_loss_compute_dtype is torch.float32

    logits_i, logits_t = model_loss_fn.get_logits(image, text, scale)
    labels = torch.arange(image.shape[0])
    expected_model = (
        torch.nn.functional.cross_entropy(logits_i, labels)
        + torch.nn.functional.cross_entropy(logits_t, labels)
    ) / 2
    expected_fp32 = (
        torch.nn.functional.cross_entropy(logits_i.float(), labels)
        + torch.nn.functional.cross_entropy(logits_t.float(), labels)
    ) / 2

    actual_model = model_loss_fn(image, text, scale)
    actual_fp32 = fp32_loss_fn(image, text, scale)
    assert actual_model.dtype == torch.bfloat16
    assert actual_fp32.dtype == torch.float32
    torch.testing.assert_close(actual_model, expected_model, rtol=0, atol=0)
    torch.testing.assert_close(actual_fp32, expected_fp32, rtol=0, atol=0)


def test_contrastive_loss_compute_dtype_leaves_distillation_unchanged():
    generator = torch.Generator().manual_seed(7)
    image, text, teacher_image, teacher_text = torch.randn(4, 16, 8, generator=generator).bfloat16()
    scale = torch.tensor(1.0)
    inputs = (image, text, scale, teacher_image, teacher_text, scale)
    _, expected = loss_module.DistillClipLoss()(*inputs)
    contrastive, distill = loss_module.DistillClipLoss(contrastive_loss_compute_dtype="float32")(*inputs)

    assert contrastive.dtype == torch.float32
    assert distill.dtype == torch.bfloat16
    torch.testing.assert_close(distill, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["clip", "distill", "coca"])
def test_contrastive_loss_compute_dtype_float32_prevents_fp16_overflow(kind):
    """Explicit float32 compute mode avoids fp16 CE overflow at large batch sizes."""
    generator = torch.Generator().manual_seed(123)
    features = torch.randn(2, 1024, 16, generator=generator)
    image, text = torch.nn.functional.normalize(features, dim=-1).half()
    scale = torch.tensor(100.0)
    reference = loss_module.ClipLoss()(image.float(), text.float(), scale)

    if kind == "clip":
        loss = loss_module.ClipLoss(contrastive_loss_compute_dtype="float32")(image, text, scale)
    elif kind == "distill":
        loss, _ = loss_module.DistillClipLoss(contrastive_loss_compute_dtype="float32")(
            image, text, scale, image, text, scale
        )
    else:
        loss_fn = loss_module.CoCaLoss(
            caption_loss_weight=1.0,
            clip_loss_weight=1.0,
            pad_id=None,
            compute_dtype="model",
            contrastive_loss_compute_dtype="float32",
        )
        assert loss_fn.compute_dtype is None
        assert loss_fn.contrastive_loss_compute_dtype is torch.float32
        loss, _ = loss_fn(
            image,
            text,
            logit_scale=scale,
            caption_loss_ce=torch.tensor(0.0),
        )

    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, reference, rtol=1e-3, atol=0)


def test_contrastive_loss_compute_dtype_rejects_invalid():
    with pytest.raises(ValueError, match="contrastive loss compute dtype"):
        loss_module.ClipLoss(contrastive_loss_compute_dtype="float16")


def test_distill_clip_loss_with_logit_bias():
    loss_fn = loss_module.DistillClipLoss()
    kwargs = {
        "image_features": torch.randn(4, 8),
        "text_features": torch.randn(4, 8),
        "logit_scale": torch.tensor(1.0),
        "logit_bias": torch.tensor(0.5),
        "dist_image_features": torch.randn(4, 8),
        "dist_text_features": torch.randn(4, 8),
        "dist_logit_scale": torch.tensor(1.0),
        "dist_logit_bias": torch.tensor(0.2),
    }
    losses = loss_fn(**kwargs, output_dict=True)
    assert "contrastive_loss" in losses
    assert "distill_loss" in losses
    assert not torch.isnan(losses["contrastive_loss"])
    assert not torch.isnan(losses["distill_loss"])


def test_clip_loss_distributed_matches_full_batch(monkeypatch):
    # Keep both ranks in one graph so gradients from remote queries can be checked.
    image, text = [torch.randn(6, 8, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    scale = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    inputs = image, text, scale
    reference = loss_module.ClipLoss()(*inputs)
    gathered = iter([image, text] * 2)
    monkeypatch.setattr(loss_module, "_all_gather_with_grad", lambda x: next(gathered))
    losses = [
        loss_module.ClipLoss(rank=rank, world_size=2)(img, txt, scale)
        for rank, (img, txt) in enumerate(zip(image.chunk(2), text.chunk(2)))
    ]
    actual = torch.stack(losses).mean()
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs), torch.autograd.grad(reference, inputs))


def test_clip_loss_legacy_flags_keep_local_logits_and_bias(monkeypatch):
    image, text = torch.randn(2, 6, 8)
    monkeypatch.setattr(loss_module, "gather_features", lambda *args: (image, text))
    with pytest.warns(FutureWarning, match="local queries"):
        loss_fn = loss_module.ClipLoss(False, False, cache_labels=True, rank=1, world_size=2)
    assert loss_fn.local_loss and loss_fn.gather_with_grad
    torch.testing.assert_close(loss_fn.get_ground_truth(image.device, 3), torch.arange(3, 6))
    for bias in (torch.tensor(2.0), torch.tensor([2.0])):
        i, t = loss_fn.get_logits(image[3:], text[3:], torch.tensor(2.), logit_bias=bias)
        torch.testing.assert_close(i, 2 * image[3:] @ text.T + bias)
        torch.testing.assert_close(t, 2 * text[3:] @ image.T + bias)


def test_clip_and_siglip_loss_feature_side_scaling():
    """Scalar and 1-element fp32 logit_scale/logit_bias keep bf16 matmul dtype and scale features before matmul."""
    for shape in ((), (1,)):
        img = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
        txt = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
        scale = torch.nn.Parameter(torch.full(shape, 10.0, dtype=torch.float32))
        bias = torch.nn.Parameter(torch.full(shape, -1.0, dtype=torch.float32))

        logits_i, logits_t = loss_module.ClipLoss().get_logits(img, txt, scale)
        assert logits_i.dtype == logits_t.dtype == torch.bfloat16
        assert logits_i.grad_fn.name() == "MmBackward0"
        (logits_i.sum() + logits_t.sum()).backward()
        assert scale.grad.shape == shape and scale.grad.dtype == torch.float32

        scale.grad = None
        sig_logits = loss_module.SigLipLoss().get_logits(img, txt, scale)
        assert sig_logits.dtype == torch.bfloat16
        assert sig_logits.grad_fn.name() == "MmBackward0"
        sig_logits_b = loss_module.SigLipLoss().get_logits(img, txt, scale, bias)
        assert sig_logits_b.dtype == torch.bfloat16
        sig_logits_b.sum().backward()
        assert scale.grad.shape == shape and scale.grad.dtype == torch.float32
        assert bias.grad.shape == shape and bias.grad.dtype == torch.float32
