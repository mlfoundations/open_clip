from types import SimpleNamespace

import torch

from open_clip import loss as loss_module


def test_all_gather_with_grad_uses_functional_collective(monkeypatch):
    calls = []

    def fake_all_gather_tensor_autograd(tensor, gather_dim, group):
        calls.append((tensor, gather_dim, group))
        return torch.cat([tensor, tensor + 1], dim=0)

    monkeypatch.setattr(
        loss_module,
        "dist_fcol",
        SimpleNamespace(all_gather_tensor_autograd=fake_all_gather_tensor_autograd),
    )

    x = torch.randn(2, 3).t()
    out = loss_module._all_gather_with_grad(x)

    assert out.shape == (6, 2)
    assert calls[0][0].is_contiguous()
    assert calls[0][1] == 0


def test_all_gather_with_grad_prefers_single_autograd(monkeypatch):
    calls = []

    def fake_all_gather_single_autograd(tensor, gather_dim, group):
        calls.append("single")
        return torch.cat([tensor, tensor + 1], dim=0)

    def fake_all_gather_tensor_autograd(tensor, gather_dim, group):
        calls.append("tensor")
        return torch.cat([tensor, tensor + 1], dim=0)

    # torch >= 2.13 has both; the old name emits a FutureWarning.
    monkeypatch.setattr(
        loss_module,
        "dist_fcol",
        SimpleNamespace(
            all_gather_single_autograd=fake_all_gather_single_autograd,
            all_gather_tensor_autograd=fake_all_gather_tensor_autograd,
        ),
    )

    x = torch.randn(2, 3)
    out = loss_module._all_gather_with_grad(x)

    assert torch.equal(out, torch.cat([x, x + 1], dim=0))
    assert calls == ["single"]


def test_all_gather_with_grad_falls_back_to_distributed_nn(monkeypatch):
    monkeypatch.setattr(loss_module, "dist_fcol", None)
    monkeypatch.setattr(
        torch.distributed.nn,
        "all_gather",
        lambda tensor: (tensor, tensor + 1),
    )

    x = torch.randn(2, 3)
    out = loss_module._all_gather_with_grad(x)

    assert torch.equal(out, torch.cat([x, x + 1], dim=0))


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


def test_clip_loss_global_distributed_logit_bias_applied_to_both_directions(monkeypatch):
    """Global distributed ClipLoss (world_size > 1, local_loss=False) must include logit_bias in both
    logits_per_image and logits_per_text."""
    monkeypatch.setattr(
        loss_module,
        "gather_features",
        lambda img, txt, **kwargs: (torch.cat([img, img * 0.5], dim=0), torch.cat([txt, txt * 0.5], dim=0)),
    )
    loss_fn = loss_module.ClipLoss(local_loss=False, world_size=2, rank=0)
    img = torch.randn(3, 8)
    txt = torch.randn(3, 8)
    scale = torch.tensor(5.0)
    base_i, base_t = loss_fn.get_logits(img, txt, scale, logit_bias=None)

    for bias in (torch.tensor(2.0), torch.tensor([2.0])):
        logits_i, logits_t = loss_fn.get_logits(img, txt, scale, logit_bias=bias)
        torch.testing.assert_close(logits_i.T, logits_t, atol=0, rtol=0)
        torch.testing.assert_close(logits_i - base_i, torch.full_like(base_i, 2.0), atol=1e-5, rtol=0)
        torch.testing.assert_close(logits_t - base_t, torch.full_like(base_t, 2.0), atol=1e-5, rtol=0)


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
