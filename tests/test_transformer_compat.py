"""CustomTransformer compatibility and checkpoint recomputation for both block signatures."""
import pickle
from copy import deepcopy

import pytest
import torch
from torch import nn

from open_clip.model import CLIP, CustomTextCLIP, convert_to_custom_text_state_dict
from open_clip.transformer import CustomTransformer, LayerNorm, TextTransformer, Transformer


@pytest.mark.parametrize("intermediates", [False, True])
def test_clip_bidirectional_pad_mask_matches_text_tower(intermediates):
    torch.manual_seed(0)
    cfg = dict(
        embed_dim=16,
        vision_cfg=dict(image_size=32, patch_size=16, width=32, head_width=16, layers=1),
        text_cfg=dict(context_length=5, vocab_size=32, width=16, heads=2, layers=2,
                      no_causal_mask=True, use_pad_mask=True, pad_id=7, pool_type="first"),
    )
    model = CLIP(**cfg).eval()
    reference = CustomTextCLIP(**cfg).eval()
    reference.load_state_dict(convert_to_custom_text_state_dict(model.state_dict()))
    text = torch.tensor([[1, 0, 2, 7, 7], [1, 3, 4, 2, 7]])
    with torch.no_grad():
        expected = reference.encode_text(text)
        if intermediates:
            actual = model.forward_intermediates(text=text, normalize=False)["text_features"]
        else:
            actual = model.encode_text(text)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("model_cls, vision_cfg, text_cfg", [
    (CLIP, dict(patch_size=16, width=32, head_width=16, layers=3), {}),
    (CustomTextCLIP, dict(patch_size=16, width=32, head_width=16, layers=3), dict(text_arch="modern")),
    (CustomTextCLIP, dict(timm_model_name="test_vit", timm_proj="linear"), {}),
], ids=["clip", "modern_text", "timm"])
def test_stop_early_keeps_final_features(model_cls, vision_cfg, text_cfg):
    """stop_early skips the blocks after the last index, but only when no final features are returned."""
    torch.manual_seed(0)
    model = model_cls(
        embed_dim=16,
        vision_cfg=dict(image_size=160, **vision_cfg),
        text_cfg=dict(context_length=5, vocab_size=32, width=16, heads=2, layers=3, eos_id=2, **text_cfg),
    ).eval()
    image, text = torch.randn(1, 3, 160, 160), torch.tensor([[1, 3, 4, 2, 0]])
    kwargs = dict(image=image, text=text, image_indices=[0], text_indices=[0], stop_early=True)
    with torch.no_grad():
        final = model.forward_intermediates(**kwargs)
        torch.testing.assert_close(final["image_features"], model.encode_image(image, normalize=True))
        torch.testing.assert_close(final["text_features"], model.encode_text(text, normalize=True))

        visual, text_tower = model.visual, getattr(model, "text", model)
        image_blocks = visual.trunk.blocks if "timm_model_name" in vision_cfg else visual.transformer.resblocks
        text_blocks = text_tower.blocks if text_cfg else text_tower.transformer.resblocks
        for block in (image_blocks[1], text_blocks[1]):
            block.register_forward_hook(lambda *_: pytest.fail("ran a block after the last index"))
        only = model.forward_intermediates(**kwargs, intermediates_only=True)
    for key in ("image_intermediates", "text_intermediates"):
        torch.testing.assert_close(only[key], final[key])


def test_text_eos_pool_uses_valid_positions():
    tower = TextTransformer(context_length=5, vocab_size=16, width=16, heads=2, layers=1,
                            pool_type="eos", eos_id=2, proj_type="none", output_tokens=True).eval()
    # Skip a masked EOS, fall back after truncation, and take the first of two valid EOS tokens.
    text = torch.tensor([[1, 2, 3, 2, 0], [1, 4, 5, 2, 0], [1, 2, 3, 2, 0]])
    valid = torch.tensor([[1, 0, 1, 1, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    with torch.no_grad():
        pooled, tokens = tower(text, attention_mask=valid)
        expected = tokens[torch.arange(3), [3, 2, 1]]
        torch.testing.assert_close(pooled, expected)
        out = tower.forward_intermediates(text, attention_mask=valid)
        torch.testing.assert_close(out["text_features"], expected)


@pytest.mark.parametrize("block_types", [
    "CustomResidualAttentionBlock", ["CustomResidualAttentionBlock"] * 2,
])
def test_custom_transformer_constructor_and_pickle(block_types):
    torch.manual_seed(19)
    model = CustomTransformer(16, 2, 2, 2.5, 0.1, nn.SiLU, LayerNorm, block_types)
    torch.manual_seed(19)
    reference = Transformer(16, 2, 2, 2.5, 0.1, nn.SiLU, LayerNorm, block_type="custom")
    reference.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, 4, 16)
    torch.testing.assert_close(model(x), reference(x), rtol=0, atol=0)
    restored = pickle.loads(pickle.dumps(model))
    torch.testing.assert_close(restored(x), reference(x))


@pytest.mark.parametrize("kind", ["default", "custom", "custom_features"])
@pytest.mark.parametrize("impl", ["inline", "composable"])
@pytest.mark.parametrize("intermediates", [False, True])
def test_transformer_checkpoint_outputs_and_gradients(kind, impl, intermediates):
    options = dict(qk_norm=True, scale_attn=True, scale_fc=True) if kind == "custom_features" else {}
    model = Transformer(16, 2, 2, block_type="custom" if options else kind, **options)
    checkpointed = deepcopy(model)
    checkpointed.set_grad_checkpointing(impl=impl)
    x = torch.randn(2, 4, 16)
    mask = torch.full((4, 4), float("-inf")).triu(1)

    def run(m):
        inputs = x.clone().requires_grad_()
        if intermediates:
            output, selected = m.forward_intermediates(inputs, attn_mask=mask, indices=[0, 1])
            loss = sum(value.square().mean() for value in selected)
        else:
            output = m(inputs, attn_mask=mask)
            loss = output.square().mean()
        loss.backward()
        assert all(p.grad is not None for p in m.parameters())
        return output, inputs.grad, {name: p.grad for name, p in m.named_parameters()}

    torch.testing.assert_close(run(checkpointed), run(model))


def test_attention_3d_mask_cross_attention():
    from open_clip.transformer import Attention

    torch.manual_seed(0)
    attn = Attention(dim=32, num_heads=4)
    q = torch.randn(2, 4, 32)
    kv = torch.randn(2, 6, 32)
    mask3d = torch.zeros(2 * 4, 4, 6)
    mask3d[:, :, -1] = float("-inf")

    out_3d = attn(q, k_x=kv, v_x=kv, attn_mask=mask3d)
    out_4d = attn(q, k_x=kv, v_x=kv, attn_mask=mask3d.reshape(2, 4, 4, 6))
    assert out_3d.shape == (2, 4, 32)
    torch.testing.assert_close(out_3d, out_4d)
