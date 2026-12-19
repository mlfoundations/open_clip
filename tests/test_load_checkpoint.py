import json

import pytest
import torch

import open_clip
from open_clip import CLIP, load_checkpoint
from open_clip.factory import load_state_dict


def _tiny_clip(init_logit_bias=None, image_size=32):
    return CLIP(
        embed_dim=16,
        vision_cfg=dict(image_size=image_size, patch_size=8, width=32, layers=1, head_width=16),
        text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
        init_logit_bias=init_logit_bias,
    )


@pytest.mark.parametrize('model_name', ['naflexgenlip_test', 'naflexgenlap_test_1d'])
def test_create_model_loads_generative_checkpoint(tmp_path, model_name):
    model = open_clip.create_model(model_name)
    ckpt = tmp_path / f'{model_name}.pt'
    torch.save(model.state_dict(), ckpt)

    reloaded = open_clip.create_model(model_name, pretrained=str(ckpt))
    for k, v in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[k], v), k


@pytest.mark.parametrize('projection', [{'proj_bias': True}, {'proj_type': 'none'}], ids=['biased', 'none'])
@pytest.mark.parametrize('strict', [True, False])
def test_load_clip_checkpoint_into_custom_text_clip(tmp_path, projection, strict):
    vision_cfg = open_clip.CLIPVisionCfg(image_size=32, patch_size=8, width=32, layers=1, head_width=16)
    text_cfg = open_clip.CLIPTextCfg(context_length=8, vocab_size=64, width=32, heads=2, layers=1, **projection)
    model = CLIP(32, vision_cfg, text_cfg).eval()
    ckpt = tmp_path / 'clip.pt'
    torch.save(model.state_dict(), ckpt)

    reloaded = open_clip.CustomTextCLIP(32, vision_cfg, text_cfg).eval()
    load_checkpoint(reloaded, str(ckpt), strict=strict)
    text = torch.tensor([[62, 3, 5, 63, 0, 0, 0, 0]])
    torch.testing.assert_close(reloaded.encode_text(text), model.encode_text(text))


def test_load_siglip_checkpoint_into_clip_non_strict(tmp_path):
    torch.manual_seed(0)
    siglip = _tiny_clip(init_logit_bias=-10.)
    ckpt = tmp_path / 'siglip.pt'
    torch.save(siglip.state_dict(), ckpt)

    torch.manual_seed(1)
    clip = _tiny_clip()
    assert not torch.equal(clip.visual.proj, siglip.visual.proj)
    incompatible = load_checkpoint(clip, str(ckpt), strict=False)
    assert incompatible.unexpected_keys == ['logit_bias']
    assert incompatible.missing_keys == []
    assert torch.equal(clip.visual.proj, siglip.visual.proj)


def test_load_checkpoint_without_logit_scale_into_siglip_non_strict(tmp_path):
    torch.manual_seed(0)
    sd = {k: v for k, v in _tiny_clip().state_dict().items() if k not in ('logit_scale', 'logit_bias')}
    ckpt = tmp_path / 'partial.pt'
    torch.save(sd, ckpt)

    siglip = _tiny_clip(init_logit_bias=-10.)
    incompatible = load_checkpoint(siglip, str(ckpt), strict=False)
    assert set(incompatible.missing_keys) == {'logit_scale', 'logit_bias'}
    assert incompatible.unexpected_keys == []
    assert siglip.logit_bias.item() == -10.


def test_load_clip_checkpoint_into_audio_only_model_non_strict(tmp_path):
    ckpt = tmp_path / 'clip.pt'
    torch.save(_tiny_clip().state_dict(), ckpt)

    genlap = open_clip.create_model('naflexgenlap_test_1d')
    incompatible = load_checkpoint(genlap, str(ckpt), strict=False)
    assert 'visual.positional_embedding' in incompatible.unexpected_keys


def test_load_checkpoint_preserves_persistent_position_ids(tmp_path):
    def _make():
        m = torch.nn.Module()
        m.text = torch.nn.Module()
        m.text.transformer = torch.nn.Module()
        m.text.transformer.embeddings = torch.nn.Module()
        m.text.transformer.embeddings.register_buffer('position_ids', torch.arange(8).unsqueeze(0), persistent=True)
        return m

    src, dst = _make(), _make()
    src.text.transformer.embeddings.position_ids.fill_(5)
    ckpt = tmp_path / 'pos_ids.pt'
    torch.save(src.state_dict(), ckpt)

    incompatible = load_checkpoint(dst, str(ckpt), strict=True)
    assert incompatible.missing_keys == [] and incompatible.unexpected_keys == []
    assert torch.equal(dst.text.transformer.embeddings.position_ids, src.text.transformer.embeddings.position_ids)


def test_load_state_dict_handles_empty_and_module_prefix(tmp_path):
    empty = tmp_path / 'empty.pt'
    torch.save({}, empty)
    assert load_state_dict(str(empty)) == {}

    non_ddp = tmp_path / 'module_foo.pt'
    torch.save({'module_foo': torch.tensor(1.0)}, non_ddp)
    assert list(load_state_dict(str(non_ddp)).keys()) == ['module_foo']


def _tiny_resnet_clip(image_size):
    return CLIP(
        embed_dim=16,
        vision_cfg=dict(layers=(1, 1, 1, 1), width=8, image_size=image_size),
        text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
    )


@pytest.mark.parametrize('target_size', [288, (224, 288)])
def test_load_checkpoint_resizes_modified_resnet_attnpool(tmp_path, target_size):
    torch.manual_seed(0)
    sd = _tiny_resnet_clip(224).state_dict()
    old_pos_embed = sd['visual.attnpool.positional_embedding']
    ckpt = tmp_path / 'rn_224.pt'
    torch.save(sd, ckpt)

    model = _tiny_resnet_clip(target_size)
    h, w = model.visual.image_size
    incompatible = load_checkpoint(model, str(ckpt), strict=True)
    assert incompatible.missing_keys == [] and incompatible.unexpected_keys == []
    pos_embed = model.visual.attnpool.positional_embedding.detach()
    assert pos_embed.shape == ((h // 32) * (w // 32) + 1, old_pos_embed.shape[1])
    assert torch.equal(pos_embed[0], old_pos_embed[0])
    assert model.encode_image(torch.randn(1, 3, h, w)).shape == (1, 16)


@pytest.mark.parametrize('arch,src_size,dst_size,swap_size', [
    ('vit', (32, 48), 48, (48, 32)),
    ('resnet', (224, 288), 288, (288, 224)),
])
def test_load_checkpoint_resizes_nonsquare_origin(tmp_path, arch, src_size, dst_size, swap_size):
    torch.manual_seed(0)
    make = (lambda sz: _tiny_clip(image_size=sz)) if arch == 'vit' else _tiny_resnet_clip
    pos_key = 'visual.positional_embedding' if arch == 'vit' else 'visual.attnpool.positional_embedding'
    get_pos = (lambda m: m.visual.positional_embedding) if arch == 'vit' else (lambda m: m.visual.attnpool.positional_embedding)

    sd = make(src_size).state_dict()
    old_pos = sd[pos_key].clone()
    ckpt = tmp_path / f'{arch}_nonsquare.pt'
    torch.save(sd, ckpt)

    # Non-square -> square with explicit origin size hint
    model = make(dst_size)
    load_checkpoint(model, str(ckpt), strict=True, pos_embed_image_size=src_size)
    gh, gw = model.visual.grid_size
    assert get_pos(model).shape == (gh * gw + 1, old_pos.shape[1])
    assert torch.equal(get_pos(model).detach()[0], old_pos[0])
    h, w = model.visual.image_size
    assert model.encode_image(torch.randn(1, 3, h, w)).shape == (1, 16)

    # Same-token-count aspect swap (H, W) -> (W, H) still resamples instead of early-returning
    swapped = make(swap_size)
    load_checkpoint(swapped, str(ckpt), strict=True, pos_embed_image_size=src_size)
    assert torch.equal(get_pos(swapped).detach()[0], old_pos[0])
    assert not torch.equal(get_pos(swapped).detach()[1:], old_pos[1:])

    # Direct reload into same non-square model works without hint
    same = make(src_size)
    load_checkpoint(same, str(ckpt), strict=True)
    assert torch.equal(get_pos(same).detach(), old_pos)

    # Non-square -> different size without hint raises clearly
    with pytest.raises(ValueError, match='pos_embed_image_size'):
        load_checkpoint(make(dst_size), str(ckpt), strict=True)


@pytest.mark.parametrize('arch,vision_cfg,force_size', [
    ('vit', dict(image_size=[32, 48], patch_size=8, width=32, layers=1, head_width=16), 48),
    ('resnet', dict(layers=[1, 1, 1, 1], width=8, image_size=[224, 288]), 288),
])
def test_create_model_threads_nonsquare_config_image_size(tmp_path, arch, vision_cfg, force_size):
    model_cfg = {
        'embed_dim': 16,
        'vision_cfg': vision_cfg,
        'text_cfg': dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
    }
    src = CLIP(**model_cfg)
    model_dir = tmp_path / arch
    model_dir.mkdir()
    (model_dir / 'open_clip_config.json').write_text(json.dumps({'model_cfg': model_cfg}))
    torch.save(src.state_dict(), model_dir / 'open_clip_pytorch_model.bin')

    reloaded = open_clip.create_model(f'local-dir:{model_dir}', force_image_size=force_size)
    assert reloaded.visual.image_size == (force_size, force_size)
    assert reloaded.encode_image(torch.randn(1, 3, force_size, force_size)).shape == (1, 16)


def test_load_checkpoint_ignores_stale_pos_embed_image_size_hint(tmp_path):
    """If a checkpoint's token count disagrees with pos_embed_image_size, fall back to square inference."""
    sd = _tiny_clip(image_size=48).state_dict()
    ckpt = tmp_path / 'vit_48.pt'
    torch.save(sd, ckpt)

    model = _tiny_clip(image_size=64)
    load_checkpoint(model, str(ckpt), strict=True, pos_embed_image_size=32)
    assert model.visual.positional_embedding.shape == (8 * 8 + 1, 32)
