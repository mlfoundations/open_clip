import json

import pytest
import safetensors.torch
import torch

import open_clip
from open_clip import CLIP, load_checkpoint
from open_clip.factory import load_state_dict


def _tiny_clip_cfg():
    return {
        'embed_dim': 16,
        'vision_cfg': {'image_size': 32, 'patch_size': 8, 'width': 32, 'layers': 1, 'head_width': 16},
        'text_cfg': {'context_length': 8, 'vocab_size': 64, 'width': 32, 'heads': 2, 'layers': 1},
    }


def _tiny_clip(init_logit_bias=None):
    return CLIP(**_tiny_clip_cfg(), init_logit_bias=init_logit_bias)


@pytest.mark.parametrize('source', ['tag', 'hf-hub'])
@pytest.mark.parametrize('load_weights', [False, True])
def test_create_model_downloads_only_requested_weights(tmp_path, monkeypatch, source, load_weights):
    from open_clip import factory, pretrained

    model_cfg = _tiny_clip_cfg()
    preprocess_cfg = {'resize_mode': 'squash'}
    if load_weights:
        checkpoint = tmp_path / 'tiny.pt'
        weights = _tiny_clip().state_dict()
        torch.save(weights, checkpoint)

    def download(repo_id, filename, **kwargs):
        if filename == 'open_clip_config.json':
            config_path = tmp_path / filename
            config_path.write_text(json.dumps({'model_cfg': model_cfg, 'preprocess_cfg': preprocess_cfg}))
            return str(config_path)
        if not load_weights:
            pytest.fail(f"Unexpected weight download: {filename}")
        return str(checkpoint)

    monkeypatch.setattr(pretrained, 'hf_hub_download', download)
    if source == 'tag':
        monkeypatch.setitem(factory._MODEL_CONFIGS, 'tiny', model_cfg)
        monkeypatch.setitem(pretrained._PRETRAINED, 'tiny', {'test': {'hf_hub': 'org/tiny/', **preprocess_cfg}})
        model = open_clip.create_model('tiny', pretrained='test', load_weights=load_weights)
    else:
        model = open_clip.create_model('hf-hub:org/tiny', load_weights=load_weights)

    assert open_clip.get_model_preprocess_cfg(model)['resize_mode'] == 'squash'
    if load_weights:
        torch.testing.assert_close(model.visual.proj, weights['visual.proj'])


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


def test_load_state_dict_safetensors_torch_device(tmp_path):
    ckpt = tmp_path / 'weights.safetensors'
    expected = {'weight': torch.arange(3)}
    safetensors.torch.save_file(expected, ckpt)
    torch.testing.assert_close(load_state_dict(ckpt, device=torch.device('cpu')), expected)
