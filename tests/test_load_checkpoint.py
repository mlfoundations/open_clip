import pytest
import safetensors.torch
import torch

import open_clip
from open_clip import CLIP, load_checkpoint
from open_clip.factory import load_state_dict


def _tiny_clip(init_logit_bias=None):
    return CLIP(
        embed_dim=16,
        vision_cfg=dict(image_size=32, patch_size=8, width=32, layers=1, head_width=16),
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


@pytest.mark.parametrize('as_path', [False, True], ids=['str', 'path'])
def test_load_state_dict_safetensors_torch_device_cpu(tmp_path, as_path):
    expected = {'weight': torch.tensor([1.0, 2.0, 3.0])}
    ckpt = tmp_path / 'weights.safetensors'
    safetensors.torch.save_file(expected, ckpt)

    path = ckpt if as_path else str(ckpt)
    loaded = load_state_dict(path, device=torch.device('cpu'))
    assert set(loaded.keys()) == set(expected.keys())
    assert loaded['weight'].device == torch.device('cpu')
    assert torch.equal(loaded['weight'], expected['weight'])


def test_load_checkpoint_safetensors_torch_device_cpu(tmp_path):
    torch.manual_seed(0)
    src = _tiny_clip()
    ckpt = tmp_path / 'clip.safetensors'
    safetensors.torch.save_file(src.state_dict(), ckpt)

    torch.manual_seed(1)
    dst = _tiny_clip()
    assert not torch.equal(dst.visual.proj, src.visual.proj)

    incompatible = load_checkpoint(dst, ckpt, strict=True, device=next(dst.parameters()).device)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v), k


@pytest.mark.parametrize(
    ('device', 'expected_device'),
    [
        (torch.device('cpu'), 'cpu'),
        (torch.device('cuda'), 'cuda'),
        (torch.device('cuda', 0), 'cuda:0'),
        (torch.device('cuda:1'), 'cuda:1'),
        (torch.device('mps'), 'mps'),
        (torch.device('mps', 0), 'mps'),
        (torch.device('mps', 1), 'mps:1'),
        ('cpu', 'cpu'),
        ('cuda:0', 'cuda:0'),
        (0, 0),
        (None, None),
    ],
)
def test_load_state_dict_safetensors_converts_torch_device(monkeypatch, tmp_path, device, expected_device):
    expected = {'weight': torch.tensor([1.0])}
    captured = {}

    def fake_load_file(path, device='cpu'):
        captured['path'] = path
        captured['device'] = device
        return expected

    monkeypatch.setattr(safetensors.torch, 'load_file', fake_load_file)

    ckpt = tmp_path / 'weights.safetensors'
    loaded = load_state_dict(str(ckpt), device=device)
    assert captured['path'] == str(ckpt)
    assert captured['device'] == expected_device
    assert type(captured['device']) is type(expected_device)
    assert torch.equal(loaded['weight'], expected['weight'])
