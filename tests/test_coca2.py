"""coca2 corrected configs: paper-style cascade/parallel attentional pooling, corrected cls mask,
and the modern-text CoCa variant (ModernTextTransformer tower + ModernMultimodalTransformer decoder)."""
import types

import pytest
import torch

import open_clip
from open_clip.coca_model import CoCa, MultimodalCfg
from open_clip.transformer import (
    ModernMultimodalDecoder,
    ModernMultimodalTransformer,
    ModernTextTransformer,
    MultimodalDecoder,
    MultimodalTransformer,
)

TINY_KW = dict(
    embed_dim=64,
    text_cfg=dict(context_length=16, vocab_size=64, width=64, heads=2, layers=2, embed_cls=True, output_tokens=True),
    vision_cfg=dict(image_size=64, layers=2, width=96, patch_size=32, attn_pooler_queries=8,
                    attn_pooler_heads=2, output_tokens=True),
    multimodal_cfg=dict(context_length=16, vocab_size=64, width=64, heads=2, layers=2),
)


def _tiny_coca(attentional_pool=True, seed=0, cast_dtype=None, **text_over):
    kw = {k: dict(v) if isinstance(v, dict) else v for k, v in TINY_KW.items()}
    kw['vision_cfg']['attentional_pool'] = attentional_pool
    kw['text_cfg'].update(text_over)
    kw["multimodal_cfg"]["context_length"] = kw["text_cfg"]["context_length"]
    torch.manual_seed(seed)
    return CoCa(**kw, cast_dtype=cast_dtype)


@pytest.mark.parametrize('mode', ['parallel', 'cascade'])
def test_attentional_pool_paper_modes(mode):
    """parallel/cascade produce [B, embed_dim] contrastive features with width != embed_dim
    (regression: unsqueezed [B, 1, D] features, width-sized ln_post, wrong cascade context_dim)."""
    model = _tiny_coca(attentional_pool=mode).eval()
    assert model.visual.attn_pool_contrastive is not None
    assert model.visual.proj is None  # poolers project themselves; no extra head projection
    image = torch.randn(2, 3, 64, 64)
    text = torch.randint(1, 60, (2, 16))
    with torch.no_grad():
        out = model(image, text)
    assert out['image_features'].shape == (2, 64)
    assert out['logits'].shape == (2, 16, 64)


@pytest.mark.parametrize('mode', ['parallel', 'cascade'])
def test_attentional_pool_paper_modes_grads(mode):
    """Both poolers receive gradients: contrastive loss -> contrastive pooler, caption loss -> generative."""
    model = _tiny_coca(attentional_pool=mode)
    model.train()
    image = torch.randn(2, 3, 64, 64)
    text = torch.randint(1, 60, (2, 16))
    out = model(image, text)
    (out['image_features'].sum() + out['logits'].sum()).backward()
    assert model.visual.attn_pool_contrastive.query.grad is not None
    assert model.visual.attn_pool.query.grad is not None


def test_attentional_pool_legacy_bool_unchanged():
    """Legacy bool mode (released CoCa weights) keeps its structure: single pooler + square proj."""
    model = _tiny_coca(attentional_pool=True).eval()
    assert model.visual.attn_pool_contrastive is None
    assert model.visual.proj is not None
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64), torch.randint(1, 60, (2, 16)))
    assert out['image_features'].shape == (2, 64)


@pytest.mark.parametrize('mode', [True, 'parallel', 'cascade'])
def test_vision_forward_intermediates_normalize(mode):
    """normalize_intermediates must not apply the output_dim-sized ln_post of the legacy single-pooler CoCa
    tower (width 96 != output_dim 64) to the width-dim encoder tokens; the paper modes norm encoder tokens."""
    visual = _tiny_coca(attentional_pool=mode).eval().visual
    image = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        plain = visual.forward_intermediates(image, intermediates_only=True)['image_intermediates']
        normed = visual.forward_intermediates(
            image, normalize_intermediates=True, intermediates_only=True)['image_intermediates']
    assert plain[0].shape == normed[0].shape == (2, 96, 2, 2)
    assert torch.allclose(plain[0], normed[0]) == (mode is True)


@pytest.mark.parametrize('mode', [True, 'parallel', 'cascade'])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16], ids=['bf16', 'fp16'])
def test_coca_low_precision(mode, dtype):
    """precision='bf16'/'fp16' path (cast_dtype + convert_weights_to_lp) wires LayerNormFp32 into CoCa's
    attentional poolers and runs cleanly across both towers and decoder on CPU and CUDA."""
    from open_clip.layers import LayerNormFp32
    from open_clip.model import convert_weights_to_lp

    torch.manual_seed(0)
    image = torch.randn(2, 3, 64, 64)
    text = torch.randint(1, 60, (2, 16))
    ref = _tiny_coca(attentional_pool=mode).eval()
    with torch.no_grad():
        ref_image_features = ref.encode_image(image)
        ref_text_features = ref.encode_text(text)

    devices = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']
    for device in devices:
        model = _tiny_coca(attentional_pool=mode, cast_dtype=dtype).eval()
        model.load_state_dict(ref.state_dict())
        model.to(device)
        convert_weights_to_lp(model, dtype=dtype)
        for pooler in (model.visual.attn_pool, model.visual.attn_pool_contrastive):
            if pooler is not None:
                assert isinstance(pooler.ln_k, LayerNormFp32) and pooler.ln_k.weight.dtype == torch.float32
                assert isinstance(pooler.ln_q, LayerNormFp32) and pooler.ln_q.weight.dtype == torch.float32
        img_dev = image.to(device=device, dtype=dtype)
        txt_dev = text.to(device=device)
        with torch.no_grad():
            image_features = model.encode_image(img_dev)
            text_features = model.encode_text(txt_dev)
            out = model(img_dev, txt_dev)
        assert image_features.dtype == text_features.dtype == dtype
        assert torch.isfinite(out['logits'].float()).all()
        torch.testing.assert_close(image_features.float().cpu(), ref_image_features, atol=0.05, rtol=0)
        torch.testing.assert_close(text_features.float().cpu(), ref_text_features, atol=0.05, rtol=0)


def test_vision_lock_includes_attentional_poolers():
    """layer_groups must place the pooler(s) in the head group: --lock-image has to freeze them
    (regression: cascade/parallel poolers -- and the legacy single pooler -- were ungrouped, so
    locking the tower left them trainable and layer-decay treated them as lr_scale=1.0)."""
    model = _tiny_coca(attentional_pool='cascade')
    model.visual.lock(unlocked_groups=0)
    assert not model.visual.attn_pool.query.requires_grad
    assert not model.visual.attn_pool_contrastive.query.requires_grad
    # unlocking the top (head) group re-enables both poolers
    model.visual.lock(unlocked_groups=1)
    assert model.visual.attn_pool.query.requires_grad
    assert model.visual.attn_pool_contrastive.query.requires_grad
    # legacy single-pooler mode is grouped alongside its proj
    legacy = _tiny_coca(attentional_pool=True)
    legacy.visual.lock(unlocked_groups=0)
    assert not legacy.visual.attn_pool.query.requires_grad
    assert not legacy.visual.proj.requires_grad
    # plain (non-attentional) towers keep their proj-only head group
    from open_clip.transformer import VisionTransformer
    plain = VisionTransformer(image_size=64, patch_size=32, width=64, layers=2, heads=2,
                              mlp_ratio=4.0, output_dim=64)
    assert plain.attn_pool_contrastive is None
    names = [n for n, _ in plain.layer_groups()]
    assert names[-1] == 'proj'


def _trainable(model):
    return {n for n, p in model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize('mode', [True, 'cascade', 'parallel'])
def test_coca_lock_towers(mode):
    """--lock-image / --lock-text call these on the model; the caption decoder is never locked."""
    model = _tiny_coca(attentional_pool=mode)
    everything = _trainable(model)
    visual = {n for n in everything if n.startswith('visual.')}
    text = {n for n in everything if n.startswith('text.')}

    model.lock_image_tower()
    assert _trainable(model) == everything - visual
    model.lock_image_tower(unlocked_groups=1)
    head = _trainable(model) & visual
    assert head and all(n.startswith(('visual.attn_pool', 'visual.proj')) for n in head)
    model.lock_image_tower(unlocked_groups=100)
    assert _trainable(model) == everything

    model.lock_text_tower()
    assert _trainable(model) == everything - text
    model.lock_text_tower(unlocked_layers=1)
    assert _trainable(model) & text == {'text.text_projection'}


def test_coca_lock_image_tower_training_step():
    model = _tiny_coca(attentional_pool='cascade').train()
    model.lock_image_tower()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    out = model(torch.randn(2, 3, 64, 64), torch.randint(1, 60, (2, 16)))
    (out['image_features'] @ out['text_features'].T).sum().add(out['logits'].square().mean()).backward()
    optimizer.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(before[n], p)}
    assert not any(n.startswith('visual.') for n in changed)
    assert any(n.startswith('text.') for n in changed)
    assert any(n.startswith('text_decoder.') for n in changed)


def test_coca_rejects_bidirectional_text():
    with pytest.raises(ValueError, match='bidirectional'):
        _tiny_coca(no_causal_mask=True)


def test_coca_rejects_bidirectional_hf_encoder(tmp_path):
    transformers = pytest.importorskip('transformers')
    transformers.RobertaConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_attention_heads=2, num_hidden_layers=1,
    ).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match='bidirectional'):
        _tiny_coca(hf_model_name=str(tmp_path), hf_model_pretrained=False)


@pytest.mark.parametrize('correct_cls_mask', [False, True])
def test_coca_cls_mask(correct_cls_mask):
    model = _tiny_coca(correct_cls_mask=correct_cls_mask).eval()
    text = torch.tensor([[1, 0, 8, 2, 0, 0]])
    valid = torch.tensor([[True, True, True, True, False, False]])
    with torch.no_grad():
        _, mask = model.text._embeds(text, attention_mask=valid)
        expected = torch.tensor([True, True, True, True, False, False, correct_cls_mask])
        assert torch.equal(mask[0, -1].isfinite(), expected)
        # A masked first pad must not affect the contrastive embedding.
        ref = model.encode_text(text, text_valid=valid)
        text[0, 4] = 9
        torch.testing.assert_close(model.encode_text(text, text_valid=valid), ref)


@pytest.mark.parametrize('scaled_cosine', [False, True])
def test_coca_fully_masked_queries(scaled_cosine):
    tower = _tiny_coca(scaled_cosine_attn=scaled_cosine).text
    for block in tower.transformer.resblocks:
        block.attn.use_sdpa = False
    pooled, tokens = tower(torch.tensor([[0, 0, 0], [0, 1, 2]]))
    assert pooled.isfinite().all() and tokens.isfinite().all()
    (pooled.sum() + tokens.sum()).backward()
    assert all(p.grad.isfinite().all() for p in tower.parameters() if p.grad is not None)


def test_coca2_config():
    model = open_clip.create_model('coca2_ViT-B-32')
    assert isinstance(model, CoCa)
    assert model.text.correct_cls_mask is True
    assert model.visual.attn_pool_type == 'cascade'
    assert model.visual.attn_pool_contrastive is not None


def test_coca_force_context_length_applies_to_decoder():
    model = open_clip.create_model('coca_ViT-B-32', force_context_length=80)
    assert model.context_length == model.text_decoder.context_length == 80


@pytest.mark.parametrize("context_length", [8, 32])
def test_coca_checkpoint_resize_preserves_cls_position(tmp_path, context_length):
    state = _tiny_coca().state_dict()
    pos = state["text.positional_embedding"]
    pos[:-1].zero_()
    checkpoint = tmp_path / "coca.pt"
    torch.save(state, checkpoint)

    model = _tiny_coca(context_length=context_length, correct_cls_mask=True).eval()
    open_clip.load_checkpoint(model, checkpoint)
    resized = model.text.positional_embedding
    assert torch.equal(resized[-1], pos[-1])
    assert torch.count_nonzero(resized[:-1]) == 0

    # The resized CLS position must also be used when the input stops before the context limit.
    short = torch.tensor([[1, 5, 8, 2]])
    padded = torch.nn.functional.pad(short, (0, context_length - short.shape[1]))
    with torch.no_grad():
        torch.testing.assert_close(model.encode_text(short), model.encode_text(padded))


def test_coca_short_text_cls_position_grad():
    model = _tiny_coca(correct_cls_mask=True)
    text = torch.tensor([[1, 5, 8, 2]])
    model.encode_text(text).sum().backward()
    grad = model.text.positional_embedding.grad
    assert grad[-1].abs().sum() > 0
    assert torch.count_nonzero(grad[text.shape[1]:-1]) == 0


def test_coca_full_length_cls_position():
    tower = _tiny_coca().text
    text = torch.randint(1, 60, (2, tower.context_length))
    with torch.no_grad():
        x, _ = tower._embeds(text)
        cls = tower.cls_emb.expand(text.shape[0], 1, -1)
        expected = torch.cat([tower.token_embedding(text), cls], dim=1) + tower.positional_embedding
        assert torch.equal(x, expected)

    with pytest.raises(RuntimeError):
        tower(torch.nn.functional.pad(text, (0, 1)))


def test_multimodal_transformer_calls_init_parameters_from_constructor(monkeypatch):
    calls = 0
    original = MultimodalTransformer.init_parameters

    def wrapped(self):
        nonlocal calls
        calls += 1
        original(self)

    monkeypatch.setattr(MultimodalTransformer, 'init_parameters', wrapped)
    MultimodalTransformer(width=32, layers=1, heads=4, context_length=8, output_dim=64)

    assert calls == 1


def test_multimodal_transformer_init_parameters_external_after_to_empty():
    with torch.device('meta'):
        model = MultimodalTransformer(
            width=32,
            layers=2,
            heads=4,
            context_length=8,
            output_dim=64,
            ls_init_value=0.25,
        )
    model.to_empty(device='cpu')
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(torch.nan)
    model.init_parameters()

    for name, param in model.named_parameters():
        assert not param.is_meta, name
        assert torch.isfinite(param).all(), name
    assert torch.allclose(model.ln_final.weight, torch.ones_like(model.ln_final.weight))
    assert torch.allclose(model.ln_final.bias, torch.zeros_like(model.ln_final.bias))
    assert torch.allclose(model.resblocks[0].ln_1.weight, torch.ones_like(model.resblocks[0].ln_1.weight))
    assert torch.allclose(model.resblocks[0].ln_1.bias, torch.zeros_like(model.resblocks[0].ln_1.bias))
    assert torch.allclose(model.cross_attn[0].ln_1_kv.weight, torch.ones_like(model.cross_attn[0].ln_1_kv.weight))
    assert torch.allclose(model.resblocks[0].attn.in_proj_bias, torch.zeros_like(model.resblocks[0].attn.in_proj_bias))
    assert torch.allclose(
        model.resblocks[0].attn.out_proj.bias,
        torch.zeros_like(model.resblocks[0].attn.out_proj.bias),
    )
    assert torch.allclose(model.resblocks[0].mlp.c_fc.bias, torch.zeros_like(model.resblocks[0].mlp.c_fc.bias))
    assert torch.allclose(model.resblocks[0].ls_1.gamma, torch.full_like(model.resblocks[0].ls_1.gamma, 0.25))
    assert model.text_projection.std() > 0
    assert torch.allclose(model.attn_mask, model.build_attention_mask())


def _modern_init_cfg():
    return MultimodalCfg(
        text_arch='modern',
        context_length=8,
        vocab_size=64,
        width=32,
        heads=4,
        layers=2,
        pool_type='map',
        proj_type='linear',
        proj_bias=True,
        bos_id=1,
        eos_id=2,
        pad_id=0,
        qk_norm=True,
        attn_gated=True,
        value_residual=True,
        ls_init_value=0.25,
    )


@pytest.mark.parametrize('factory', [
    pytest.param(
        lambda: MultimodalDecoder(
            context_length=8,
            vocab_size=64,
            width=32,
            heads=4,
            layers=2,
            output_dim=16,
            proj_type='linear',
            ls_init_value=0.25,
        ),
        id='classic-mammut',
    ),
    pytest.param(
        lambda: ModernMultimodalDecoder(_modern_init_cfg(), output_dim=16),
        id='modern-mammut',
    ),
    pytest.param(
        lambda: ModernMultimodalTransformer(_modern_init_cfg()),
        id='modern-coca',
    ),
    pytest.param(
        lambda: ModernTextTransformer(_modern_init_cfg(), output_dim=16),
        id='modern-text',
    ),
])
def test_decoder_init_parameters_covers_all_parameters_after_to_empty(factory):
    with torch.device('meta'):
        model = factory()
    model.to_empty(device='cpu')
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(torch.nan)

    model.init_parameters()

    for name, param in model.named_parameters():
        assert not param.is_meta, name
        assert torch.isfinite(param).all(), name


def test_coca2_moderntext_config():
    model = open_clip.create_model('coca2-moderntext_ViT-B-32').eval()
    assert isinstance(model, CoCa)
    assert isinstance(model.text, ModernTextTransformer)
    assert isinstance(model.text_decoder, ModernMultimodalTransformer)
    # SimpleTokenizer vocab: id 0 is a real token, the pad row must stay trainable
    assert model.text.token_embedding.padding_idx is None
    assert model.text.token_embedding.weight[0].abs().sum() > 0

    tokenizer = open_clip.get_tokenizer('coca2-moderntext_ViT-B-32')
    text = tokenizer(['a photo of a cat', 'a dog'])
    image = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(image, text)
    assert out['image_features'].shape == (2, 512)
    assert out['text_features'].shape == (2, 512)
    assert out['logits'].shape == (2, text.shape[1], 49408)


def _tiny_modern_coca(seed=0):
    modern = dict(
        text_arch='modern', context_length=16, vocab_size=64, width=64, heads=2, layers=2,
        pool_type='eos', bos_id=1, eos_id=2, freeze_pad_embed=False, output_tokens=True,
    )
    kw = {k: dict(v) if isinstance(v, dict) else v for k, v in TINY_KW.items()}
    kw['text_cfg'] = dict(modern)
    kw['multimodal_cfg'] = dict(modern, pool_type='argmax')  # decoder ignores pooling fields
    kw['vision_cfg']['attentional_pool'] = 'cascade'
    torch.manual_seed(seed)
    return CoCa(**kw)


def test_modern_coca_caption_pass_causal():
    """Suffix token changes must not affect earlier caption logits (RoPE + causal SDPA)."""
    model = _tiny_modern_coca().eval()
    image = torch.randn(1, 3, 64, 64)
    text = torch.randint(3, 60, (1, 16))
    text2 = text.clone()
    text2[:, 9] = (text[:, 9] + 1) % 56 + 3
    with torch.no_grad():
        l1 = model(image, text)['logits']
        l2 = model(image, text2)['logits']
    assert torch.allclose(l1[:, :9], l2[:, :9], atol=1e-5)
    assert not torch.allclose(l1[:, 9:], l2[:, 9:])


def test_modern_coca_task_and_grads():
    from open_clip.task import CoCaTask

    model = _tiny_modern_coca()
    task = CoCaTask(model, caption_loss_weight=1.0, clip_loss_weight=1.0, verbose=False)
    image = torch.randn(2, 3, 64, 64)
    text = torch.randint(3, 60, (2, 16))
    mask = torch.ones_like(text, dtype=torch.bool)
    mask[:, -4:] = False
    losses, _ = task.training_forward({'image': image, 'text': text, 'text_valid': mask})
    assert torch.isfinite(losses['loss'])
    losses['loss'].backward()
    assert model.text_decoder.lm_head.weight.grad is not None
    assert model.text.token_embedding.weight.grad is not None
    assert model.visual.attn_pool_contrastive.query.grad is not None


def test_multimodal_wrapper_can_generate():
    pytest.importorskip('transformers')
    from open_clip.generation import MultimodalGenerationWrapper

    assert MultimodalGenerationWrapper.can_generate()
    assert not MultimodalGenerationWrapper._supports_cache_class


def test_modern_coca_generate():
    pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    out = model.generate(
        torch.randn(2, 3, 64, 64),
        generation_type='top_k', seq_len=8, min_seq_len=3,
    )
    assert out.shape[0] == 2 and out.shape[1] <= 8
    assert torch.equal(out[:, 0], torch.full_like(out[:, 0], 1))


def test_coca_generate_with_non_native_text_tower_no_token_embedding():
    pytest.importorskip('transformers')

    class NoTokenEmbeddingText(torch.nn.Module):
        pad_id = 0
        bos_id = 1
        eos_id = 2
        vocab_size = 64

        def forward(self, ids, attention_mask=None):
            token_embs = torch.zeros(ids.shape[0], ids.shape[1], 64, device=ids.device)
            text_latent = torch.zeros(ids.shape[0], 64, device=ids.device)
            return text_latent, token_embs

    model = _tiny_coca(attentional_pool='cascade').eval()
    model.text = NoTokenEmbeddingText()
    model.pad_id = model.text.pad_id
    model.bos_id = model.text.bos_id
    model.eos_id = model.text.eos_id

    out = model.generate(
        torch.randn(2, 3, 64, 64),
        generation_type='top_k',
        seq_len=8,
        min_seq_len=3,
    )
    assert out.shape[0] == 2 and out.shape[1] <= 8
    assert torch.equal(out[:, 0], torch.full_like(out[:, 0], 1))


def test_coca_generate_preserves_valid_zero_token():
    transformers = pytest.importorskip('transformers')
    model = _tiny_coca(bos_id=1, eos_id=2).eval()
    image = torch.randn(1, 3, 64, 64)
    prompt = torch.tensor([[1, 0, 5, 0]])
    valid = torch.tensor([[True, True, True, False]])
    config = transformers.GenerationConfig(max_new_tokens=1, return_dict_in_generate=True, output_scores=True)
    with torch.no_grad():
        expected = model(image, prompt, text_valid=valid)['logits'][:, 2]
        out = model.generate(image, text=prompt, text_valid=valid, generation_config=config)
    torch.testing.assert_close(out.scores[0], expected)


def test_coca_generate_keeps_provided_prompt_and_trims_common_padding():
    pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    image = torch.randn(2, 3, 64, 64)

    prompt = torch.tensor([[5, 6], [7, 8]])
    out = model.generate(image, text=prompt, generation_type='top_k', seq_len=8, min_seq_len=3)
    assert torch.equal(out[:, :2], prompt)

    padded = torch.tensor([[5, 6, 0, 0], [7, 8, 0, 0]])
    valid = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=torch.bool)
    out = model.generate(
        image,
        text=padded,
        text_valid=valid,
        generation_type='top_k',
        seq_len=8,
        min_seq_len=3,
    )
    assert torch.equal(out[:, :2], prompt)


def test_coca_generate_rejects_variable_length_padded_prompts():
    pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    padded = torch.tensor([[5, 6, 0], [7, 0, 0]])
    valid = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    with pytest.raises(ValueError, match="same valid length"):
        model.generate(
            torch.randn(2, 3, 64, 64),
            text=padded,
            text_valid=valid,
            generation_type='top_k',
            seq_len=8,
            min_seq_len=3,
        )


def test_coca_generate_validates_requested_lengths():
    pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    image = torch.randn(2, 3, 64, 64)
    with pytest.raises(ValueError, match="max_seq_len"):
        model.generate(image, generation_type='top_k', seq_len=8, max_seq_len=4, min_seq_len=3)
    with pytest.raises(ValueError, match="context_length"):
        model.generate(image, generation_type='top_k', seq_len=20, min_seq_len=3)


def test_coca_generate_copies_generation_config_and_fills_special_ids():
    transformers = pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    config = transformers.GenerationConfig(
        max_length=8,
        min_length=3,
        do_sample=True,
        top_k=1,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        use_cache=True,
    )
    out = model.generate(torch.randn(2, 3, 64, 64), generation_config=config)
    assert out.shape[0] == 2 and out.shape[1] <= 8
    assert config.bos_token_id is None
    assert config.eos_token_id is None
    assert config.pad_token_id is None
    assert config.use_cache is True


def test_coca_top_p_uses_full_vocabulary(monkeypatch):
    pytest.importorskip('transformers')
    model = _tiny_coca(bos_id=1, eos_id=2).eval()
    image = torch.randn(1, 3, 64, 64)
    prompt = torch.tensor([[1, 8, 9]])
    with torch.no_grad():
        expected = model(image, prompt)['logits'][:, -1].softmax(dim=-1)

    # At p=1 all 64 tokens should reach the sampler, including the last 14 by rank.
    sampled = []
    multinomial = torch.multinomial

    def record(probs, *args, **kwargs):
        sampled.append(probs)
        return multinomial(probs, *args, **kwargs)

    monkeypatch.setattr(torch, 'multinomial', record)
    model.generate(image, text=prompt, generation_type='top_p', top_p=1., seq_len=4, min_seq_len=1)
    torch.testing.assert_close(sampled[0], expected)


def test_coca_generate_seq_len_includes_prompt_at_transformers_default_length():
    pytest.importorskip('transformers')
    model = _tiny_coca(bos_id=1, eos_id=2, context_length=32).eval()
    image = torch.randn(1, 3, 64, 64)
    prompt = torch.tensor([[1, 8, 9]])
    output = model.generate(
        image, text=prompt, generation_type='top_k', top_k=1,
        seq_len=20, min_seq_len=19, fixed_output_length=True,
    )
    assert output.shape == (1, 20)
    assert torch.equal(output[:, :3], prompt)


def test_coca_generate_uses_seq_len_when_generation_config_has_no_length():
    transformers = pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    config = transformers.GenerationConfig(max_length=None)
    out = model.generate(torch.randn(2, 3, 64, 64), seq_len=6, fixed_output_length=True, generation_config=config)
    assert out.shape == (2, 6)


def test_coca_generate_honors_max_new_tokens_from_generation_config():
    transformers = pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    prompt = torch.tensor([[5, 6], [7, 8]])
    config = transformers.GenerationConfig(
        max_new_tokens=2,
        do_sample=True,
        top_k=1,
    )

    out = model.generate(
        torch.randn(2, 3, 64, 64),
        text=prompt,
        seq_len=3,
        min_seq_len=5,
        fixed_output_length=True,
        generation_config=config,
    )

    assert out.shape == (2, 4)
    assert torch.equal(out[:, :2], prompt)


@pytest.mark.parametrize('with_prompt', [False, True])
def test_coca_generate_uses_config_special_ids(with_prompt):
    transformers = pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    bos_id, pad_id = 4, 5
    config = transformers.GenerationConfig(
        max_length=6,
        bos_token_id=bos_id,
        eos_token_id=7,
        pad_token_id=pad_id,
        forced_bos_token_id=7,  # End immediately, so fixed-length padding is exercised.
    )
    original_config = config.to_dict()
    prompt = torch.tensor([[11], [12]]) if with_prompt else None

    out = model.generate(
        torch.randn(2, 3, 64, 64),
        text=prompt,
        generation_config=config,
        fixed_output_length=True,
    )

    expected = torch.tensor([
        [11 if with_prompt else bos_id, 7, pad_id, pad_id, pad_id, pad_id],
        [12 if with_prompt else bos_id, 7, pad_id, pad_id, pad_id, pad_id],
    ])
    assert torch.equal(out, expected)
    assert config.to_dict() == original_config


@pytest.mark.parametrize('fixed_output_length', [False, True])
def test_coca_generate_preserves_structured_output(fixed_output_length):
    transformers = pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    config = transformers.GenerationConfig(
        max_length=5,
        eos_token_id=7,
        forced_bos_token_id=7,  # Stop on the first step.
        pad_token_id=5,
        return_dict_in_generate=True,
        output_scores=True,
    )

    out = model.generate(
        torch.randn(1, 3, 64, 64),
        text=torch.tensor([11]),
        generation_config=config,
        fixed_output_length=fixed_output_length,
    )

    expected = torch.tensor([[11, 7, 5, 5, 5]] if fixed_output_length else [[11, 7]])
    assert torch.equal(out.sequences, expected)
    assert out['sequences'] is out.sequences
    assert len(out.scores) == 1 and out.scores[0].shape == (1, 64)


def test_coca_generate_validates_effective_max_new_tokens_length():
    transformers = pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    config = transformers.GenerationConfig(max_new_tokens=15, do_sample=True, top_k=1)

    with pytest.raises(ValueError, match='context_length'):
        model.generate(
            torch.randn(2, 3, 64, 64),
            text=torch.tensor([[5, 6], [7, 8]]),
            generation_config=config,
        )


def test_coca_generate_custom_max_length_is_independent_of_legacy_seq_len():
    transformers = pytest.importorskip('transformers')
    model = _tiny_modern_coca().eval()
    prompt = torch.tensor([[3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14]])
    config = transformers.GenerationConfig(max_length=8, do_sample=True, top_k=1)

    out = model.generate(
        torch.randn(2, 3, 64, 64),
        text=prompt,
        seq_len=4,
        min_seq_len=5,
        generation_config=config,
    )

    assert out.shape[1] <= 8
    assert torch.equal(out[:, :6], prompt)


def test_create_task_dispatch_coca2():
    from open_clip.task import CoCaTask

    model = _tiny_modern_coca()
    args = types.SimpleNamespace(
        model='coca2-moderntext_ViT-B-32', distill=False, siglip=False, local_loss=False,
        gather_with_grad=False, rank=0, world_size=1,
        coca_caption_loss_weight=1.0, coca_contrastive_loss_weight=1.0,
        loss_dist_impl=None, horovod=False,
    )
    task = open_clip.create_task(args, model=model)
    assert isinstance(task, CoCaTask)
