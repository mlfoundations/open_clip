"""Parity, validation, factory, and CLI tests for attn_backend support across OpenCLIP."""
from copy import deepcopy
from dataclasses import is_dataclass
import inspect

import pytest
import torch

import open_clip
from open_clip.attention import (
    AttnBackendCfg,
    CrossAttnMask,
    VarlenMeta,
    build_packed_prefix_lm_block_mask,
    build_prefix_lm_block_mask,
    cross_attention,
    flex_supported,
    has_flex,
    has_varlen,
    parse_attn_backend_cfg,
    prepare_cross_attn,
    resolve_attn_backend,
    self_attention,
)
from open_clip.clap_model import CLAP
from open_clip.coca_model import CoCa
from open_clip.mammut_model import MaMMUT
from open_clip.model import CLIPTextCfg, CustomTextCLIP, _build_text_tower
from open_clip.naflex_genlap_model import NaFlexGenLap
from open_clip.naflex_genlip_model import (
    NaFlexGenLip,
    build_packed_prefix_lm_mask,
    build_prefix_lm_mask,
)
from open_clip_train.params import parse_args

_CUDA = torch.cuda.is_available()
_DEV = torch.device('cuda' if _CUDA else 'cpu')
try:
    import timm
    _HAS_TIMM_ATTN_BACKEND = hasattr(timm.layers, 'AttentionFlex')
except ImportError:
    timm = None
    _HAS_TIMM_ATTN_BACKEND = False


def _timm_backend_or_sdpa(backend: str) -> str:
    """Use ``backend`` on timm towers when installed timm supports AttentionFlex, else keep vision on SDPA."""
    if backend in ('varlen', 'flex') and not _HAS_TIMM_ATTN_BACKEND:
        return 'sdpa'
    return backend


def _needs_backend(backend: str):
    if backend == 'flex' and not has_flex:
        pytest.skip('flex_attention requires PyTorch >= 2.6')
    if backend == 'varlen' and (not has_varlen or not _CUDA):
        pytest.skip('varlen_attn requires CUDA and PyTorch >= 2.11')


def _make_naflex_image(
        batch_size: int = 2,
        max_patches: int = 32,
        patch_size: int = 16,
        in_chans: int = 3,
        valid_lens=(32, 19),
        device=_DEV,
        dtype=torch.float32,
):
    torch.manual_seed(0)
    patch_dim = patch_size * patch_size * in_chans
    patches = torch.randn(batch_size, max_patches, patch_dim, device=device, dtype=dtype)
    coord = torch.zeros(batch_size, max_patches, 2, device=device, dtype=torch.long)
    valid = torch.zeros(batch_size, max_patches, device=device, dtype=torch.bool)
    for b, n in enumerate(valid_lens):
        valid[b, :n] = True
        idx = torch.arange(n, device=device)
        coord[b, :n, 0] = idx // 8
        coord[b, :n, 1] = idx % 8
    return {'patches': patches, 'patch_coord': coord, 'patch_valid': valid}


def _make_naflex_audio(
        batch_size: int = 2,
        max_patches: int = 32,
        patch_dim: int = 64 * 4,
        valid_lens=(32, 17),
        device=_DEV,
        dtype=torch.float32,
):
    torch.manual_seed(1)
    patches = torch.randn(batch_size, max_patches, patch_dim, device=device, dtype=dtype)
    coord = torch.zeros(batch_size, max_patches, 2, device=device, dtype=torch.long)
    valid = torch.zeros(batch_size, max_patches, device=device, dtype=torch.bool)
    for b, n in enumerate(valid_lens):
        valid[b, :n] = True
        coord[b, :n, 1] = torch.arange(n, device=device)
    return {'patches': patches, 'patch_coord': coord, 'patch_valid': valid}


# ---------------------------------------------------------------------------------------------------------------------
# 1. Core attention primitives
# ---------------------------------------------------------------------------------------------------------------------
def test_resolve_attn_backend_validation():
    assert resolve_attn_backend(None) == 'sdpa'
    assert resolve_attn_backend('auto') == 'sdpa'
    assert resolve_attn_backend('eager') == 'eager'
    assert resolve_attn_backend('sdpa') == 'sdpa'
    with pytest.raises(ValueError, match="Unknown attn_backend"):
        resolve_attn_backend('bogus')
    with pytest.raises(ValueError, match="not supported"):
        resolve_attn_backend('varlen', supported=('eager', 'sdpa', 'flex'))


def test_mask_wrappers_not_dataclasses():
    # Plain classes (not dataclasses) so FSDP2 input casting does not copy and drop cached masks.
    assert not is_dataclass(CrossAttnMask)
    assert not is_dataclass(VarlenMeta)


def _eval_block_mask(block_mask, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
    b = torch.arange(batch_size, device=device)[:, None, None, None]
    h = torch.zeros(1, device=device, dtype=torch.long)
    q = torch.arange(seq_len, device=device)[None, None, :, None]
    kv = torch.arange(seq_len, device=device)[None, None, None, :]
    return block_mask.mask_mod(b, h, q, kv)


@pytest.mark.parametrize('backend', ['eager', 'flex'])
def test_prefix_lm_block_mask_parity(backend):
    _needs_backend(backend)
    dev = _DEV
    dtype = torch.bfloat16 if _CUDA else torch.float32
    torch.manual_seed(2)
    B, H, P, L, D = 2, 4, 24, 16, 32
    S = P + L
    q = torch.randn(B, H, S, D, device=dev, dtype=dtype)
    k = torch.randn(B, H, S, D, device=dev, dtype=dtype)
    v = torch.randn(B, H, S, D, device=dev, dtype=dtype)
    pv = torch.zeros(B, P, device=dev, dtype=torch.bool)
    pv[0, :20] = True
    pv[1, :13] = True
    tv = torch.zeros(B, L, device=dev, dtype=torch.bool)
    tv[0, :12] = True
    tv[1, :7] = True

    ref_mask = build_prefix_lm_mask(pv, tv)
    ref = self_attention(q, k, v, attn_mask=ref_mask, backend='sdpa')

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    if backend == 'flex':
        mask = build_prefix_lm_block_mask(torch.cat([pv, tv], dim=1), P)
        assert torch.equal(_eval_block_mask(mask, B, S, dev), ref_mask)
        if not flex_supported(q):
            return
    else:
        mask = ref_mask
    out = self_attention(q, k, v, attn_mask=mask, backend=backend)

    assert torch.allclose(out, ref, atol=tol, rtol=tol)


def test_packed_prefix_lm_block_mask_parity():
    _needs_backend('flex')
    dev = _DEV
    dtype = torch.bfloat16 if _CUDA else torch.float32
    torch.manual_seed(3)
    B, H, T, D = 3, 4, 40, 32
    k_lens = torch.tensor([18, 11, 25], device=dev, dtype=torch.long)
    m_lens = torch.tensor([14, 9, 15], device=dev, dtype=torch.long)
    cols = torch.arange(T, device=dev)
    prefix_dst = cols[None, :] < k_lens[:, None]
    text_dst = (cols[None, :] >= k_lens[:, None]) & (cols[None, :] < (k_lens + m_lens)[:, None])

    q = torch.randn(B, H, T, D, device=dev, dtype=dtype)
    k = torch.randn(B, H, T, D, device=dev, dtype=dtype)
    v = torch.randn(B, H, T, D, device=dev, dtype=dtype)

    ref_mask = build_packed_prefix_lm_mask(prefix_dst, text_dst)
    ref = self_attention(q, k, v, attn_mask=ref_mask, backend='sdpa')

    block_mask = build_packed_prefix_lm_block_mask(k_lens, m_lens, T)
    assert torch.equal(_eval_block_mask(block_mask, B, T, dev), ref_mask)
    if not flex_supported(q):
        return
    out = self_attention(q, k, v, attn_mask=block_mask, backend='flex')

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(out, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize('backend', ['eager', 'varlen', 'flex'])
def test_cross_attention_backends_parity_and_all_invalid_guard(backend):
    _needs_backend(backend)
    dev = torch.device('cuda') if backend == 'varlen' else _DEV
    dtype = torch.bfloat16 if dev.type == 'cuda' else torch.float32
    torch.manual_seed(4)
    B, H, T, S, D = 3, 4, 15, 28, 32
    q = torch.randn(B, H, T, D, device=dev, dtype=dtype)
    ctx = torch.randn(B, S, H * D, device=dev, dtype=dtype)
    # Include an all-False row to test the all-invalid guard across all backends
    valid = torch.zeros(B, S, device=dev, dtype=torch.bool)
    valid[0, :20] = True
    valid[1, :9] = True

    ctx_ref, mask_ref = prepare_cross_attn(ctx, valid, 'sdpa')
    k_ref = ctx_ref.view(B, S, H, D).transpose(1, 2)
    ref = cross_attention(q, k_ref, k_ref, mask_ref)

    ctx_b, mask_b = prepare_cross_attn(ctx, valid, backend)
    kb = ctx_b.shape[0]
    k_b = ctx_b.view(kb, -1, H, D).transpose(1, 2)
    out = cross_attention(q, k_b, k_b, mask_b)

    assert torch.isfinite(out).all()
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(out, ref, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------------------------------------------------
# 2. GenLIP & GenLAP (block & packed, in-fusion, drop_path, encoder-only, backward)
# ---------------------------------------------------------------------------------------------------------------------
def _tiny_genlip_cfg(pack_prefix=False, prefix_layers=0, prefix_routing='mask', drop_path_rate=0.0, attn_backend='sdpa'):
    return dict(
        embed_dim=64,
        vision_cfg=dict(image_size=64, patch_size=16, in_chans=3),
        text_cfg=dict(vocab_size=128, context_length=24, pad_id=0, bos_id=1, eos_id=2),
        genlip_cfg=dict(
            width=64,
            depth=2,
            num_heads=4,
            intermediate_size=128,
            text_embed_dim=64,
            mrope_section=(2, 3, 3),
            drop_path_rate=drop_path_rate,
            pack_prefix=pack_prefix,
            prefix_layers=prefix_layers,
            prefix_ffn_size=32 if prefix_layers else 0,
            prefix_routing=prefix_routing,
            attn_backend=attn_backend,
        ),
    )


@pytest.mark.parametrize('pack_prefix', [False, True])
@pytest.mark.parametrize('prefix_layers,prefix_routing', [(0, 'mask'), (1, 'mask'), (1, 'gather')])
@pytest.mark.parametrize('backend', ['eager', 'flex'])
def test_genlip_attn_backend_parity(pack_prefix, prefix_layers, prefix_routing, backend):
    _needs_backend(backend)
    if not pack_prefix and prefix_routing == 'gather':
        pytest.skip('gather routing is only used with pack_prefix=True')
    dev = _DEV
    dtype = torch.bfloat16 if _CUDA else torch.float32

    torch.manual_seed(10)
    ref_model = NaFlexGenLip(**_tiny_genlip_cfg(
        pack_prefix=pack_prefix, prefix_layers=prefix_layers, prefix_routing=prefix_routing,
        drop_path_rate=0.1, attn_backend='sdpa',
    )).to(dev, dtype=dtype).eval()

    model = NaFlexGenLip(**_tiny_genlip_cfg(
        pack_prefix=pack_prefix, prefix_layers=prefix_layers, prefix_routing=prefix_routing,
        drop_path_rate=0.1, attn_backend=backend,
    )).to(dev, dtype=dtype).eval()
    model.load_state_dict(ref_model.state_dict())

    img = _make_naflex_image(batch_size=2, max_patches=20, patch_size=16, valid_lens=(17, 11), device=dev, dtype=dtype)
    text = torch.randint(3, 120, (2, 14), device=dev)
    text[0, 10:] = 0
    text[1, 6:] = 0

    tol = 3e-2 if dtype == torch.bfloat16 else 1e-4

    # Encoder-only bidirectional pass
    feat_ref = ref_model.encode_image(img)
    feat_out = model.encode_image(img)
    assert torch.allclose(feat_out, feat_ref, atol=tol, rtol=tol)

    # Generative logits pass (always block layout when compute_loss=False)
    logits_ref = ref_model(img, text, compute_loss=False)['logits']
    logits_out = model(img, text, compute_loss=False)['logits']
    assert torch.allclose(logits_out, logits_ref, atol=tol, rtol=tol)

    # Generative fused loss + backward
    ref_model.zero_grad()
    model.zero_grad()
    loss_ref = ref_model(img, text, compute_loss=True)['caption_loss_ce']
    loss_out = model(img, text, compute_loss=True)['caption_loss_ce']
    assert torch.allclose(loss_out, loss_ref, atol=tol, rtol=tol)
    loss_ref.backward()
    loss_out.backward()
    for (n, p_ref), (_, p_out) in zip(ref_model.named_parameters(), model.named_parameters()):
        if p_ref.grad is not None:
            assert p_out.grad is not None, f'missing grad for {n}'
            assert torch.isfinite(p_out.grad).all(), f'non-finite grad for {n}'


@pytest.mark.parametrize('pack_prefix', [False, True])
def test_genlap_flex_parity_and_runtime_switch(pack_prefix):
    _needs_backend('flex')
    dev = _DEV
    dtype = torch.bfloat16 if _CUDA else torch.float32
    cfg = dict(
        embed_dim=64,
        audio_naflex_cfg=dict(n_mels=64, patch_freq=64, patch_time=4, in_chans=1),
        text_cfg=dict(vocab_size=128, context_length=24, pad_id=0, bos_id=1, eos_id=2),
        genlap_cfg=dict(
            width=64, depth=2, num_heads=4, intermediate_size=128, text_embed_dim=64,
            mrope_section=(2, 3, 3), drop_path_rate=0.1, pack_prefix=pack_prefix, attn_backend='sdpa',
        ),
    )
    torch.manual_seed(11)
    model = NaFlexGenLap(**cfg).to(dev, dtype=dtype).eval()
    audio = _make_naflex_audio(batch_size=2, max_patches=24, patch_dim=64 * 4, valid_lens=(21, 13), device=dev, dtype=dtype)
    text = torch.randint(3, 120, (2, 12), device=dev)
    text[1, 7:] = 0

    tol = 3e-2 if dtype == torch.bfloat16 else 1e-4
    with torch.no_grad():
        enc_sdpa = model.encode_audio(audio)
        loss_sdpa = model(audio, text, compute_loss=True)['caption_loss_ce']
        model.set_attn_backend('flex')
        assert model.trunk.attn_backend == 'flex'
        enc_flex = model.encode_audio(audio)
        loss_flex = model(audio, text, compute_loss=True)['caption_loss_ce']
    assert torch.allclose(enc_flex, enc_sdpa, atol=tol, rtol=tol)
    assert torch.allclose(loss_flex, loss_sdpa, atol=tol, rtol=tol)


def test_genlip_genlap_reject_varlen():
    with pytest.raises(ValueError, match="not supported"):
        NaFlexGenLip(**_tiny_genlip_cfg(attn_backend='varlen'))
    model = NaFlexGenLip(**_tiny_genlip_cfg(attn_backend='sdpa'))
    with pytest.raises(ValueError, match="not supported"):
        model.set_attn_backend('varlen')


# ---------------------------------------------------------------------------------------------------------------------
# 3. ModernTextTransformer (bidirectional w/ reg_tokens & value_residual)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('backend', ['eager', 'varlen', 'flex'])
def test_modern_text_bidirectional_attn_backends_parity(backend):
    _needs_backend(backend)
    dev = torch.device('cuda') if backend == 'varlen' else _DEV
    dtype = torch.bfloat16 if dev.type == 'cuda' else torch.float32

    cfg_sdpa = CLIPTextCfg(
        text_arch='modern', context_length=32, variable_text=True, vocab_size=128,
        pad_id=0, eos_id=2, width=64, heads=4, layers=2, mlp_ratio=2.0,
        pool_type='mean', attention_mode='bidirectional', pos_embed='rope',
        mlp_type='swiglu', norm_type='rmsnorm', qk_norm=True, attn_gated=True,
        reg_tokens=2, value_residual=True, attn_backend='sdpa',
    )
    torch.manual_seed(12)
    ref = _build_text_tower(64, cfg_sdpa).to(dev, dtype=dtype).eval()
    mod = _build_text_tower(64, cfg_sdpa).to(dev, dtype=dtype).eval()
    mod.load_state_dict(ref.state_dict())
    mod.set_attn_backend(backend)

    text = torch.randint(3, 120, (3, 24), device=dev)
    text[0, 18:] = 0
    text[1, 9:] = 0
    text[2, :] = 0  # all-pad row guarded

    tol = 3e-2 if dtype == torch.bfloat16 else 1e-4
    with torch.no_grad():
        out_ref = ref(text)
        out_b = mod(text)
        inter_ref = ref.forward_intermediates(text, indices=1)
        inter_b = mod.forward_intermediates(text, indices=1)
    assert torch.allclose(out_b, out_ref, atol=tol, rtol=tol)
    assert torch.allclose(inter_b['text_features'], inter_ref['text_features'], atol=tol, rtol=tol)


@pytest.mark.skipif(not _CUDA, reason='causal varlen ModernText test requires CUDA')
@pytest.mark.parametrize('pool_type', ['eos', 'mean', 'map'])
def test_modern_text_causal_varlen_parity_and_guards(pool_type):
    _needs_backend('varlen')
    dev = torch.device('cuda')
    cfg = CLIPTextCfg(
        text_arch='modern', context_length=32, variable_text=True, vocab_size=128,
        pad_id=0, eos_id=2, width=64, heads=4, layers=2, mlp_ratio=2.0,
        pool_type=pool_type, attention_mode='causal', pos_embed='rope',
        mlp_type='swiglu', norm_type='rmsnorm', qk_norm=True, attn_gated=True,
        reg_tokens=2, value_residual=True, attn_backend='sdpa',
    )
    torch.manual_seed(19)
    ref = _build_text_tower(64, cfg).to(dev).train()
    mod = _build_text_tower(64, cfg).to(dev).train()
    mod.load_state_dict(ref.state_dict())
    mod.set_attn_backend('varlen')

    text = torch.randint(3, 120, (3, 24), device=dev)
    text[0, 17] = 2
    text[0, 18:] = 0
    text[1, 8] = 2
    text[1, 9:] = 0
    text[2, :] = 0  # all-pad row guarded

    # Confirm varlen actually packs in causal mode (and flex stays on fused causal SDPA fast path)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        is_c, mask_v, _ = mod._attn_inputs(text, torch.float32, num_prefix=mod.num_reg)
    assert is_c and isinstance(mask_v, VarlenMeta)
    assert mask_v.cu_seqlens[-1].item() == (18 + 2) + (9 + 2) + (1 + 2)

    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out_ref = ref(text)
        out_v = mod(text)
        out_v.sum().backward()
        inter_ref = ref.forward_intermediates(text, indices=1)
        inter_v = mod.forward_intermediates(text, indices=1)
    torch.testing.assert_close(out_v.float(), out_ref.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(
        inter_v['text_features'].float(), inter_ref['text_features'].float(), atol=5e-2, rtol=5e-2,
    )
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters())

    if has_flex:
        mod.set_attn_backend('flex')
        is_c_f, mask_f, _ = mod._attn_inputs(text, torch.bfloat16, num_prefix=mod.num_reg)
        assert is_c_f and mask_f is None

    # Guard: pad_id == eos_id or pad_id is None without explicit attention_mask stays on causal SDPA
    if pool_type == 'mean':
        for pad_id in (2, None):
            cfg_guard = CLIPTextCfg(
                text_arch='modern', context_length=32, variable_text=True, vocab_size=128,
                pad_id=pad_id, eos_id=2, freeze_pad_embed=False, width=64, heads=4, layers=2, mlp_ratio=2.0,
                pool_type='mean', attention_mode='causal', pos_embed='rope',
                mlp_type='swiglu', norm_type='rmsnorm', qk_norm=True, attn_backend='varlen',
            )
            m_guard = _build_text_tower(64, cfg_guard).to(dev).eval()
            t_guard = torch.randint(3, 120, (2, 16), device=dev)
            t_guard[0, 10:] = 2
            t_guard[1, 6:] = 2
            is_c_g, mask_g, _ = m_guard._attn_inputs(t_guard, torch.bfloat16)
            assert is_c_g and mask_g is None


@pytest.mark.skipif(not _CUDA, reason='causal varlen SimpleTokenizer regression requires CUDA')
def test_coca2_simple_tokenizer_causal_varlen_preserves_id_zero():
    """SimpleTokenizer uses id 0 for both '!' and padding: causal varlen must not drop id 0 when
    no explicit validity mask is supplied, and must pack cleanly when the length mask is passed."""
    _needs_backend('varlen')
    dev = torch.device('cuda')
    tok = open_clip.get_tokenizer('coca2-moderntext_ViT-B-32')
    ids, mask = tok(['Look!👀', 'a cat'], output_mask=True)
    assert (ids[0] == 0).any() and mask[0, (ids[0] == 0).nonzero(as_tuple=True)[0][0]].item()  # '!' is id 0 and valid
    ids, mask = ids.to(dev), mask.to(dev)

    torch.manual_seed(29)
    ref = open_clip.create_model('coca2-moderntext_ViT-B-32', precision='bf16', device=dev).eval()
    mod = open_clip.create_model(
        'coca2-moderntext_ViT-B-32', precision='bf16', device=dev, attn_backend='varlen',
    ).eval()
    mod.load_state_dict(ref.state_dict())

    # Without explicit mask: ambiguous id-0 fill must stay on causal SDPA (no VarlenMeta)
    is_c, attn_mask_no, _ = mod.text._attn_inputs(ids, torch.bfloat16)
    assert is_c and attn_mask_no is None

    # With explicit mask: causal varlen packs all 5 tokens of 'Look!👀' (including id 0)
    is_c, attn_mask_yes, _ = mod.text._attn_inputs(ids, torch.bfloat16, attention_mask=mask)
    assert is_c and isinstance(attn_mask_yes, VarlenMeta)
    assert attn_mask_yes.cu_seqlens[1].item() == int(mask[0].sum().item())

    with torch.no_grad():
        emb_ref = ref.encode_text(ids)
        emb_no_mask = mod.encode_text(ids)
        emb_with_mask = mod.encode_text(ids, text_valid=mask)
    cos_no_mask = torch.nn.functional.cosine_similarity(emb_no_mask.float(), emb_ref.float(), dim=-1)
    cos_with_mask = torch.nn.functional.cosine_similarity(emb_with_mask.float(), emb_ref.float(), dim=-1)
    assert (cos_no_mask > 0.999).all(), f"Unexpected cosine sim without mask: {cos_no_mask}"
    assert (cos_with_mask > 0.999).all(), f"Unexpected cosine sim with mask: {cos_with_mask}"


# ---------------------------------------------------------------------------------------------------------------------
# 4. NaFlex MaMMUT (classic MultimodalDecoder AND modern ModernMultimodalDecoder)
# ---------------------------------------------------------------------------------------------------------------------
def _tiny_naflex_mammut_cfg(text_arch='clip', vision_backend='sdpa', self_backend='sdpa', cross_backend='sdpa'):
    mm_cfg = dict(
        text_arch=text_arch,
        context_length=24,
        vocab_size=128,
        width=64,
        heads=4,
        layers=2,
        cross_attn_ratio=1,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        cross_attn_backend=cross_backend,
    )
    if text_arch == 'modern':
        mm_cfg.update(dict(
            pool_type='mean', pos_embed='rope', mlp_type='swiglu', norm_type='rmsnorm',
            qk_norm=True, attn_gated=True, attn_backend=self_backend,
        ))
    return dict(
        embed_dim=64,
        vision_cfg=dict(
            image_size=64,
            image_seq_len=32,
            timm_model_name='naflexvit_base_patch16_gap',
            timm_model_pretrained=False,
            timm_pool='avg',
            timm_proj='linear',
            output_tokens=True,
            attn_backend=vision_backend,
            timm_model_kwargs=dict(embed_dim=64, depth=2, num_heads=4, mlp_ratio=2.0),
        ),
        multimodal_cfg=mm_cfg,
    )


@pytest.mark.parametrize('text_arch', ['clip', 'modern'])
@pytest.mark.parametrize('backend', ['eager', 'varlen', 'flex'])
def test_naflex_mammut_attn_backends_parity(text_arch, backend):
    _needs_backend(backend)
    dev = torch.device('cuda') if backend == 'varlen' else _DEV
    dtype = torch.bfloat16 if backend == 'varlen' else torch.float32

    torch.manual_seed(13)
    ref = MaMMUT(**_tiny_naflex_mammut_cfg(text_arch=text_arch)).to(dev, dtype=dtype).eval()
    model = MaMMUT(**_tiny_naflex_mammut_cfg(
        text_arch=text_arch,
        vision_backend=_timm_backend_or_sdpa(backend),
        self_backend=backend,
        cross_backend=backend,
    )).to(dev, dtype=dtype).eval()
    model.load_state_dict(ref.state_dict())

    img = _make_naflex_image(batch_size=2, max_patches=24, patch_size=16, valid_lens=(20, 13), device=dev, dtype=dtype)
    text = torch.randint(3, 120, (2, 16), device=dev)
    text[0, 12:] = 0
    text[1, 8:] = 0
    labels = text[:, 1:].clone()
    labels[labels == 0] = -100

    tol = 8e-2 if dtype == torch.bfloat16 else 1e-4
    out_ref = ref(image=img, text=text)
    out_b = model(image=img, text=text)
    assert torch.allclose(out_b['image_features'], out_ref['image_features'], atol=tol, rtol=tol)
    assert torch.allclose(out_b['text_features'], out_ref['text_features'], atol=tol, rtol=tol)
    assert torch.allclose(out_b['logits'], out_ref['logits'], atol=tol, rtol=tol)

    # Fused caption loss + backward pass
    loss_ref = ref(image=img, text=text, labels=labels)['caption_loss_ce']
    loss_b = model(image=img, text=text, labels=labels)['caption_loss_ce']
    assert torch.allclose(loss_b, loss_ref, atol=tol, rtol=tol)
    loss_b.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


# ---------------------------------------------------------------------------------------------------------------------
# 5. NaFlex CoCa2 (AttentionalPooler + ModernMultimodalTransformer + NaFlexVit)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('backend', ['eager', 'varlen', 'flex'])
def test_naflex_coca2_attn_backends_parity(backend):
    _needs_backend(backend)
    dev = torch.device('cuda') if backend == 'varlen' else _DEV
    dtype = torch.bfloat16 if backend == 'varlen' else torch.float32

    def _cfg(b):
        return dict(
            embed_dim=64,
            vision_cfg=dict(
                image_size=64, image_seq_len=24,
                timm_model_name='naflexvit_base_patch16_gap', timm_model_pretrained=False,
                timm_pool='avg', timm_proj='linear', output_tokens=True,
                attentional_pool='parallel', attn_pooler_queries=16, attn_pooler_heads=4,
                attn_backend=_timm_backend_or_sdpa(b),
                timm_model_kwargs=dict(embed_dim=64, depth=2, num_heads=4, mlp_ratio=2.0),
            ),
            text_cfg=dict(
                text_arch='modern', context_length=24, variable_text=True, vocab_size=128,
                pad_id=0, bos_id=1, eos_id=2, width=64, heads=4, layers=2,
                pool_type='mean', attention_mode='causal', pos_embed='rope',
                mlp_type='swiglu', norm_type='rmsnorm', qk_norm=True, attn_gated=True,
                output_tokens=True, attn_backend=b,
            ),
            multimodal_cfg=dict(
                text_arch='modern', context_length=24, vocab_size=128,
                pad_id=0, bos_id=1, eos_id=2, width=64, heads=4, layers=2,
                pos_embed='rope', mlp_type='swiglu', norm_type='rmsnorm',
                qk_norm=True, attn_gated=True, attn_backend=b, cross_attn_backend=b,
            ),
        )

    torch.manual_seed(14)
    ref = CoCa(**_cfg('sdpa')).to(dev, dtype=dtype).eval()
    model = CoCa(**_cfg(backend)).to(dev, dtype=dtype).eval()
    model.load_state_dict(ref.state_dict())

    img = _make_naflex_image(batch_size=2, max_patches=24, patch_size=16, valid_lens=(21, 12), device=dev, dtype=dtype)
    text = torch.randint(3, 120, (2, 14), device=dev)
    text[1, 9:] = 0

    tol = 8e-2 if dtype == torch.bfloat16 else 1e-4
    labels = text[:, 1:].clone()
    labels[labels == 0] = -100
    valid_logits = text != 0
    with torch.no_grad():
        out_ref = ref(image=img, text=text)
        out_b = model(image=img, text=text)
        loss_ref = ref(image=img, text=text, labels=labels)['caption_loss_ce']
        loss_b = model(image=img, text=text, labels=labels)['caption_loss_ce']
    assert torch.allclose(out_b['image_features'], out_ref['image_features'], atol=tol, rtol=tol)
    assert torch.allclose(out_b['text_features'], out_ref['text_features'], atol=tol, rtol=tol)
    assert torch.allclose(out_b['logits'][valid_logits], out_ref['logits'][valid_logits], atol=tol, rtol=tol)
    assert torch.allclose(loss_b, loss_ref, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------------------------------------------------
# 6. NaFlexCLAP (timm NaFlexVit audio + bidirectional ModernTextTransformer)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('backend', ['eager', 'varlen', 'flex'])
def test_naflex_clap_attn_backends_parity(backend):
    _needs_backend(backend)
    dev = torch.device('cuda') if backend == 'varlen' else _DEV
    dtype = torch.bfloat16 if dev.type == 'cuda' else torch.float32

    def _cfg(b):
        return dict(
            embed_dim=64,
            audio_cfg=dict(
                model_type='naflexvit', mel_bins=64, patch_freq=64, patch_time=4, in_chans=1,
                rope_type='axial', attn_backend=_timm_backend_or_sdpa(b),
                naflexvit_cfg=dict(embed_dim=64, depth=2, num_heads=4, mlp_ratio=2.0),
            ),
            text_cfg=dict(
                text_arch='modern', context_length=24, variable_text=True, vocab_size=128,
                pad_id=0, bos_id=1, eos_id=2, width=64, heads=4, layers=2,
                pool_type='mean', attention_mode='bidirectional', pos_embed='rope',
                mlp_type='swiglu', norm_type='rmsnorm', qk_norm=True, attn_gated=True,
                attn_backend=b,
            ),
            output_dict=True,
        )

    torch.manual_seed(15)
    ref = CLAP(**_cfg('sdpa')).to(dev, dtype=dtype).eval()
    model = CLAP(**_cfg(backend)).to(dev, dtype=dtype).eval()
    model.load_state_dict(ref.state_dict())

    audio = _make_naflex_audio(batch_size=2, max_patches=24, patch_dim=64 * 4, valid_lens=(22, 11), device=dev, dtype=dtype)
    text = torch.randint(3, 120, (2, 16), device=dev)
    text[0, 12:] = 0
    text[1, 7:] = 0

    tol = 4e-2 if dtype == torch.bfloat16 else 1e-4
    with torch.no_grad():
        out_ref = ref(audio=audio, text=text)
        out_b = model(audio=audio, text=text)
    assert torch.allclose(out_b['audio_features'], out_ref['audio_features'], atol=tol, rtol=tol)
    assert torch.allclose(out_b['text_features'], out_ref['text_features'], atol=tol, rtol=tol)


# ---------------------------------------------------------------------------------------------------------------------
# 7. Factory overrides, precedence, force_naflex_vision ordering, and CLI flags
# ---------------------------------------------------------------------------------------------------------------------
def test_factory_global_and_per_role_overrides():
    _needs_backend('flex')

    # GenLIP: global -> trunk
    genlip = open_clip.create_model('naflexgenlip_test', attn_backend='flex')
    assert genlip.trunk.attn_backend == 'flex'

    # GenLAP: dict / AttnBackendCfg per-role override takes precedence over default
    genlap = open_clip.create_model('naflexgenlap_test_1d', attn_backend={'default': 'sdpa', 'self': 'flex'})
    assert genlap.trunk.attn_backend == 'flex'
    genlap.set_attn_backend(AttnBackendCfg(self='sdpa'))
    assert genlap.trunk.attn_backend == 'sdpa'

    # MaMMUT: global sets supported towers + decoder; per-role overrides each independently
    if has_varlen:
        mammut = open_clip.create_model(
            'mammut2-naflex_ViT-B-16',
            attn_backend=AttnBackendCfg(default='varlen', cross='flex'),
        )
        assert mammut.text.cross_attn_backend == 'flex'
        if _HAS_TIMM_ATTN_BACKEND:
            assert mammut.visual.trunk.attn_backend == 'varlen'
            mammut.set_attn_backend({'vision': 'flex', 'cross': 'sdpa'})
            assert mammut.visual.trunk.attn_backend == 'flex'
            assert mammut.text.cross_attn_backend == 'sdpa'
        else:
            mammut.set_attn_backend({'cross': 'sdpa'})
            assert mammut.text.cross_attn_backend == 'sdpa'

    # CLAP: global + per-role override precedence (timm NaFlexVit audio gated on timm capability)
    if has_varlen and _HAS_TIMM_ATTN_BACKEND:
        clap = open_clip.create_model(
            'naflexclap_test',
            attn_backend={'default': 'varlen', 'audio': 'flex'},
        )
        assert clap.audio.encoder.vit.attn_backend == 'flex'

    # force_naflex_vision runs before attn_backend override
    if has_varlen and _HAS_TIMM_ATTN_BACKEND:
        vit_naflex = open_clip.create_model(
            'ViT-B-32',
            force_naflex_vision=True,
            attn_backend='varlen',
        )
        assert vit_naflex.visual.trunk.attn_backend == 'varlen'


def test_global_varlen_skips_dense_timm_vit_on_modern_mammut():
    """Global attn_backend='varlen' skips unsupported dense timm ViT while configuring the modern decoder,
    whereas explicit {'vision': 'varlen'} remains strict (both at factory creation and runtime switching)."""
    if not has_varlen:
        pytest.skip('varlen_attn requires PyTorch >= 2.11')

    from open_clip.factory import _apply_attn_backend_overrides

    base_cfg = dict(
        embed_dim=64,
        vision_cfg=dict(
            image_size=64,
            timm_model_name='vit_tiny_patch16_224',
            timm_model_pretrained=False,
            timm_pool='avg',
            timm_proj='linear',
            output_tokens=True,
            timm_model_kwargs=dict(img_size=64, embed_dim=64, depth=2, num_heads=4),
        ),
        multimodal_cfg=dict(
            text_arch='modern', context_length=24, vocab_size=128,
            width=64, heads=4, layers=2, cross_attn_ratio=1,
            pad_id=0, bos_id=1, eos_id=2,
            pool_type='mean', pos_embed='rope', mlp_type='swiglu', norm_type='rmsnorm',
            qk_norm=True, attn_gated=True,
        ),
    )

    # Factory override: global 'varlen' skips dense ViT, applies to modern MaMMUT decoder
    cfg_global = deepcopy(base_cfg)
    _apply_attn_backend_overrides(cfg_global, attn_backend='varlen')
    assert 'attn_backend' not in cfg_global['vision_cfg']
    assert cfg_global['multimodal_cfg']['attn_backend'] == 'varlen'
    assert cfg_global['multimodal_cfg']['cross_attn_backend'] == 'varlen'

    model = MaMMUT(**cfg_global)
    assert model.text.attn_backend == 'varlen'
    assert model.text.cross_attn_backend == 'varlen'

    # Runtime switching: global 'varlen' succeeds (skips dense ViT), explicit {'vision': 'varlen'} fails
    model.set_attn_backend('sdpa')
    assert model.text.attn_backend == 'sdpa'
    model.set_attn_backend('varlen')
    assert model.text.attn_backend == 'varlen'
    assert model.text.cross_attn_backend == 'varlen'
    with pytest.raises((ValueError, RuntimeError)):
        model.set_attn_backend({'vision': 'varlen'})

    # Explicit factory override {'vision': 'varlen'} remains strict
    cfg_strict = deepcopy(base_cfg)
    _apply_attn_backend_overrides(cfg_strict, attn_backend={'vision': 'varlen'})
    assert cfg_strict['vision_cfg']['attn_backend'] == 'varlen'
    with pytest.raises((ValueError, RuntimeError)):
        MaMMUT(**cfg_strict)

    # NaFlex vision with timm_drop_path=0.0 overridden by timm_model_kwargs={'drop_path_rate': 0.1}:
    # global 'varlen' must follow TimmModel.__init__ precedence (kwargs wins) and skip vision
    cfg_dp = _tiny_naflex_mammut_cfg(text_arch='modern')
    cfg_dp['vision_cfg'].pop('attn_backend', None)
    cfg_dp['multimodal_cfg'].pop('attn_backend', None)
    cfg_dp['multimodal_cfg'].pop('cross_attn_backend', None)
    cfg_dp['vision_cfg']['timm_drop_path'] = 0.0
    cfg_dp['vision_cfg']['timm_model_kwargs']['drop_path_rate'] = 0.1
    _apply_attn_backend_overrides(cfg_dp, attn_backend='varlen')
    assert 'attn_backend' not in cfg_dp['vision_cfg']
    assert cfg_dp['multimodal_cfg']['attn_backend'] == 'varlen'
    assert cfg_dp['multimodal_cfg']['cross_attn_backend'] == 'varlen'
    m_dp = MaMMUT(**cfg_dp)
    assert m_dp.text.attn_backend == 'varlen'
    assert m_dp.text.cross_attn_backend == 'varlen'


def test_runtime_flex_skips_dense_timm_vit_with_attn_drop():
    """Runtime global set_attn_backend('flex') skips a dense timm ViT with attn_drop_rate > 0
    (matching factory behavior) and still switches the modern MaMMUT decoder to flex."""
    _needs_backend('flex')
    from open_clip.factory import _apply_attn_backend_overrides

    base_cfg = dict(
        embed_dim=64,
        vision_cfg=dict(
            image_size=64,
            timm_model_name='vit_tiny_patch16_224',
            timm_model_pretrained=False,
            timm_pool='avg',
            timm_proj='linear',
            output_tokens=True,
            attn_backend='sdpa',
            timm_model_kwargs=dict(img_size=64, embed_dim=64, depth=2, num_heads=4, attn_drop_rate=0.1),
        ),
        multimodal_cfg=dict(
            text_arch='modern', context_length=24, vocab_size=128,
            width=64, heads=4, layers=2, cross_attn_ratio=1,
            pad_id=0, bos_id=1, eos_id=2,
            pool_type='mean', pos_embed='rope', mlp_type='swiglu', norm_type='rmsnorm',
            qk_norm=True, attn_gated=True,
        ),
    )

    # Factory global 'flex' leaves vision on SDPA, sets decoder to flex
    cfg_global = deepcopy(base_cfg)
    _apply_attn_backend_overrides(cfg_global, attn_backend='flex')
    assert cfg_global['vision_cfg']['attn_backend'] == 'sdpa'
    assert cfg_global['multimodal_cfg']['attn_backend'] == 'flex'
    assert cfg_global['multimodal_cfg']['cross_attn_backend'] == 'flex'

    # Starting on SDPA and switching globally to 'flex' at runtime must match factory behavior
    model = MaMMUT(**base_cfg)
    model.set_attn_backend('flex')
    assert model.text.attn_backend == 'flex'
    assert model.text.cross_attn_backend == 'flex'
    if _HAS_TIMM_ATTN_BACKEND:
        assert model.visual.trunk.blocks[0].attn.attn_backend == 'sdpa'

    # Explicit per-role {'vision': 'flex'} stays strict and raises
    with pytest.raises((ValueError, RuntimeError)):
        model.set_attn_backend({'vision': 'flex'})


def test_factory_positional_args_and_keyword_only_attn_backend():
    """Pre-existing positional argument order is preserved; attn_backend is keyword-only after weights_only."""
    for fn, expected_pos in [
        (
            open_clip.create_model,
            [
                'model_name', 'pretrained', 'load_weights', 'precision', 'device',
                'force_quick_gelu', 'force_custom_text', 'force_patch_dropout', 'force_image_size',
                'force_preprocess_cfg', 'force_context_length', 'force_naflex_vision',
                'force_naflex_patch_interp', 'pretrained_image', 'pretrained_text',
                'pretrained_image_path', 'pretrained_text_path', 'pretrained_audio_path',
                'cache_dir', 'output_dict', 'require_pretrained', 'weights_only',
            ],
        ),
        (
            open_clip.create_model_and_transforms,
            [
                'model_name', 'pretrained', 'load_weights', 'precision', 'device',
                'force_quick_gelu', 'force_custom_text', 'force_patch_dropout', 'force_image_size',
                'force_context_length', 'force_naflex_vision', 'force_naflex_patch_interp',
                'image_mean', 'image_std', 'image_interpolation', 'image_resize_mode',
                'aug_cfg', 'audio_aug_cfg', 'pretrained_image', 'pretrained_text',
                'pretrained_image_path', 'pretrained_text_path', 'pretrained_audio_path',
                'cache_dir', 'output_dict', 'weights_only',
            ],
        ),
        (
            open_clip.create_model_from_pretrained,
            [
                'model_name', 'pretrained', 'precision', 'device',
                'force_quick_gelu', 'force_custom_text', 'force_image_size', 'force_context_length',
                'force_naflex_vision', 'force_naflex_patch_interp',
                'image_mean', 'image_std', 'image_interpolation', 'image_resize_mode',
                'return_transform', 'cache_dir', 'audio_aug_cfg', 'weights_only',
            ],
        ),
    ]:
        sig = inspect.signature(fn)
        pos_names = [
            p.name for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        assert pos_names == expected_pos
        assert sig.parameters['attn_backend'].kind == inspect.Parameter.KEYWORD_ONLY


def test_factory_invalid_role_overrides():
    with pytest.raises(ValueError, match="Unknown attn_backend key"):
        parse_attn_backend_cfg({'vison': 'sdpa'})
    with pytest.raises(TypeError):
        parse_attn_backend_cfg(123)
    with pytest.raises(ValueError, match="audio"):
        open_clip.create_model('naflexgenlip_test', attn_backend={'audio': 'flex'})
    with pytest.raises(ValueError, match="vision"):
        open_clip.create_model('naflexgenlip_test', attn_backend={'vision': 'flex'})
    with pytest.raises(ValueError, match="cross"):
        open_clip.create_model('naflexgenlip_test', attn_backend={'cross': 'flex'})
    with pytest.raises(ValueError, match="cross"):
        open_clip.create_model('naflexclap_test', attn_backend={'cross': 'flex'})
    with pytest.raises(ValueError, match="no supported tower"):
        open_clip.create_model('naflexgenlip_test', attn_backend='varlen')
    with pytest.raises(ValueError, match="no supported tower"):
        open_clip.create_model('RN50', attn_backend='flex')
    with pytest.raises(ValueError, match="no supported tower"):
        open_clip.create_model('convnext_base', attn_backend='flex')
    with pytest.raises((ValueError, RuntimeError)):
        open_clip.create_model('convnext_base', attn_backend={'vision': 'flex'})


@pytest.mark.skipif(not _CUDA, reason='amp_bf16 stress tests require CUDA')
@pytest.mark.parametrize('backend', ['varlen', 'flex'])
def test_amp_bf16_grad_checkpointing_and_single_token_decode(backend):
    """Verify fp32 weights + CUDA amp_bf16 autocast + grad_checkpointing + backward across towers."""
    _needs_backend(backend)
    dev = torch.device('cuda')

    # Modern MaMMUT (vision + contrastive bidirectional self-attn + caption cross-attn)
    mammut = MaMMUT(**_tiny_naflex_mammut_cfg(
        text_arch='modern',
        vision_backend=_timm_backend_or_sdpa(backend),
        self_backend=backend,
        cross_backend=backend,
    )).to(dev).train()
    mammut.set_grad_checkpointing(True)
    img = _make_naflex_image(2, 24, 16, valid_lens=(20, 13), device=dev, dtype=torch.float32)
    text = torch.randint(3, 120, (2, 16), device=dev)
    text[0, 12:] = 0
    text[1, 8:] = 0
    labels = text[:, 1:].clone()
    labels[labels == 0] = -100
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out = mammut(image=img, text=text, labels=labels)
        loss = out['caption_loss_ce'] + out['image_features'].sum() + out['text_features'].sum()
    loss.backward()
    assert torch.isfinite(loss)

    # Single-token decode step (q_len == 1; flex falls back to SDPA, varlen handles T=1)
    mammut.eval()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        step_out = mammut(image=img, text=text[:, :1])
    assert step_out['logits'].shape == (2, 1, 128)
    assert torch.isfinite(step_out['logits']).all()

    # NaFlexCLAP (timm NaFlexVit audio + bidirectional ModernText)
    clap = CLAP(
        embed_dim=64,
        audio_cfg=dict(
            model_type='naflexvit', mel_bins=64, patch_freq=64, patch_time=4, in_chans=1,
            rope_type='axial', attn_backend=_timm_backend_or_sdpa(backend),
            naflexvit_cfg=dict(embed_dim=64, depth=2, num_heads=4, mlp_ratio=2.0),
        ),
        text_cfg=dict(
            text_arch='modern', context_length=24, variable_text=True, vocab_size=128,
            pad_id=0, bos_id=1, eos_id=2, width=64, heads=4, layers=2,
            pool_type='mean', attention_mode='bidirectional', pos_embed='rope',
            mlp_type='swiglu', norm_type='rmsnorm', qk_norm=True, attn_gated=True,
            attn_backend=backend,
        ),
        output_dict=True,
    ).to(dev).train()
    clap.set_grad_checkpointing(True)
    audio = _make_naflex_audio(2, 24, 64 * 4, valid_lens=(22, 11), device=dev, dtype=torch.float32)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        out_clap = clap(audio=audio, text=text)
        loss_clap = out_clap['audio_features'].sum() + out_clap['text_features'].sum()
    loss_clap.backward()
    assert torch.isfinite(loss_clap)


@pytest.mark.skipif(not _CUDA, reason='amp_bf16 stress tests require CUDA')
@pytest.mark.parametrize('pack_prefix', [False, True])
def test_genlip_amp_bf16_grad_checkpointing_flex(pack_prefix):
    _needs_backend('flex')
    dev = torch.device('cuda')
    model = NaFlexGenLip(**_tiny_genlip_cfg(
        pack_prefix=pack_prefix,
        prefix_layers=1,
        prefix_routing='gather' if pack_prefix else 'mask',
        drop_path_rate=0.1,
        attn_backend='flex',
    )).to(dev).train()
    model.set_grad_checkpointing(True)
    img = _make_naflex_image(2, 20, 16, valid_lens=(17, 11), device=dev, dtype=torch.float32)
    text = torch.randint(3, 120, (2, 14), device=dev)
    text[0, 10:] = 0
    text[1, 6:] = 0
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        loss = model(img, text, compute_loss=True)['caption_loss_ce']
    loss.backward()
    assert torch.isfinite(loss)


def test_state_dict_keys_invariant_across_attn_backends():
    _needs_backend('flex')
    ref_genlip = NaFlexGenLip(**_tiny_genlip_cfg(attn_backend='sdpa'))
    flex_genlip = NaFlexGenLip(**_tiny_genlip_cfg(attn_backend='flex'))
    assert set(ref_genlip.state_dict().keys()) == set(flex_genlip.state_dict().keys())

    ref_mammut = MaMMUT(**_tiny_naflex_mammut_cfg(text_arch='modern'))
    for b in ('eager', 'flex') + (('varlen',) if has_varlen else ()):
        m = MaMMUT(**_tiny_naflex_mammut_cfg(
            text_arch='modern', vision_backend=_timm_backend_or_sdpa(b), self_backend=b, cross_backend=b,
        ))
        assert set(ref_mammut.state_dict().keys()) == set(m.state_dict().keys())


def test_cli_attn_backend_flags_parse():
    args = parse_args([
        '--attn-backend', 'flex',
        '--attn-backend-cfg', 'vision=sdpa', 'audio=varlen', 'self=flex', 'cross=sdpa',
    ])
    assert args.attn_backend == 'flex'
    assert args.attn_backend_cfg == {
        'vision': 'sdpa',
        'audio': 'varlen',
        'self': 'flex',
        'cross': 'sdpa',
    }


@pytest.mark.skipif(not _CUDA, reason='CUDA memory check for compiled flex masks')
def test_flex_mask_builders_memory_and_many_shapes():
    _needs_backend('flex')
    from open_clip.attention import (
        CrossAttnMask,
        build_flex_padding_mask,
        build_packed_prefix_lm_block_mask,
        build_prefix_lm_block_mask,
    )

    lens = [64, 96, 128, 192, 256, 384, 512, 576, 784, 1024, 3840]
    peaks = {}
    for i, P in enumerate(lens):
        S = P + 256
        grad_ctx = torch.enable_grad() if (i % 2 == 0) else torch.no_grad()
        valid_p = torch.ones(16, S, dtype=torch.bool, device='cuda')
        valid_p[:, -3:] = False
        k = torch.full((16,), P, dtype=torch.long, device='cuda')
        m = torch.full((16,), 128, dtype=torch.long, device='cuda')
        q_len = 64 + i * 32

        for name, fn in [
            ('pad', lambda: build_flex_padding_mask(valid_p, num_prefix_tokens=4, symmetric=True)),
            ('prefix', lambda: build_prefix_lm_block_mask(valid_p, prefix_len=P)),
            ('packed', lambda: build_packed_prefix_lm_block_mask(k, m, seq_len=S)),
            ('cross', lambda: CrossAttnMask('flex', valid_p).flex_mask(q_len)),
        ]:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            with grad_ctx:
                bm = fn()
            torch.cuda.synchronize()
            peaks[(name, S)] = (torch.cuda.max_memory_allocated() - before) / (1024 ** 2)
            del bm

    for name in ('pad', 'prefix', 'packed', 'cross'):
        assert peaks[(name, 4096)] < 32.0, f"{name} peaked at {peaks[(name, 4096)]:.2f} MiB at S=4096"


@pytest.mark.skipif(not _CUDA, reason='compiled flex tests require CUDA')
@pytest.mark.parametrize('pack_prefix', [False, True])
def test_genlip_flex_torch_compile_multi_length(pack_prefix):
    _needs_backend('flex')
    torch._dynamo.reset()
    dev = torch.device('cuda')
    torch.manual_seed(21)
    ref = NaFlexGenLip(**_tiny_genlip_cfg(pack_prefix=pack_prefix, attn_backend='sdpa')).to(dev).train()
    model = NaFlexGenLip(**_tiny_genlip_cfg(pack_prefix=pack_prefix, attn_backend='flex')).to(dev).train()
    model.load_state_dict(ref.state_dict())
    compiled = torch.compile(model)

    for P, v_lens in [(128, (112, 90)), (256, (220, 170)), (576, (500, 410))]:
        img = _make_naflex_image(2, P, 16, valid_lens=v_lens, device=dev, dtype=torch.float32)
        text = torch.randint(3, 120, (2, 24), device=dev)
        text[0, 18:] = 0
        text[1, 12:] = 0
        compiled.zero_grad()
        ref.zero_grad()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            loss = compiled(img, text, compute_loss=True)['caption_loss_ce']
            loss.backward()
            loss_ref = ref(img, text, compute_loss=True)['caption_loss_ce']
            loss_ref.backward()
        assert torch.isfinite(loss)
        torch.testing.assert_close(loss.float(), loss_ref.float(), atol=5e-2, rtol=5e-2)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


@pytest.mark.skipif(not _CUDA, reason='compiled flex tests require CUDA')
def test_mammut_flex_torch_compile_multi_length():
    _needs_backend('flex')
    torch._dynamo.reset()
    dev = torch.device('cuda')
    torch.manual_seed(22)
    ref = MaMMUT(**_tiny_naflex_mammut_cfg(text_arch='modern')).to(dev).train()
    model = MaMMUT(**_tiny_naflex_mammut_cfg(
        text_arch='modern',
        vision_backend=_timm_backend_or_sdpa('flex'),
        self_backend='flex',
        cross_backend='flex',
    )).to(dev).train()
    model.load_state_dict(ref.state_dict())
    compiled = torch.compile(model)

    for P, v_lens in [(128, (110, 88)), (256, (210, 160))]:
        img = _make_naflex_image(2, P, 16, valid_lens=v_lens, device=dev, dtype=torch.float32)
        text = torch.randint(3, 120, (2, 16), device=dev)
        text[0, 12:] = 0
        text[1, 9:] = 0
        labels = text[:, 1:].clone()
        labels[labels == 0] = -100
        compiled.zero_grad()
        ref.zero_grad()
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = compiled(image=img, text=text, labels=labels)
            loss = out['caption_loss_ce'] + out['image_features'].sum() + out['text_features'].sum()
            loss.backward()
            out_ref = ref(image=img, text=text, labels=labels)
            loss_ref = out_ref['caption_loss_ce'] + out_ref['image_features'].sum() + out_ref['text_features'].sum()
            loss_ref.backward()
        assert torch.isfinite(loss)
        torch.testing.assert_close(out['caption_loss_ce'].float(), out_ref['caption_loss_ce'].float(), atol=5e-2, rtol=5e-2)
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_flex_cpu_fallback():
    _needs_backend('flex')
    dev = torch.device('cpu')
    assert not flex_supported(torch.zeros(1, device=dev))
    with torch.no_grad():
        assert not flex_supported(torch.zeros(1, device=dev))
        _, cross_mask = prepare_cross_attn(
            torch.zeros(2, 8, 16, device=dev),
            torch.ones(2, 8, dtype=torch.bool, device=dev),
            'flex',
        )
        assert cross_mask.backend == 'sdpa'

    img = _make_naflex_image(2, 20, 16, valid_lens=(17, 11), device=dev, dtype=torch.float32)
    text = torch.randint(3, 120, (2, 12), device=dev)
    text[0, 9:] = 0
    text[1, 6:] = 0

    # GenLIP on CPU: flex falls back to dense SDPA in both train/grad and eval/no_grad
    torch.manual_seed(23)
    ref_g = NaFlexGenLip(**_tiny_genlip_cfg(attn_backend='sdpa')).to(dev)
    flex_g = NaFlexGenLip(**_tiny_genlip_cfg(attn_backend='flex')).to(dev)
    flex_g.load_state_dict(ref_g.state_dict())

    out_flex_grad = flex_g(img, text)['logits']
    out_flex_grad.sum().backward()
    out_ref_grad = ref_g(img, text)['logits']
    torch.testing.assert_close(out_flex_grad, out_ref_grad, atol=1e-4, rtol=1e-4)

    flex_g.eval()
    ref_g.eval()
    with torch.no_grad():
        torch.testing.assert_close(flex_g(img, text)['logits'], ref_g(img, text)['logits'], atol=1e-4, rtol=1e-4)

    # MaMMUT modern on CPU (vision + self + cross flex all fall back cleanly)
    torch.manual_seed(24)
    ref_m = MaMMUT(**_tiny_naflex_mammut_cfg(text_arch='modern')).to(dev)
    flex_m = MaMMUT(**_tiny_naflex_mammut_cfg(
        text_arch='modern',
        vision_backend=_timm_backend_or_sdpa('flex'),
        self_backend='flex',
        cross_backend='flex',
    )).to(dev)
    flex_m.load_state_dict(ref_m.state_dict())
    out_m = flex_m(image=img, text=text)
    (out_m['logits'].sum() + out_m['image_features'].sum() + out_m['text_features'].sum()).backward()
    out_m_ref = ref_m(image=img, text=text)
    torch.testing.assert_close(out_m['logits'], out_m_ref['logits'], atol=1e-4, rtol=1e-4)
