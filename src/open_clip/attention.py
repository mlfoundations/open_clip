"""Attention backend dispatch utilities for OpenCLIP native and multimodal towers.

Supports explicit string-based backend selection matching timm's ``attn_backend`` convention:
 * ``'auto'`` / ``None`` - resolves to ``'sdpa'`` (or ``'eager'`` if SDPA unavailable)
 * ``'eager'`` - manual ``softmax(q @ k^T * scale) @ v``
 * ``'sdpa'`` - ``F.scaled_dot_product_attention`` with dense bool / additive masks
 * ``'varlen'`` - packed (unpadded) tokens with ``torch.nn.attention.varlen.varlen_attn`` (PyTorch >= 2.11,
   CUDA fp16/bf16; falls back to dense SDPA on CPU / fp32)
 * ``'flex'`` - ``torch.nn.attention.flex_attention`` with sparse ``BlockMask`` (PyTorch >= 2.6;
   falls back to dense SDPA on CPU)

Covers:
 * Bidirectional padded self-attention (NaFlex encoder-only passes, bidirectional ModernText): all backends
 * Prefix-LM self-attention (GenLIP / GenLAP block & packed layouts): ``'eager'``, ``'sdpa'``, ``'flex'``
   (``varlen_attn`` cannot express per-sample bidirectional-prefix + causal-text masks)
 * Padded-context cross-attention (MaMMUT / CoCa decoders & AttentionalPooler): all backends
"""
from dataclasses import dataclass
import inspect
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    'ATTN_BACKENDS',
    'PREFIX_LM_ATTN_BACKENDS',
    'CROSS_ATTN_BACKENDS',
    'ATTN_BACKEND_ROLES',
    'AttnBackendCfg',
    'AttnBackendArg',
    'parse_attn_backend_cfg',
    'has_sdpa',
    'has_varlen',
    'has_flex',
    'resolve_attn_backend',
    'varlen_supported',
    'flex_supported',
    'is_block_mask',
    'guard_all_invalid_rows',
    'VarlenMeta',
    'build_varlen_meta',
    'pack_tokens',
    'unpack_tokens',
    'build_flex_padding_mask',
    'build_prefix_lm_block_mask',
    'build_packed_prefix_lm_block_mask',
    'self_attention',
    'CrossAttnMask',
    'prepare_cross_attn',
    'cross_attention',
]

ATTN_BACKENDS = ('eager', 'sdpa', 'varlen', 'flex')
PREFIX_LM_ATTN_BACKENDS = ('eager', 'sdpa', 'flex')
CROSS_ATTN_BACKENDS = ('eager', 'sdpa', 'varlen', 'flex')
ATTN_BACKEND_ROLES = ('default', 'vision', 'audio', 'self', 'cross')


@dataclass
class AttnBackendCfg:
    """Global and/or per-role attention backend override specification.

    ``default`` is applied capability-filtered to every tower/decoder that supports it;
    explicit role overrides (``vision``, ``audio``, ``self``, ``cross``) take precedence
    and raise if unsupported by the target model/tower.
    """
    default: Optional[str] = None
    vision: Optional[str] = None
    audio: Optional[str] = None
    self: Optional[str] = None
    cross: Optional[str] = None


AttnBackendArg = Union[str, Dict[str, Optional[str]], AttnBackendCfg]


def parse_attn_backend_cfg(
        backend: Optional[AttnBackendArg],
        *,
        validate: bool = True,
) -> Optional[AttnBackendCfg]:
    """Normalize a string, dict, or :class:`AttnBackendCfg` override into :class:`AttnBackendCfg`."""
    if backend is None:
        return None
    if isinstance(backend, str):
        cfg = AttnBackendCfg(default=backend)
    elif isinstance(backend, AttnBackendCfg):
        cfg = backend
    elif isinstance(backend, dict):
        unknown = set(backend.keys()) - set(ATTN_BACKEND_ROLES)
        if unknown:
            raise ValueError(
                f"Unknown attn_backend key(s) {sorted(unknown)}, expected subset of {ATTN_BACKEND_ROLES}."
            )
        cfg = AttnBackendCfg(**backend)
    else:
        raise TypeError(
            f"attn_backend must be a str, dict, AttnBackendCfg, or None (got {type(backend).__name__})."
        )
    if not any(getattr(cfg, r) is not None for r in ATTN_BACKEND_ROLES):
        return None
    if validate:
        for role in ATTN_BACKEND_ROLES:
            val = getattr(cfg, role)
            if val is not None:
                resolve_attn_backend(val)
    return cfg

has_sdpa = hasattr(F, 'scaled_dot_product_attention')

try:
    from torch.nn.attention.varlen import varlen_attn
    _varlen_params = inspect.signature(varlen_attn).parameters
    has_varlen = 'scale' in _varlen_params and 'window_size' in _varlen_params
except ImportError:
    varlen_attn = None
    has_varlen = False

try:
    from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
    has_flex = True
except ImportError:
    BlockMask = None
    create_block_mask = None
    flex_attention = None
    has_flex = False

_compiled_flex = None
_compiled_flex_padding_mask = None
_compiled_prefix_lm_mask = None
_compiled_packed_prefix_lm_mask = None
_compiled_flex_cross_mask = None
_compiler_disable = torch.compiler.disable if hasattr(torch, 'compiler') else (lambda fn: fn)


def _is_compiling() -> bool:
    return hasattr(torch, 'compiler') and torch.compiler.is_compiling()


def _get_compiled_flex():
    global _compiled_flex
    if _compiled_flex is None:
        # Automatic dynamic shapes avoid recompiling per distinct NaFlex sequence length.
        _compiled_flex = torch.compile(flex_attention)
    return _compiled_flex


def _get_compiled_flex_padding_mask():
    global _compiled_flex_padding_mask
    if _compiled_flex_padding_mask is None:
        # dynamic=True avoids per-shape recompilation (and fallback to eager dense mask allocation)
        # across varying NaFlex (B, P) shapes for a given (num_prefix_tokens, symmetric) configuration.
        _compiled_flex_padding_mask = torch.compile(_build_flex_padding_mask_impl, dynamic=True)
    return _compiled_flex_padding_mask


def _get_compiled_prefix_lm_mask():
    global _compiled_prefix_lm_mask
    if _compiled_prefix_lm_mask is None:
        _compiled_prefix_lm_mask = torch.compile(_build_prefix_lm_block_mask_impl, dynamic=True)
    return _compiled_prefix_lm_mask


def _get_compiled_packed_prefix_lm_mask():
    global _compiled_packed_prefix_lm_mask
    if _compiled_packed_prefix_lm_mask is None:
        _compiled_packed_prefix_lm_mask = torch.compile(_build_packed_prefix_lm_block_mask_impl, dynamic=True)
    return _compiled_packed_prefix_lm_mask


def _get_compiled_flex_cross_mask():
    global _compiled_flex_cross_mask
    if _compiled_flex_cross_mask is None:
        _compiled_flex_cross_mask = torch.compile(_build_flex_cross_mask_impl, dynamic=True)
    return _compiled_flex_cross_mask


def _flex_fn():
    return flex_attention if _is_compiling() else _get_compiled_flex()


def is_block_mask(attn_mask: Any) -> bool:
    return BlockMask is not None and isinstance(attn_mask, BlockMask)


def resolve_attn_backend(
        backend: Optional[str] = None,
        supported: Tuple[str, ...] = ATTN_BACKENDS,
) -> str:
    """Resolve ``None`` / ``''`` / ``'auto'`` and validate backend name & PyTorch availability."""
    if not backend or backend == 'auto':
        return 'sdpa' if has_sdpa else 'eager'
    if backend not in ATTN_BACKENDS:
        raise ValueError(
            f"Unknown attn_backend {backend!r}, expected one of {ATTN_BACKENDS} or 'auto'."
        )
    if backend not in supported:
        raise ValueError(
            f"attn_backend={backend!r} is not supported here, expected one of {supported} or 'auto'."
        )
    if backend == 'sdpa' and not has_sdpa:
        raise RuntimeError("attn_backend='sdpa' requires PyTorch >= 2.0 (F.scaled_dot_product_attention).")
    if backend == 'varlen' and not has_varlen:
        raise RuntimeError(
            "attn_backend='varlen' requires torch.nn.attention.varlen.varlen_attn with "
            "'scale' and 'window_size' support (PyTorch >= 2.11)."
        )
    if backend == 'flex' and not has_flex:
        raise RuntimeError("attn_backend='flex' requires torch.nn.attention.flex_attention (PyTorch >= 2.6).")
    return backend


_VARLEN_DEVICE_TYPES = ('cuda',)


def _varlen_supported_device_dtype(device: torch.device, dtype: torch.dtype) -> bool:
    device_type = device.type
    if not has_varlen or device_type not in _VARLEN_DEVICE_TYPES:
        return False
    if dtype in (torch.float16, torch.bfloat16):
        return True
    return (
        torch.is_autocast_enabled(device_type)
        and torch.get_autocast_dtype(device_type) in (torch.float16, torch.bfloat16)
    )


def varlen_supported(x: torch.Tensor) -> bool:
    """True when ``varlen_attn`` kernels can run on ``x`` (accelerator half precision, directly or via autocast)."""
    return _varlen_supported_device_dtype(x.device, x.dtype)


def flex_supported(x: torch.Tensor) -> bool:
    """True when FlexAttention should run on ``x`` (falls back to dense SDPA on CPU)."""
    # CPU flex_attention lacks backward support, triggers slow C++ Inductor compiles,
    # and hits upstream AVX2 C++ codegen bugs (compile errors / NaNs).
    return has_flex and x.device.type != 'cpu'


def guard_all_invalid_rows(valid: torch.Tensor) -> torch.Tensor:
    """Force column 0 valid for any all-False row (branchless guard against NaN softmax / empty varlen rows)."""
    valid = valid.bool()
    empty = ~valid.any(dim=1, keepdim=True)
    first = torch.zeros_like(valid)
    first[:, 0] = True
    return valid | (empty & first)


class VarlenMeta:
    """Packing metadata for varlen attention over a padded batch.

    Plain class (not a dataclass) so FSDP2 input casting does not rebuild/copy it per layer.
    """
    __slots__ = ('cu_seqlens', 'max_seqlen', 'indices', 'batch_size', 'seq_len')

    def __init__(
            self,
            cu_seqlens: torch.Tensor,
            max_seqlen: int,
            indices: torch.Tensor,
            batch_size: int,
            seq_len: int,
    ):
        self.cu_seqlens = cu_seqlens
        self.max_seqlen = max_seqlen
        self.indices = indices
        self.batch_size = batch_size
        self.seq_len = seq_len


def build_varlen_meta(valid: torch.Tensor) -> VarlenMeta:
    """Build packing metadata from a ``[B, N]`` bool validity mask.

    Note on ``torch.compile``: ordinary ``torch.compile`` works across varying sequence lengths with
    graph breaks during packing (``nonzero`` and ``lengths.max().item()``). ``fullgraph=True`` is
    currently unsupported due to the data-dependent ``max_seqlen`` and upstream ``varlen_attn``
    compiled backward limitations.
    """
    valid = valid.bool()
    B, N = valid.shape
    lengths = valid.sum(1, dtype=torch.int32)
    cu_seqlens = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    indices = torch.nonzero(valid.flatten(), as_tuple=False).flatten()
    return VarlenMeta(
        cu_seqlens=cu_seqlens,
        max_seqlen=int(lengths.max().item()),
        indices=indices,
        batch_size=B,
        seq_len=N,
    )


def pack_tokens(x: torch.Tensor, meta: VarlenMeta) -> torch.Tensor:
    """``[B, N, ...] -> [1, T, ...]`` (valid tokens only)."""
    return x.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)


def unpack_tokens(x: torch.Tensor, meta: VarlenMeta) -> torch.Tensor:
    """``[1, T, ...] -> [B, N, ...]`` with zeros at padded positions."""
    x = x.squeeze(0)
    out = x.new_zeros((meta.batch_size * meta.seq_len, *x.shape[1:]))
    out.index_copy_(0, meta.indices, x)
    return out.reshape(meta.batch_size, meta.seq_len, *x.shape[1:])


def _build_flex_padding_mask_impl(
        valid: torch.Tensor,
        num_prefix_tokens: int = 0,
        symmetric: bool = False,
) -> 'BlockMask':
    B, P = valid.shape
    N = P + num_prefix_tokens

    if num_prefix_tokens:
        if symmetric:
            def mask_mod(b, h, q_idx, kv_idx):
                kv_ok = (kv_idx < num_prefix_tokens) | valid[b, (kv_idx - num_prefix_tokens).clamp(min=0)]
                q_ok = (q_idx < num_prefix_tokens) | valid[b, (q_idx - num_prefix_tokens).clamp(min=0)]
                return (kv_ok & q_ok) | (q_idx == kv_idx)
        else:
            def mask_mod(b, h, q_idx, kv_idx):
                return (kv_idx < num_prefix_tokens) | valid[b, (kv_idx - num_prefix_tokens).clamp(min=0)]
    else:
        if symmetric:
            def mask_mod(b, h, q_idx, kv_idx):
                return (valid[b, kv_idx] & valid[b, q_idx]) | (q_idx == kv_idx)
        else:
            def mask_mod(b, h, q_idx, kv_idx):
                return valid[b, kv_idx]

    return create_block_mask(mask_mod, B, None, N, N, device=valid.device)


@_compiler_disable
def build_flex_padding_mask(
        valid: torch.Tensor,
        num_prefix_tokens: int = 0,
        symmetric: bool = False,
) -> 'BlockMask':
    """FlexAttention block mask from a ``[B, P]`` bool token validity mask (+ optional leading prefix tokens).

    Leading prefix tokens are handled via index offset inside ``mask_mod`` rather than ``torch.cat`` / ``F.pad``
    to avoid Inductor lowering issues when ``torch.compile`` inlines computed buffers into ``flex_attention``.

    Built via a separately compiled dynamic-shape helper outside any outer ``torch.compile`` graph:
    - Fuses mask construction for eager callers (avoids multi-GiB dense temporaries at long sequence lengths
      without per-shape recompilation for a given ``(num_prefix_tokens, symmetric)`` configuration).
    - NOTE (revisit when upstream PyTorch Inductor bug is fixed): ``@torch.compiler.disable`` works around an
      Inductor symbolic-shape ``CantSplit`` error on PyTorch 2.15 when ``create_block_mask`` is traced inside
      an outer compiled model graph across changing sequence lengths.
    """
    assert has_flex, "flex_attention is not available in this PyTorch version."
    valid = valid.bool().contiguous()
    if valid.device.type == 'cpu':
        return _build_flex_padding_mask_impl(valid, num_prefix_tokens=num_prefix_tokens, symmetric=symmetric)
    with torch.no_grad():
        return _get_compiled_flex_padding_mask()(valid, num_prefix_tokens=num_prefix_tokens, symmetric=symmetric)


def _build_prefix_lm_block_mask_impl(
        valid: torch.Tensor,
        prefix_len: int,
) -> 'BlockMask':
    B, S = valid.shape
    P = int(prefix_len)

    def mask_mod(b, h, q_idx, kv_idx):
        allowed = (kv_idx <= q_idx) | ((q_idx < P) & (kv_idx < P))
        return (allowed & valid[b, kv_idx]) | (q_idx == kv_idx)

    return create_block_mask(mask_mod, B, None, S, S, device=valid.device)


@_compiler_disable
def build_prefix_lm_block_mask(
        key_valid: torch.Tensor,
        prefix_len: int,
) -> 'BlockMask':
    """FlexAttention block mask for block-layout prefix-LM sequences ``[prefix (P) ; text (L)]``.

    Matches ``build_prefix_lm_mask``: prefix <-> prefix bidirectional, text -> text causal, text -> prefix,
    padding keys excluded via ``key_valid [B, S]``, diagonal forced True so no query row is fully masked.

    Compiled separately with ``dynamic=True`` outside any outer ``torch.compile`` graph (fuses eager mask
    construction; NOTE: revisit ``@torch.compiler.disable`` once upstream Inductor ``CantSplit`` bug is fixed).
    """
    assert has_flex, "flex_attention is not available in this PyTorch version."
    valid = key_valid.bool().contiguous()
    P = int(prefix_len)
    if valid.device.type == 'cpu':
        return _build_prefix_lm_block_mask_impl(valid, P)
    with torch.no_grad():
        return _get_compiled_prefix_lm_mask()(valid, P)


def _build_packed_prefix_lm_block_mask_impl(
        k: torch.Tensor,
        km: torch.Tensor,
        seq_len: int,
) -> 'BlockMask':
    B = k.shape[0]
    T = int(seq_len)

    def mask_mod(b, h, q_idx, kv_idx):
        kb = k[b]
        kmb = km[b]
        allowed = ((q_idx < kb) & (kv_idx < kb)) | ((q_idx >= kb) & (q_idx < kmb) & (kv_idx <= q_idx))
        return allowed | (q_idx == kv_idx)

    return create_block_mask(mask_mod, B, None, T, T, device=k.device)


@_compiler_disable
def build_packed_prefix_lm_block_mask(
        prefix_lens: torch.Tensor,
        text_lens: torch.Tensor,
        seq_len: int,
) -> 'BlockMask':
    """FlexAttention block mask for compacted ``[valid prefix (k_b) ; valid text (m_b) ; PAD]`` sequences.

    Matches ``build_packed_prefix_lm_mask`` without materializing a ``[B, 1, T, T]`` bool tensor:
    prefix queries ``[0, k_b)`` attend bidirectionally to ``[0, k_b)``, text queries ``[k_b, k_b + m_b)``
    attend to ``[0, q_idx]``, and trailing PAD queries attend only to themselves.

    Compiled separately with ``dynamic=True`` outside any outer ``torch.compile`` graph (fuses eager mask
    construction; NOTE: revisit ``@torch.compiler.disable`` once upstream Inductor ``CantSplit`` bug is fixed).
    """
    assert has_flex, "flex_attention is not available in this PyTorch version."
    k = prefix_lens.to(dtype=torch.int64).contiguous()
    km = (k + text_lens.to(dtype=torch.int64)).contiguous()
    T = int(seq_len)
    if k.device.type == 'cpu':
        return _build_packed_prefix_lm_block_mask_impl(k, km, T)
    with torch.no_grad():
        return _get_compiled_packed_prefix_lm_mask()(k, km, T)


def _build_flex_cross_mask_impl(valid: torch.Tensor, q_len: int) -> 'BlockMask':
    B, S = valid.shape
    return create_block_mask(
        lambda b, h, q_idx, kv_idx: valid[b, kv_idx],
        B, None, q_len, S, device=valid.device,
    )


@_compiler_disable
def _build_flex_cross_mask(valid: torch.Tensor, q_len: int) -> 'BlockMask':
    # Separately compiled with dynamic=True outside outer torch.compile (revisit @_compiler_disable
    # once upstream PyTorch Inductor CantSplit bug is fixed).
    assert has_flex, "flex_attention is not available in this PyTorch version."
    valid = valid.bool().contiguous()
    q_len = int(q_len)
    if valid.device.type == 'cpu':
        return _build_flex_cross_mask_impl(valid, q_len)
    with torch.no_grad():
        return _get_compiled_flex_cross_mask()(valid, q_len)


def _eager_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.,
        is_causal: bool = False,
        scale: Optional[float] = None,
) -> torch.Tensor:
    scale = (q.shape[-1] ** -0.5) if scale is None else scale
    attn = (q * scale) @ k.transpose(-2, -1)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn = attn.masked_fill(~attn_mask, float('-inf'))
        else:
            attn = attn + attn_mask.to(dtype=attn.dtype)
    elif is_causal:
        L, S = q.shape[-2], k.shape[-2]
        causal_mask = torch.ones((L, S), dtype=torch.bool, device=q.device).tril()
        attn = attn.masked_fill(~causal_mask, float('-inf'))
    attn = attn.softmax(dim=-1)
    if dropout_p > 0.:
        attn = F.dropout(attn, p=dropout_p, training=True)
    return attn @ v


AttnMask = Union[torch.Tensor, VarlenMeta, 'BlockMask', None]


def self_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: AttnMask = None,
        backend: str = 'sdpa',
        dropout_p: float = 0.,
        is_causal: bool = False,
        scale: Optional[float] = None,
) -> torch.Tensor:
    """Dispatch self-attention over ``[B, H, N, D]`` (or packed ``[1, H, T, D]`` for ``varlen``)."""
    if backend == 'varlen' and isinstance(attn_mask, VarlenMeta):
        assert q.shape[0] == 1, 'varlen attention expects packed [1, H, T, D] inputs'
        assert dropout_p == 0., 'attention dropout not supported w/ varlen backend'
        out = varlen_attn(
            q[0].transpose(0, 1),
            k[0].transpose(0, 1),
            v[0].transpose(0, 1),
            attn_mask.cu_seqlens,
            attn_mask.cu_seqlens,
            attn_mask.max_seqlen,
            attn_mask.max_seqlen,
            scale=scale,
            window_size=(-1, 0) if is_causal else (-1, -1),
        )
        return out.transpose(0, 1).unsqueeze(0)

    if backend == 'flex' and is_block_mask(attn_mask):
        assert dropout_p == 0., 'attention dropout not supported w/ flex backend'
        assert not is_causal, 'is_causal not supported w/ flex backend; encode causality in the BlockMask'
        return _flex_fn()(q, k, v, block_mask=attn_mask, scale=scale)

    if isinstance(attn_mask, VarlenMeta) or is_block_mask(attn_mask):
        raise TypeError(f'{type(attn_mask).__name__} attn_mask is not supported by attn_backend={backend!r}.')

    if backend == 'eager':
        return _eager_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal and attn_mask is None,
            scale=scale,
        )

    return F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal and attn_mask is None,
        scale=scale,
    )


class CrossAttnMask:
    """Cross-attention key mask for a batch of padded encoder/context sequences.

    Plain class (not a dataclass) so FSDP2 input casting does not rebuild/copy it and discard cached
    ``_flex_masks`` between decoder layers.
    """
    __slots__ = ('backend', 'key_valid', 'varlen', '_flex_masks')

    def __init__(self, backend: str, key_valid: torch.Tensor, varlen: Optional[VarlenMeta] = None):
        self.backend = backend
        self.key_valid = key_valid  # [B, S] bool (all-invalid rows already guarded)
        self.varlen = varlen
        self._flex_masks: Dict[int, Any] = {}

    @property
    def batch_size(self) -> int:
        return self.key_valid.shape[0]

    def sdpa_mask(self) -> torch.Tensor:
        return self.key_valid[:, None, None, :]

    def flex_mask(self, q_len: int):
        if q_len not in self._flex_masks:
            self._flex_masks[q_len] = _build_flex_cross_mask(self.key_valid, q_len)
        return self._flex_masks[q_len]


def prepare_cross_attn(
        context: Optional[torch.Tensor],
        context_valid: Optional[torch.Tensor],
        backend: Optional[str] = None,
) -> Tuple[Optional[torch.Tensor], Optional[CrossAttnMask]]:
    """Prepare ``(context, CrossAttnMask)`` once before a stack of cross-attention layers.

    For ``'varlen'`` (on CUDA fp16/bf16), packs valid context tokens to ``[1, S_packed, D]`` once so K/V
    projections and attention skip padding. Falls back to dense SDPA on CPU / fp32. When ``context_valid``
    is None (unpadded context), returns ``(context, None)`` for the unmasked fast path (unless ``'eager'``).
    """
    resolved = resolve_attn_backend(backend, supported=CROSS_ATTN_BACKENDS)
    if context is None or context_valid is None:
        return context, None
    key_valid = guard_all_invalid_rows(context_valid)
    if resolved == 'varlen' and varlen_supported(context):
        meta = build_varlen_meta(key_valid)
        return pack_tokens(context, meta), CrossAttnMask('varlen', key_valid, varlen=meta)
    if resolved == 'flex' and flex_supported(context):
        return context, CrossAttnMask('flex', key_valid)
    if resolved == 'eager':
        return context, CrossAttnMask('eager', key_valid)
    return context, CrossAttnMask('sdpa', key_valid)


def cross_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Union[CrossAttnMask, torch.Tensor, None] = None,
        backend: str = 'sdpa',
        dropout_p: float = 0.,
        scale: Optional[float] = None,
) -> torch.Tensor:
    """Dispatch cross-attention: ``q [B, H, T, D]``, ``k/v [B, H, S, D]`` (or ``[1, H, S_packed, D]`` for varlen)."""
    if isinstance(mask, CrossAttnMask):
        if mask.backend == 'varlen':
            assert dropout_p == 0., 'attention dropout not supported w/ varlen cross-attention'
            B, H, T, D = q.shape
            meta = mask.varlen
            cu_q = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device=q.device)
            out = varlen_attn(
                q.transpose(1, 2).reshape(B * T, H, D),
                k[0].transpose(0, 1),
                v[0].transpose(0, 1),
                cu_q,
                meta.cu_seqlens,
                T,
                meta.max_seqlen,
                scale=scale,
            )
            return out.reshape(B, T, H, D).transpose(1, 2)
        if mask.backend == 'flex' and q.shape[2] > 1 and dropout_p == 0.:
            return _flex_fn()(q, k, v, block_mask=mask.flex_mask(q.shape[2]), scale=scale)
        if mask.backend == 'eager':
            return _eager_attention(q, k, v, attn_mask=mask.sdpa_mask(), dropout_p=dropout_p, scale=scale)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask.sdpa_mask(), dropout_p=dropout_p, scale=scale,
        )

    if backend == 'eager':
        return _eager_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p, scale=scale)

    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=dropout_p, scale=scale,
    )
