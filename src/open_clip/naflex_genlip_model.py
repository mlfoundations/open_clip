""" NaFlex GenLIP model.

A standalone implementation of GenLIP ("Let ViT Speak: Generative Language-Image Pre-training",
arXiv 2605.00809) adapted to open_clip's NaFlex data pipeline.

GenLIP pretrains a ViT vision encoder with a single Transformer and a single autoregressive language
modeling objective -- no contrastive loss, no dual tower, no separate text decoder. For an (image, caption)
pair the image is patchified to patch embeddings ``v0..vM``, the caption tokenized to ``t0..tL``, and the two
are concatenated into one sequence ``S = [v0..vM, t0..tL]`` run through a unified trunk with:

- **prefix-LM attention**: image patches attend bidirectionally among themselves; text attends causally;
  text attends to image; image never attends to text.
- **MRoPE**: 3-axis (T/H/W) interleaved rotary positions on Q/K. Optional learned factorized absolute
  positions are added to patch embeddings; disabled by default.
- **gated attention**: ``q_proj`` emits ``2*width`` channels split into a query and a sigmoid gate applied to
  the attention output (the paper's attention-sink fix).
- **SwiGLU** FFN, **LayerScale**, and **DropPath**.
- optional **in-fusion** prefix capacity (arXiv 2611.17334): in the first ``prefix_layers`` blocks the prefix
  (image / audio) tokens get zero-init weight deltas on the attention projections and an extra zero-init
  SwiGLU branch, text tokens use the shared weights only (see :func:`prefix_linear`).

The cross-entropy LM loss is applied only to text tokens (image patches and padding are ``ignore_index``).
Used as a pure vision encoder the LM head / text embedding are discarded and prefix-LM degrades to full
attention over the image patches.

Differences from the reference (by design): the image side reuses open_clip's NaFlex data pipeline with a
timm-``NaFlexVit``-style linear patch embedding on pre-patchified inputs, and there is **no** cross-sample
sequence packing -- a batch is a set of padded rows, each row ``[one image's patches ; its caption tokens]``.
Attention uses torch SDPA with a dense per-sample boolean prefix-LM mask.
"""
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

try:
    from timm.layers import DropPath
except ImportError:
    DropPath = None

from .attention import (
    AttnBackendArg,
    PREFIX_LM_ATTN_BACKENDS,
    build_flex_padding_mask,
    build_packed_prefix_lm_block_mask,
    build_prefix_lm_block_mask,
    flex_supported,
    guard_all_invalid_rows,
    parse_attn_backend_cfg,
    resolve_attn_backend,
    self_attention,
)
from .layers import LayerNormFp32, RmsNormFp32
from .model_traits import GENLIP_TRAITS
from .loss import fused_linear_cross_entropy
from .pos_embed import factorized_pos_embed


@dataclass
class NaFlexGenLipVisionCfg:
    image_size: int = 256
    patch_size: int = 16
    in_chans: int = 3
    proj_bias: bool = True
    input_norm: bool = False  # apply LayerNorm to the flat patch input before projection
    pre_norm: bool = False  # LayerNorm on the projected patch embeddings before the trunk (stream equalization)
    pool_type: str = 'avg'  # masked pooling used for vision-encoder-only feature extraction
    pos_embed: str = 'none'  # 'none' or 'factorized'; additive patch positions, independent of MRoPE
    pos_embed_size: int = 32  # learned table length per axis, resampled to each sample's valid grid
    # False: resize each axis independently. True: resize both to max(h, w), then crop.
    pos_embed_ar_preserving: bool = True


@dataclass
class NaFlexGenLipTextCfg:
    vocab_size: int = 100280
    context_length: int = 256  # default/max caption length used for dummy batches
    pad_id: int = 100278
    bos_id: int = 100279
    eos_id: int = 100277
    tokenizer_type: str = 'tiktoken'
    tiktoken_name: str = 'cl100k_base'
    pre_norm: bool = False  # LayerNorm on the width-projected token embeddings before the trunk


@dataclass
class NaFlexGenLipTrunkCfg:
    width: int = 1152  # transformer hidden size
    depth: int = 27
    num_heads: int = 16
    intermediate_size: int = 3072
    text_embed_dim: int = 1024  # token embedding / lm_head dim (projected to/from width)
    mrope_section: Tuple[int, int, int] = (12, 12, 12)
    rope_theta: float = 10000.0
    ls_init_value: float = 0.1
    drop_path_rate: float = 0.0
    gated_attention: bool = True
    use_swiglu_ffn: bool = True
    mrope_interleaved: bool = True
    hidden_act: str = 'silu'
    layer_norm_eps: float = 1e-6
    max_position_embeddings: int = 16384
    # Modern controls (same names/intent as the moderntext tower). Biases default off; the gated attention fuses
    # its gate into q_proj, so the gate bias rides attention_bias (no separate knob, as in Qwen3).
    attention_bias: bool = False  # qkv + out-proj (and the fused attention gate)
    mlp_bias: bool = False  # SwiGLU / MLP linears
    norm_type: str = 'layernorm'  # 'layernorm' or 'rmsnorm'; resolved to a norm_layer threaded through the blocks
    qk_norm: bool = False  # norm q and k (over head_dim, before RoPE) for bf16 logit stability (Qwen3-style)
    # When True, the generative (compute_loss) path compacts each row to [valid prefix ; valid text ; PAD]
    # instead of the fixed [prefix-block ; text-block] layout -- removes wasted padding between the prefix and
    # text (big win for variable-length audio). Default False = current block layout (existing runs unchanged).
    pack_prefix: bool = False
    # In-fusion (arXiv 2611.17334): extra prefix (image / audio) token only capacity in the first `prefix_layers`
    # blocks, zero init so the model starts as the plain shared trunk. `prefix_attn_delta` adds image only deltas
    # to the q (incl. the fused gate) / k / v / out projections (prefix tokens use W + dW),
    # `prefix_ffn_size` > 0 adds a prefix only SwiGLU / MLP branch of that hidden size on the norm2 output.
    prefix_layers: int = 0
    prefix_attn_delta: bool = True
    prefix_ffn_size: int = 0
    # Packed prefixes only: 'mask' computes dense branches, 'gather' projects each token with its routed
    # weights and runs the extra FFN only on prefix tokens. Gather builds indices once per packed forward;
    # its prefix count shares the existing packed-length host read (no extra CUDA synchronization).
    # Switching modes on a compiled model can trigger recompilation.
    prefix_routing: str = 'mask'
    # Attention backend for the trunk: None/'auto' -> 'sdpa', 'eager', 'sdpa' (dense prefix-LM mask),
    # or 'flex' (FlexAttention BlockMask; skips masked/padded/causal tiles without O(B*S^2) mask tensors).
    # 'varlen' is not supported because prefix-LM mixes bidirectional prefix and causal text within each row.
    attn_backend: Optional[str] = None


_ACT_FN = {
    'silu': F.silu,
    'gelu': F.gelu,
    'relu': F.relu,
}


def _make_norm_layer(
        norm_type: str,
        eps: float,
        cast_dtype: Optional[torch.dtype] = None,
) -> Callable[[int], nn.Module]:
    """Resolve the trunk norm flavor to a ``dim -> Module`` factory (threaded through the blocks, moderntext-style)."""
    fp32_norm = cast_dtype in (torch.float16, torch.bfloat16)
    if norm_type == 'layernorm':
        cls = LayerNormFp32 if fp32_norm else nn.LayerNorm
        return lambda dim: cls(dim, eps=eps)
    if norm_type == 'rmsnorm':
        cls = RmsNormFp32 if fp32_norm else nn.RMSNorm
        return lambda dim: cls(dim, eps=eps)
    raise ValueError(f"unknown genlip norm_type={norm_type!r}")


# ---------------------------------------------------------------------------------------------------------------------
# Rotary (interleaved MRoPE)
# ---------------------------------------------------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension to the first (negated)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_interleaved_mrope(freqs: torch.Tensor, mrope_section: Tuple[int, int, int]) -> torch.Tensor:
    """Reorganize chunked ``[T..H..W..]`` frequencies into interleaved ``[THWTHW..]``.

    Args:
        freqs: Per-axis frequencies of shape ``(3, B, S, head_dim // 2)``.
        mrope_section: Channel split for the temporal, height and width axes.

    Returns:
        Interleaved frequencies of shape ``(B, S, head_dim // 2)``.
    """
    freqs_t = freqs[0].clone()  # start from the temporal axis, overwrite H/W channels
    for dim, offset in enumerate((1, 2), start=1):  # H, W
        length = mrope_section[dim] * 3
        idx = slice(offset, length, 3)
        freqs_t[..., idx] = freqs[dim, ..., idx]
    return freqs_t


def apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply interleaved-MRoPE cos/sin to query and key tensors.

    Args:
        q: Query of shape ``(B, num_heads, S, head_dim)``.
        k: Key of shape ``(B, num_heads, S, head_dim)``.
        cos: Cosine of shape ``(B, S, head_dim)``.
        sin: Sine of shape ``(B, S, head_dim)``.
        unsqueeze_dim: Dimension to unsqueeze cos/sin on so they broadcast over heads.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class GenLipRotaryEmbedding(nn.Module):
    """3-axis multimodal rotary position embedding (interleaved MRoPE)."""

    def __init__(self, cfg: NaFlexGenLipTrunkCfg):
        super().__init__()
        head_dim = cfg.width // cfg.num_heads
        if sum(cfg.mrope_section) != head_dim // 2:
            raise ValueError(
                f"sum(mrope_section)={sum(cfg.mrope_section)} must equal head_dim//2={head_dim // 2} "
                f"(head_dim={head_dim}). Check num_heads/width vs mrope_section."
            )
        self.mrope_section = tuple(cfg.mrope_section)
        self.mrope_interleaved = cfg.mrope_interleaved
        self.head_dim = head_dim
        self.rope_theta = cfg.rope_theta
        self.register_buffer('inv_freq', self._compute_inv_freq(), persistent=False)

    def _compute_inv_freq(self, device: Optional[torch.device] = None) -> torch.Tensor:
        exponent = torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=device).float() / self.head_dim
        return 1.0 / (self.rope_theta ** exponent)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Rebuild in fp32 after device/dtype conversion; upcasting cannot recover rounded frequencies.
        self.inv_freq = self._compute_inv_freq(self.inv_freq.device)
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin for the given position ids.

        Args:
            x: A tensor only used for device/dtype reference.
            position_ids: Long tensor of shape ``(3, B, S)`` with T/H/W positions.

        Returns:
            ``(cos, sin)`` each of shape ``(B, S, head_dim)`` cast to ``x.dtype``.
        """
        # Wrappers such as FSDP can cast buffers without calling _apply.
        inv_freq = self.inv_freq
        if inv_freq.dtype != torch.float32:
            inv_freq = self._compute_inv_freq(inv_freq.device)
        inv_freq = inv_freq[None, None, :, None].expand(3, position_ids.shape[1], -1, 1)
        pos = position_ids[:, :, None, :].float()  # (3, B, 1, S)
        device_type = x.device.type if x.device.type != 'mps' else 'cpu'
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq @ pos).transpose(2, 3)  # (3, B, S, head_dim//2)
            if self.mrope_interleaved:
                freqs = apply_interleaved_mrope(freqs, self.mrope_section)  # (B, S, head_dim//2)
            else:
                freqs = freqs[0]
            emb = torch.cat((freqs, freqs), dim=-1)  # (B, S, head_dim)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ---------------------------------------------------------------------------------------------------------------------
# In-fusion prefix token routing
# ---------------------------------------------------------------------------------------------------------------------
class PackedPrefixRoute(NamedTuple):
    """Disjoint indices into flattened ``(B, S)`` tokens; other_idx includes text and padding."""

    prefix_idx: torch.Tensor
    other_idx: torch.Tensor

    @classmethod
    def from_mask(cls, prefix_mask: torch.Tensor, num_prefix: Optional[int] = None) -> 'PackedPrefixRoute':
        """Build once at the packing boundary, outside the transformer blocks.

        Args:
            prefix_mask: ``(B, S)`` bool, True for prefix tokens.
            num_prefix: The mask's True count as a host int, when the caller already has it (e.g. read along w/
                the packed length). The indices are then built w/o a host sync (``nonzero_static``), otherwise the
                count is read from the device (one sync).
        """
        mask = prefix_mask.bool().flatten()
        if num_prefix is None:
            num_prefix = int(mask.sum())
        # NOTE a wrong num_prefix pads w/ -1 (or truncates), the caller must pass the exact count
        prefix_idx = torch.nonzero_static(mask, size=num_prefix).squeeze(1)
        other_idx = torch.nonzero_static(~mask, size=mask.numel() - num_prefix).squeeze(1)
        return cls(prefix_idx, other_idx)

    def prefix(self, x: torch.Tensor) -> torch.Tensor:
        """The prefix tokens of ``x`` ``(B, S, ...)``, flattened ``(num_prefix, ...)``."""
        return x.flatten(0, 1).index_select(0, self.prefix_idx)

    def split(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """``x`` ``(B, S, ...)`` -> flattened ``(prefix tokens, other tokens)``."""
        flat = x.flatten(0, 1)
        return flat.index_select(0, self.prefix_idx), flat.index_select(0, self.other_idx)

    def merge(self, prefix: torch.Tensor, other: torch.Tensor, batch_shape: Tuple[int, int]) -> torch.Tensor:
        """Inverse of :meth:`split`, back to ``(*batch_shape, ...)``."""
        out = prefix.new_empty(prefix.shape[0] + other.shape[0], *prefix.shape[1:])
        # every position is written exactly once (padding is in other_idx)
        out.index_copy_(0, self.prefix_idx, prefix)
        out.index_copy_(0, self.other_idx, other)
        return out.view(*batch_shape, *prefix.shape[1:])


# Prefix (image / audio) token selection: an int n (first n positions of every row; n >= S for encoder-only
# sequences), a (B, S) bool mask (dense packed routing), or precomputed indices (gather packed routing).
PrefixTokens = Union[int, torch.Tensor, PackedPrefixRoute, None]


def _validate_prefix_routing(routing: str) -> None:
    if routing not in ('mask', 'gather'):
        raise ValueError(f"prefix_routing={routing!r} must be 'mask' or 'gather'")


def _has_prefix_tokens(prefix_tokens: PrefixTokens) -> bool:
    # NOTE masks/routes may select no tokens; avoid data dependent checks (host sync).
    return prefix_tokens is not None and (not isinstance(prefix_tokens, int) or prefix_tokens > 0)


def prefix_linear(
        x: torch.Tensor,
        lin: nn.Linear,
        delta: Optional[torch.Tensor],
        prefix_tokens: PrefixTokens,
) -> torch.Tensor:
    """``lin(x)``, w/ the prefix tokens projected by ``(W + delta)``."""
    if delta is None or not _has_prefix_tokens(prefix_tokens):
        return lin(x)
    weight = lin.weight + delta
    if isinstance(prefix_tokens, int):
        if prefix_tokens >= x.shape[1]:
            return F.linear(x, weight, lin.bias)  # prefix only (encoder) pass
        # block layout: the prefix is a slice, one matmul per modality
        pre = F.linear(x[:, :prefix_tokens], weight, lin.bias)
        return torch.cat([pre, lin(x[:, prefix_tokens:])], dim=1)
    if isinstance(prefix_tokens, PackedPrefixRoute):
        x_pre, x_other = prefix_tokens.split(x)
        return prefix_tokens.merge(F.linear(x_pre, weight, lin.bias), lin(x_other), x.shape[:2])
    # per token mask: masked dense (both projections over all tokens)
    return torch.where(prefix_tokens[..., None], F.linear(x, weight, lin.bias), lin(x))


def prefix_residual(
        y: torch.Tensor,
        x: torch.Tensor,
        fn: Optional[nn.Module],
        prefix_tokens: PrefixTokens,
) -> torch.Tensor:
    """``y + fn(x)`` for the prefix tokens, ``y`` for the rest."""
    if fn is None or not _has_prefix_tokens(prefix_tokens):
        return y
    if isinstance(prefix_tokens, int):
        if prefix_tokens >= x.shape[1]:
            return y + fn(x)
        return torch.cat([y[:, :prefix_tokens] + fn(x[:, :prefix_tokens]), y[:, prefix_tokens:]], dim=1)
    if isinstance(prefix_tokens, PackedPrefixRoute):
        extra = fn(prefix_tokens.prefix(x))
        return y.flatten(0, 1).index_add(0, prefix_tokens.prefix_idx, extra).view_as(y)
    return torch.where(prefix_tokens[..., None], y + fn(x), y)


# ---------------------------------------------------------------------------------------------------------------------
# Attention / FFN / blocks
# ---------------------------------------------------------------------------------------------------------------------
class GenLipAttention(nn.Module):
    """Multi-head self-attention with optional gating, MRoPE, and an SDPA backend."""

    def __init__(
            self,
            cfg: NaFlexGenLipTrunkCfg,
            bias: bool = True,
            norm_layer: Optional[Callable[[int], nn.Module]] = None,
            prefix_delta: bool = False,
    ):
        super().__init__()
        self.width = cfg.width
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.width // cfg.num_heads
        self.scale = self.head_dim ** -0.5
        self.gated_attention = cfg.gated_attention
        self.attn_backend = resolve_attn_backend(cfg.attn_backend, supported=PREFIX_LM_ATTN_BACKENDS)

        # The gate is fused into q_proj (extra width chunk), so it shares q_proj's bias (Qwen3-style coupling).
        self.k_proj = nn.Linear(self.width, self.width, bias=bias)
        self.v_proj = nn.Linear(self.width, self.width, bias=bias)
        self.q_proj = nn.Linear(self.width, self.width * 2 if self.gated_attention else self.width, bias=bias)
        self.out_proj = nn.Linear(self.width, self.width, bias=bias)
        # qk-norm over head_dim (applied before RoPE) for bf16 logit stability; follows norm_type, default RMSNorm.
        qk_norm_layer = norm_layer if norm_layer is not None else (lambda d: nn.RMSNorm(d, eps=cfg.layer_norm_eps))
        self.q_norm = qk_norm_layer(self.head_dim) if cfg.qk_norm else nn.Identity()
        self.k_norm = qk_norm_layer(self.head_dim) if cfg.qk_norm else nn.Identity()
        if prefix_delta:
            # in-fusion: prefix token only weight deltas, zero init (prefix tokens start w/ the shared weights).
            # The q delta covers the fused gate chunk too.
            self.q_delta = nn.Parameter(torch.empty_like(self.q_proj.weight))
            self.k_delta = nn.Parameter(torch.empty_like(self.k_proj.weight))
            self.v_delta = nn.Parameter(torch.empty_like(self.v_proj.weight))
            self.out_delta = nn.Parameter(torch.empty_like(self.out_proj.weight))
        else:
            self.q_delta = self.k_delta = self.v_delta = self.out_delta = None
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        """Zero direct attention deltas; child modules manage their own defaults."""
        for param in (self.q_delta, self.k_delta, self.v_delta, self.out_delta):
            if param is not None:
                param.zero_()

    def set_attn_backend(self, backend: Optional[str] = None) -> None:
        self.attn_backend = resolve_attn_backend(backend, supported=PREFIX_LM_ATTN_BACKENDS)

    def forward(
            self,
            x: torch.Tensor,
            attn_mask: Any,
            cos: torch.Tensor,
            sin: torch.Tensor,
            prefix_tokens: PrefixTokens = None,
    ) -> torch.Tensor:
        """Args:
            x: Hidden states of shape ``(B, S, width)``.
            attn_mask: Boolean mask ``(B, 1, S, S)`` / ``(B, 1, 1, S)`` or FlexAttention ``BlockMask``.
            cos: MRoPE cosine of shape ``(B, S, head_dim)``.
            sin: MRoPE sine of shape ``(B, S, head_dim)``.
            prefix_tokens: Prefix token selection for the in-fusion deltas (see :func:`prefix_linear`).
        """
        bs, seq_len, _ = x.shape

        q, k, v = self._qkv(x, prefix_tokens)
        if self.gated_attention:
            q, gate = q.chunk(2, dim=-1)
            gate = gate.reshape(bs, seq_len, self.num_heads, self.head_dim)

        q = q.view(bs, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bs, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bs, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k = self.q_norm(q), self.k_norm(k)  # qk-norm over head_dim, before RoPE (Qwen3 order)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        q, k = q.to(v.dtype), k.to(v.dtype)

        attn_out = self_attention(q, k, v, attn_mask=attn_mask, backend=self.attn_backend)  # (B, H, S, head_dim)
        attn_out = attn_out.transpose(1, 2)  # (B, S, H, head_dim)

        if self.gated_attention:
            attn_out = attn_out * torch.sigmoid(gate)

        attn_out = attn_out.reshape(bs, seq_len, self.width)
        return prefix_linear(attn_out, self.out_proj, self.out_delta, prefix_tokens)

    def _qkv(self, x: torch.Tensor, prefix_tokens: PrefixTokens) -> List[torch.Tensor]:
        projs = ((self.q_proj, self.q_delta), (self.k_proj, self.k_delta), (self.v_proj, self.v_delta))
        if isinstance(prefix_tokens, PackedPrefixRoute) and self.q_delta is not None:
            # gather routing: split the shared input once for the q / k / v projections
            x_pre, x_other = prefix_tokens.split(x)
            return [
                prefix_tokens.merge(F.linear(x_pre, lin.weight + delta, lin.bias), lin(x_other), x.shape[:2])
                for lin, delta in projs
            ]
        return [prefix_linear(x, lin, delta, prefix_tokens) for lin, delta in projs]


class GenLipSwiGLUFFN(nn.Module):
    def __init__(self, cfg: NaFlexGenLipTrunkCfg, bias: bool = True, hidden_size: Optional[int] = None):
        super().__init__()
        hidden_size = hidden_size or cfg.intermediate_size
        self.act = _ACT_FN[cfg.hidden_act]
        self.fc1 = nn.Linear(cfg.width, hidden_size, bias=bias)
        self.gate_fc = nn.Linear(cfg.width, hidden_size, bias=bias)
        self.fc2 = nn.Linear(hidden_size, cfg.width, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.gate_fc(x)) * self.fc1(x))


class GenLipMLP(nn.Module):
    def __init__(self, cfg: NaFlexGenLipTrunkCfg, bias: bool = True, hidden_size: Optional[int] = None):
        super().__init__()
        hidden_size = hidden_size or cfg.intermediate_size
        self.act = _ACT_FN[cfg.hidden_act]
        self.fc1 = nn.Linear(cfg.width, hidden_size, bias=bias)
        self.fc2 = nn.Linear(hidden_size, cfg.width, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class GenLipLayerScale(nn.Module):
    def __init__(self, width: int, init_value: float = 0.1):
        super().__init__()
        self.lambda1 = nn.Parameter(init_value * torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.lambda1.to(x.dtype)


class GenLipBlock(nn.Module):
    """Pre-norm transformer block: gated attention + SwiGLU, with LayerScale and DropPath."""

    def __init__(
            self,
            cfg: NaFlexGenLipTrunkCfg,
            norm_layer: Callable[[int], nn.Module],
            attn_bias: bool = True,
            mlp_bias: bool = True,
            prefix_infusion: bool = False,
    ):
        super().__init__()
        self.layer_norm1 = norm_layer(cfg.width)
        self.self_attn = GenLipAttention(
            cfg, bias=attn_bias, norm_layer=norm_layer, prefix_delta=prefix_infusion and cfg.prefix_attn_delta)
        self.layer_norm2 = norm_layer(cfg.width)
        mlp_layer = GenLipSwiGLUFFN if cfg.use_swiglu_ffn else GenLipMLP
        self.mlp = mlp_layer(cfg, bias=mlp_bias)
        # in-fusion: prefix token only FFN branch on the same norm2 output, added to the shared FFN output
        # (output projection zero init in init_genlm_weights)
        if prefix_infusion and cfg.prefix_ffn_size > 0:
            self.prefix_mlp = mlp_layer(cfg, bias=mlp_bias, hidden_size=cfg.prefix_ffn_size)
        else:
            self.prefix_mlp = None

        use_ls = cfg.ls_init_value is not None and cfg.ls_init_value > 1e-6
        self.layer_scale1 = GenLipLayerScale(cfg.width, cfg.ls_init_value) if use_ls else nn.Identity()
        self.layer_scale2 = GenLipLayerScale(cfg.width, cfg.ls_init_value) if use_ls else nn.Identity()

        if cfg.drop_path_rate > 1e-6:
            if DropPath is None:
                raise ImportError("timm is required for drop_path_rate > 0 (timm.layers.DropPath).")
            self.drop_path = DropPath(cfg.drop_path_rate)
        else:
            self.drop_path = nn.Identity()

    def forward(
            self,
            x: torch.Tensor,
            attn_mask: Optional[torch.Tensor],
            cos: torch.Tensor,
            sin: torch.Tensor,
            prefix_tokens: PrefixTokens = None,
    ) -> torch.Tensor:
        x = x + self.drop_path(self.layer_scale1(
            self.self_attn(self.layer_norm1(x), attn_mask, cos, sin, prefix_tokens)))
        h = self.layer_norm2(x)
        x = x + self.drop_path(self.layer_scale2(prefix_residual(self.mlp(h), h, self.prefix_mlp, prefix_tokens)))
        return x


class GenLipTrunk(nn.Module):
    """Stack of GenLIP blocks followed by a final LayerNorm (``ln_post``)."""

    def __init__(self, cfg: NaFlexGenLipTrunkCfg, cast_dtype: Optional[torch.dtype] = None):
        super().__init__()
        _validate_prefix_routing(cfg.prefix_routing)
        norm_layer = _make_norm_layer(cfg.norm_type, cfg.layer_norm_eps, cast_dtype=cast_dtype)
        if not 0 <= cfg.prefix_layers <= cfg.depth:
            raise ValueError(f"prefix_layers={cfg.prefix_layers} must be in [0, depth={cfg.depth}]")
        if cfg.prefix_ffn_size < 0:
            raise ValueError(f"prefix_ffn_size={cfg.prefix_ffn_size} must be >= 0")
        self.has_prefix_infusion = cfg.prefix_layers > 0 and (cfg.prefix_attn_delta or cfg.prefix_ffn_size > 0)
        self.attn_backend = resolve_attn_backend(cfg.attn_backend, supported=PREFIX_LM_ATTN_BACKENDS)
        self.layers = nn.ModuleList([
            GenLipBlock(
                cfg, norm_layer, attn_bias=cfg.attention_bias, mlp_bias=cfg.mlp_bias,
                prefix_infusion=i < cfg.prefix_layers,
            )
            for i in range(cfg.depth)
        ])
        self.ln_post = norm_layer(cfg.width)
        self.grad_checkpointing = False

    def set_attn_backend(self, backend: Optional[str] = None) -> None:
        resolved = resolve_attn_backend(backend, supported=PREFIX_LM_ATTN_BACKENDS)
        self.attn_backend = resolved
        for layer in self.layers:
            layer.self_attn.set_attn_backend(resolved)

    def forward(
            self,
            x: torch.Tensor,
            attn_mask: Optional[torch.Tensor],
            cos: torch.Tensor,
            sin: torch.Tensor,
            prefix_tokens: PrefixTokens = None,
    ) -> torch.Tensor:
        """``prefix_tokens`` selects the prefix (image / audio) tokens for the in-fusion params: the prefix
        length (int, block layout, >= S for a prefix only pass), a ``(B, S)`` bool mask, or a
        :class:`PackedPrefixRoute` (packed layout)."""
        for layer in self.layers:
            if self.grad_checkpointing and self.training and not torch.jit.is_scripting():
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, attn_mask, cos, sin, prefix_tokens, use_reentrant=False)
            else:
                x = layer(x, attn_mask, cos, sin, prefix_tokens)
        return self.ln_post(x)


# ---------------------------------------------------------------------------------------------------------------------
# Patch embedding (timm NaFlexVit linear-patch-embed style)
# ---------------------------------------------------------------------------------------------------------------------
class GenLipPatchEmbed(nn.Module):
    """Linear patch embedding over ``[B, N, P*P*C]`` with optional factorized absolute positions."""

    def __init__(
            self,
            vision_cfg: NaFlexGenLipVisionCfg,
            width: int,
            norm_eps: float = 1e-6,
            norm_layer: Optional[Callable[[int], nn.Module]] = None,
            cast_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        patch_dim = vision_cfg.patch_size * vision_cfg.patch_size * vision_cfg.in_chans
        fp32_norm = cast_dtype in (torch.float16, torch.bfloat16)
        # norm_pre follows the trunk norm policy when supplied; defaults to LayerNorm (back-compat).
        if norm_layer is None:
            ln_cls = LayerNormFp32 if fp32_norm else nn.LayerNorm
            norm_layer = lambda dim: ln_cls(dim, eps=norm_eps)
        # input_norm is fixed to LayerNorm: its mean-centering is meaningful on raw (non-zero-mean) patch input.
        input_norm_cls = LayerNormFp32 if fp32_norm else nn.LayerNorm
        self.norm_input = input_norm_cls(patch_dim) if vision_cfg.input_norm else None
        self.proj = nn.Linear(patch_dim, width, bias=vision_cfg.proj_bias)
        # Optional post-projection norm: equalizes this modality's stream scale entering the shared trunk
        # (pre-norm blocks only normalize branch inputs; the residual stream carries raw embed scales).
        self.norm_pre = norm_layer(width) if vision_cfg.pre_norm else nn.Identity()
        if vision_cfg.pos_embed not in ('none', 'factorized'):
            raise ValueError(f"unknown pos_embed={vision_cfg.pos_embed!r}")
        self.pos_embed_ar_preserving = vision_cfg.pos_embed_ar_preserving
        self.pos_embed_y: Optional[nn.Parameter] = None
        self.pos_embed_x: Optional[nn.Parameter] = None
        if vision_cfg.pos_embed == 'factorized':
            if vision_cfg.pos_embed_size < 1:
                raise ValueError('pos_embed_size must be positive')
            self.pos_embed_y = nn.Parameter(torch.empty(vision_cfg.pos_embed_size, width))
            self.pos_embed_x = nn.Parameter(torch.empty(vision_cfg.pos_embed_size, width))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        """Initialize direct position parameters; child modules manage their own defaults."""
        for param in self.pos_embed_params():
            nn.init.normal_(param, std=0.02)

    def pos_embed_params(self):
        return tuple(p for p in (self.pos_embed_y, self.pos_embed_x) if p is not None)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {
            name for name, param in (('pos_embed_y', self.pos_embed_y), ('pos_embed_x', self.pos_embed_x))
            if param is not None
        }

    def forward(
            self,
            patches: torch.Tensor,
            patch_coord: Optional[torch.Tensor] = None,
            patch_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.norm_input is not None:
            patches = self.norm_input(patches)
        x = self.proj(patches)
        if self.pos_embed_y is not None or self.pos_embed_x is not None:
            if patch_coord is None:
                raise ValueError('factorized pos_embed needs patch_coord')
            pos = factorized_pos_embed(
                self.pos_embed_y, self.pos_embed_x, patch_coord, patch_valid, self.pos_embed_ar_preserving,
            )
            x = x + pos.to(x.dtype)
        return self.norm_pre(x)


# ---------------------------------------------------------------------------------------------------------------------
# Mask / position-id builders for the no-packing "rows" batch
# ---------------------------------------------------------------------------------------------------------------------
def build_prefix_lm_mask(patch_valid: torch.Tensor, text_valid: torch.Tensor) -> torch.Tensor:
    """Build a boolean prefix-LM attention mask for ``[image_patches ; text_tokens]`` rows.

    Allowed pairs: image<->image (bidirectional), text->text (causal), text->image. Image never attends to
    text. Padding keys are removed. The diagonal is forced True so SDPA never sees a fully-masked query row.

    Args:
        patch_valid: ``(B, Ni)`` bool, True for valid image patches.
        text_valid: ``(B, Lt)`` bool, True for valid (non-pad) caption tokens.

    Returns:
        Boolean mask of shape ``(B, 1, S, S)`` with ``S = Ni + Lt`` (True means the pair may attend).
    """
    pv = patch_valid.bool()
    tv = text_valid.bool()
    b, ni = pv.shape
    lt = tv.shape[1]
    s = ni + lt
    device = pv.device

    valid = torch.cat([pv, tv], dim=1)  # (B, S)
    is_img = torch.zeros(s, dtype=torch.bool, device=device)
    is_img[:ni] = True
    is_txt = ~is_img

    causal = torch.tril(torch.ones(s, s, dtype=torch.bool, device=device))
    allowed = (
        (is_img[:, None] & is_img[None, :])
        | (is_txt[:, None] & is_txt[None, :] & causal)
        | (is_txt[:, None] & is_img[None, :])
    )  # (S, S)
    allowed = allowed[None].expand(b, s, s).clone()
    allowed &= valid[:, None, :]  # remove padding keys

    idx = torch.arange(s, device=device)
    allowed[:, idx, idx] = True  # guard against all-masked query rows
    return allowed.unsqueeze(1)


def build_prefix_lm_attn_mask(
        patch_valid: torch.Tensor,
        text_valid: torch.Tensor,
        attn_backend: str = 'sdpa',
) -> Any:
    """Prefix-LM mask for ``[prefix ; text]`` rows: FlexAttention ``BlockMask`` for ``'flex'``, else dense bool."""
    if attn_backend == 'flex' and flex_supported(patch_valid):
        key_valid = torch.cat([patch_valid.bool(), text_valid.bool()], dim=1)
        return build_prefix_lm_block_mask(key_valid, patch_valid.shape[1])
    return build_prefix_lm_mask(patch_valid, text_valid)


def build_packed_prefix_lm_mask(prefix_pos: torch.Tensor, text_pos: torch.Tensor) -> torch.Tensor:
    """Prefix-LM mask for the packed ``[valid prefix ; valid text ; PAD]`` layout, shape ``(B, 1, T, T)``.

    Same allowed pairs as :func:`build_prefix_lm_mask` (prefix<->prefix bidirectional, text->text causal,
    text->prefix), but the prefix/text split is per-row (``prefix_pos``/``text_pos`` are ``(B, T)`` boolean
    masks marking each row's prefix and text positions); trailing PAD positions are masked, diagonal forced.
    """
    b, t = prefix_pos.shape
    device = prefix_pos.device
    valid = prefix_pos | text_pos
    causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=device))
    allowed = (
        (prefix_pos[:, :, None] & prefix_pos[:, None, :])
        | (text_pos[:, :, None] & text_pos[:, None, :] & causal[None])
        | (text_pos[:, :, None] & prefix_pos[:, None, :])
    )
    allowed = allowed & valid[:, None, :]  # remove padding keys
    idx = torch.arange(t, device=device)
    allowed[:, idx, idx] = True  # guard against all-masked query rows (the trailing PAD)
    return allowed.unsqueeze(1)


def pack_prefix_sequence(
        prefix_emb: torch.Tensor,
        prefix_valid: torch.Tensor,
        block_pos: torch.Tensor,
        text_emb: torch.Tensor,
        text_valid: torch.Tensor,
        seq_len: Optional[int] = None,
        attn_backend: str = 'sdpa',
) -> Tuple[torch.Tensor, torch.Tensor, Any, torch.Tensor, torch.Tensor]:
    """Compact each row to ``[valid prefix ; valid text ; PAD]`` (drops the padding between prefix and text).

    Assumes valid tokens are front-contiguous (the NaFlex collate / variable-text collate pad at the end).

    Args:
        prefix_emb: ``(B, Np, W)`` embedded prefix (image/audio) tokens.
        prefix_valid: ``(B, Np)`` bool.
        block_pos: ``(3, B, Np + Nt)`` MRoPE position ids from the standard block builder (prefix positions
            then continuing text positions) -- compacted here rather than recomputed.
        text_emb: ``(B, Nt, W)`` embedded caption tokens.
        text_valid: ``(B, Nt)`` bool.
        seq_len: The packed length ``max_i(k_i + m_i)`` as a host int, when the caller already read it (read from
            the device here otherwise, a host sync).

    Returns:
        ``(combined_emb (B,T,W), combined_pos (3,B,T), attn_mask (B,1,T,T), prefix_lens (B,), text_lens (B,))``
        with ``T = max_i(k_i + m_i)``.
    """
    b, n_prefix, width = prefix_emb.shape
    n_text = text_emb.shape[1]
    device = prefix_emb.device
    k = prefix_valid.bool().sum(dim=1)  # (B,) valid prefix lengths
    m = text_valid.bool().sum(dim=1)    # (B,) valid text lengths
    seq_t = int((k + m).amax().item()) if seq_len is None else seq_len

    cols = torch.arange(seq_t, device=device)
    prefix_dst = cols[None, :] < k[:, None]                                          # (B, T)
    text_dst = (cols[None, :] >= k[:, None]) & (cols[None, :] < (k + m)[:, None])     # (B, T)
    prefix_src = torch.arange(n_prefix, device=device)[None, :] < k[:, None]          # (B, Np) front-valid
    text_src = torch.arange(n_text, device=device)[None, :] < m[:, None]              # (B, Nt) front-valid

    # Match the unpacked torch.cat: AMP can leave identity-projected text in fp32
    # while the prefix projection produces bf16/fp16. Indexed writes need matching dtypes.
    dtype = torch.promote_types(prefix_emb.dtype, text_emb.dtype)
    combined = prefix_emb.new_zeros(b, seq_t, width, dtype=dtype)
    combined[prefix_dst] = prefix_emb[prefix_src].to(dtype)
    combined[text_dst] = text_emb[text_src].to(dtype)

    pos = block_pos.new_zeros(3, b, seq_t)
    pos[:, prefix_dst] = block_pos[:, :, :n_prefix][:, prefix_src]
    pos[:, text_dst] = block_pos[:, :, n_prefix:][:, text_src]

    if attn_backend == 'flex' and flex_supported(prefix_valid):
        attn_mask = build_packed_prefix_lm_block_mask(k, m, seq_t)
    else:
        attn_mask = build_packed_prefix_lm_mask(prefix_dst, text_dst)
    return combined, pos, attn_mask, k, m


def packed_caption_loss(
        model,
        prefix_emb,
        prefix_valid,
        block_pos,
        text,
        text_valid,
        z_loss=False,
        compute_dtype=torch.float32,
        chunk_size=4096,
):
    """Fused autoregressive caption CE over the packed ``[valid prefix ; valid text ; PAD]`` layout.

    Returns unweighted ``(ce, z)`` components (``z`` None when ``z_loss`` is off); objective
    weighting happens task/loss-side.

    Shared by GenLIP and GenLAP (``model`` supplies ``embed_text``/``rotary``/``trunk``/``out_proj``/
    ``lm_head``). ``prefix_emb`` is the embedded image/audio tokens; ``block_pos`` is the standard block MRoPE
    position ids ``(3, B, Np+Nt)``. The trunk runs on the compacted sequence (length ``max_i(k_i+m_i)``), and
    the loss gathers each row's text-predicting window ``[k_i-1, k_i+m_i-1)`` -- so the first caption token is
    predicted from the last *valid* prefix token (not a padding slot, as the fixed-block layout would).
    """
    _validate_prefix_routing(model.prefix_routing)
    gather = model.trunk.has_prefix_infusion and model.prefix_routing == 'gather'
    seq_len = num_prefix = None
    if gather:
        # one host read for the packed length and the routed prefix token count (no extra sync for the route)
        k = prefix_valid.bool().sum(dim=1)
        seq_len, num_prefix = torch.stack([(k + text_valid.bool().sum(dim=1)).amax(), k.sum()]).tolist()
    text_emb = model.embed_text(text)
    combined, pos, attn_mask, k, m = pack_prefix_sequence(
        prefix_emb, prefix_valid, block_pos, text_emb, text_valid,
        seq_len=seq_len, attn_backend=model.trunk.attn_backend,
    )
    cos, sin = model.rotary(combined, pos)
    cols = torch.arange(combined.shape[1], device=combined.device)
    prefix_tokens = None
    if model.trunk.has_prefix_infusion:
        prefix_tokens = cols[None, :] < k[:, None]  # (B, T) each row's prefix positions
        if gather:
            prefix_tokens = PackedPrefixRoute.from_mask(prefix_tokens, num_prefix=num_prefix)
    hidden = model.out_proj(model.trunk(combined, attn_mask, cos, sin, prefix_tokens))  # (B, T, text_embed_dim)

    pred_dst = (cols[None, :] >= (k - 1)[:, None]) & (cols[None, :] < (k + m - 1)[:, None])  # (B, T)
    text_src = torch.arange(text.shape[1], device=text.device)[None, :] < m[:, None]         # (B, Nt)
    pred = hidden[pred_dst]   # (sum(m), D) row-major
    target = text[text_src]   # (sum(m),) valid caption tokens, row-major aligned (all valid -> no ignore)
    return fused_linear_cross_entropy(
        pred, model.lm_head.weight, target, bias=model.lm_head.bias, ignore_index=-100,
        chunk_size=chunk_size, z_loss=z_loss, compute_dtype=compute_dtype,
    )


def build_patch_attn_mask(patch_valid: torch.Tensor, attn_backend: str = 'sdpa') -> Any:
    """Bidirectional patch mask: FlexAttention ``BlockMask`` for ``'flex'``, else compact ``(B, 1, 1, Ni)`` bool."""
    if attn_backend == 'flex' and flex_supported(patch_valid):
        return build_flex_padding_mask(guard_all_invalid_rows(patch_valid))
    return patch_valid.bool()[:, None, None, :]


def build_image_position_ids(patch_coord: torch.Tensor, patch_valid: torch.Tensor) -> torch.Tensor:
    """3-axis MRoPE position ids for image patches: ``t=0, h=coord_y, w=coord_x``. Shape ``(3, B, Ni)``."""
    b, ni, _ = patch_coord.shape
    pos = patch_coord.new_zeros((3, b, ni), dtype=torch.long)
    pos[1] = patch_coord[..., 0].long()  # height (y)
    pos[2] = patch_coord[..., 1].long()  # width (x)
    return pos


def build_mrope_position_ids(
        patch_coord: torch.Tensor,
        patch_valid: torch.Tensor,
        text_valid: torch.Tensor,
) -> torch.Tensor:
    """3-axis MRoPE position ids for the concatenated ``[image ; text]`` sequence, shape ``(3, B, S)``.

    Image patches use ``t=0`` and their ``(h, w)`` grid coordinates. Text tokens use a single running 1-D index
    (broadcast to all three axes) that starts just after the image's spatial extent, per Qwen2-VL MRoPE.
    """
    b, ni, _ = patch_coord.shape
    lt = text_valid.shape[1]
    device = patch_coord.device

    pos = torch.zeros(3, b, ni + lt, dtype=torch.long, device=device)
    h = patch_coord[..., 0].long()
    w = patch_coord[..., 1].long()
    pos[1, :, :ni] = h
    pos[2, :, :ni] = w

    # text starts after max spatial position over valid patches: max(H, W)
    pv = patch_valid.bool()
    h_valid = torch.where(pv, h, torch.zeros_like(h))
    w_valid = torch.where(pv, w, torch.zeros_like(w))
    text_start = torch.maximum(h_valid.amax(dim=1), w_valid.amax(dim=1)) + 1  # (B,)
    text_pos = text_start[:, None] + torch.arange(lt, device=device)[None, :]  # (B, Lt)
    pos[:, :, ni:] = text_pos[None].expand(3, b, lt)
    return pos


# ---------------------------------------------------------------------------------------------------------------------
# Vision-encoder-only adapter + top-level model
# ---------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def init_genlm_weights(model: nn.Module, std: float = 0.02) -> None:
    """Initialize GenLIP/GenLAP trunk weights (modality-agnostic; shared by the image and audio models)."""
    def _init(module: nn.Module):
        if isinstance(module, GenLipAttention):
            nn.init.xavier_uniform_(module.q_proj.weight)
            nn.init.xavier_uniform_(module.k_proj.weight)
            nn.init.xavier_uniform_(module.v_proj.weight)
            nn.init.xavier_uniform_(module.out_proj.weight)
            for lin in (module.q_proj, module.k_proj, module.v_proj, module.out_proj):
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
        elif isinstance(module, (GenLipSwiGLUFFN, GenLipMLP)):
            for name, lin in module.named_children():
                if isinstance(lin, nn.Linear):
                    nn.init.xavier_uniform_(lin.weight)
                    if lin.bias is not None:
                        nn.init.normal_(lin.bias, std=1e-6)
        elif isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    # apply generic init first, then specialize attention/ffn (so nn.Linear default doesn't clobber them)
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Embedding, nn.LayerNorm)):
            _init(module)
    for module in model.modules():
        if isinstance(module, (GenLipAttention, GenLipSwiGLUFFN, GenLipMLP)):
            _init(module)
    # in-fusion params start as a no-op (the model is the plain shared trunk at init)
    for module in model.modules():
        if isinstance(module, GenLipAttention):
            for delta in (module.q_delta, module.k_delta, module.v_delta, module.out_delta):
                if delta is not None:
                    nn.init.zeros_(delta)
        elif isinstance(module, GenLipBlock) and module.prefix_mlp is not None:
            nn.init.zeros_(module.prefix_mlp.fc2.weight)
            if module.prefix_mlp.fc2.bias is not None:
                nn.init.zeros_(module.prefix_mlp.fc2.bias)
        elif hasattr(module, 'pos_embed_params'):
            for param in module.pos_embed_params():
                nn.init.normal_(param, std=std)


class NaFlexGenLipVisualAdapter(nn.Module):
    """Vision-encoder face of the model: runs image patches through the shared trunk and pools features.

    Holds references (not copies) to the shared patch-embed / trunk / rotary so the LM and the vision encoder
    use the same weights. Exposes the attributes open_clip's NaFlex pipeline and factory expect on ``visual``.
    """

    def __init__(
            self,
            patch_embed: GenLipPatchEmbed,
            trunk: GenLipTrunk,
            rotary: GenLipRotaryEmbedding,
            vision_cfg: NaFlexGenLipVisionCfg,
            width: int,
            embed_dim: int,
    ):
        super().__init__()
        self.patch_embed = patch_embed
        self.trunk = trunk
        self.rotary = rotary
        self.pool_type = vision_cfg.pool_type
        self.patch_size = (vision_cfg.patch_size, vision_cfg.patch_size)
        self.image_size = (vision_cfg.image_size, vision_cfg.image_size)
        self.image_seq_len = (vision_cfg.image_size // vision_cfg.patch_size) ** 2
        self.preprocess_cfg: Dict = {}
        # Optional projector to a downstream feature dim (Identity when embed_dim == width).
        self.proj = nn.Linear(width, embed_dim) if embed_dim != width else nn.Identity()

    def get_patch_size(self) -> Tuple[int, int]:
        return self.patch_size

    @torch.jit.ignore
    def set_attn_backend(self, backend: Optional[AttnBackendArg] = None) -> None:
        cfg = parse_attn_backend_cfg(backend)
        if cfg is None:
            return
        for role in ('vision', 'audio', 'cross'):
            if getattr(cfg, role) is not None:
                raise ValueError(f"attn_backend[{role!r}] is not supported by NaFlexGenLip (use 'self' or 'default').")
        target = cfg.self if cfg.self is not None else cfg.default
        if target is not None:
            self.trunk.set_attn_backend(target)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {f'patch_embed.{name}' for name in self.patch_embed.no_weight_decay()}

    def forward(self, image: Dict[str, torch.Tensor]) -> torch.Tensor:
        patches = image['patches']
        patch_coord = image['patch_coord']
        patch_valid = image['patch_valid']

        x = self.patch_embed(patches, patch_coord, patch_valid)
        attn_mask = build_patch_attn_mask(patch_valid, attn_backend=self.trunk.attn_backend)
        pos = build_image_position_ids(patch_coord, patch_valid)
        cos, sin = self.rotary(x, pos)
        x = self.trunk(x, attn_mask, cos, sin, prefix_tokens=x.shape[1])  # ln_post applied inside trunk

        pv = patch_valid.to(x.dtype)
        summed = (x * pv.unsqueeze(-1)).sum(dim=1)
        count = pv.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = summed / count
        return self.proj(pooled)


class NaFlexGenLip(nn.Module):
    """GenLIP unified vision-language model with a NaFlex linear patch-embed image side."""

    traits = GENLIP_TRAITS
    output_dict: torch.jit.Final[bool]

    def __init__(
            self,
            embed_dim: int,
            vision_cfg: Union[NaFlexGenLipVisionCfg, Dict],
            text_cfg: Union[NaFlexGenLipTextCfg, Dict],
            genlip_cfg: Union[NaFlexGenLipTrunkCfg, Dict],
            cast_dtype: Optional[torch.dtype] = None,
            output_dict: bool = True,
            **kwargs,
    ):
        super().__init__()
        if isinstance(vision_cfg, dict):
            vision_cfg = NaFlexGenLipVisionCfg(**vision_cfg)
        if isinstance(text_cfg, dict):
            text_cfg = NaFlexGenLipTextCfg(**text_cfg)
        if isinstance(genlip_cfg, dict):
            genlip_cfg = NaFlexGenLipTrunkCfg(**genlip_cfg)

        self.vision_cfg = vision_cfg
        self.text_cfg = text_cfg
        self.trunk_cfg = genlip_cfg
        self.output_dict = output_dict
        self.embed_dim = embed_dim
        self.pack_prefix = genlip_cfg.pack_prefix
        self.prefix_routing = genlip_cfg.prefix_routing

        width = genlip_cfg.width
        text_embed_dim = genlip_cfg.text_embed_dim
        self.pad_id = text_cfg.pad_id
        self.context_length = text_cfg.context_length

        # Shared norm policy (trunk norm_type) applied to every body norm: patch/text pre-norms and the trunk.
        norm_layer = _make_norm_layer(genlip_cfg.norm_type, genlip_cfg.layer_norm_eps, cast_dtype=cast_dtype)
        # image side
        self.patch_embed = GenLipPatchEmbed(
            vision_cfg, width, norm_eps=genlip_cfg.layer_norm_eps, norm_layer=norm_layer, cast_dtype=cast_dtype,
        )
        # text side
        self.text_embed = nn.Embedding(text_cfg.vocab_size, text_embed_dim, padding_idx=text_cfg.pad_id)
        self.in_proj = nn.Linear(text_embed_dim, width) if text_embed_dim != width else nn.Identity()
        # Optional pre-trunk norm on the text stream (see GenLipPatchEmbed.norm_pre).
        self.text_norm_pre = norm_layer(width) if text_cfg.pre_norm else nn.Identity()
        self.out_proj = nn.Linear(width, text_embed_dim) if text_embed_dim != width else nn.Identity()
        self.lm_head = nn.Linear(text_embed_dim, text_cfg.vocab_size, bias=False)  # untied

        # shared trunk + rotary
        self.rotary = GenLipRotaryEmbedding(genlip_cfg)
        self.trunk = GenLipTrunk(genlip_cfg, cast_dtype=cast_dtype)

        self.visual = NaFlexGenLipVisualAdapter(
            self.patch_embed, self.trunk, self.rotary, vision_cfg, width, embed_dim,
        )

        self.init_weights()

    @torch.no_grad()
    def init_weights(self, std: float = 0.02):
        """Initialize weights following the GenLIP reference scheme."""
        init_genlm_weights(self, std)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {f'patch_embed.{name}' for name in self.patch_embed.no_weight_decay()}

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable: bool = True, impl: str = 'inline'):
        if impl == 'composable' and enable:
            from torch.distributed._composable import checkpoint as composable_checkpoint
            for block in self.trunk.layers:
                composable_checkpoint(block)
        else:
            self.trunk.grad_checkpointing = enable

    @torch.jit.ignore
    def set_attn_backend(self, backend: Optional[AttnBackendArg] = None) -> None:
        cfg = parse_attn_backend_cfg(backend)
        if cfg is None:
            return
        for role in ('vision', 'audio', 'cross'):
            if getattr(cfg, role) is not None:
                raise ValueError(f"attn_backend[{role!r}] is not supported by NaFlexGenLip (use 'self' or 'default').")
        target = cfg.self if cfg.self is not None else cfg.default
        if target is not None:
            self.trunk.set_attn_backend(target)

    def fsdp_shard_modules(self) -> List[Tuple[str, nn.Module]]:
        """``(name, module)`` pairs to wrap individually for FSDP / activation checkpointing.

        Matches the contract of ``TrainingTask._get_fsdp_shard_modules`` / ``prepare_fsdp`` (which iterates
        ``for name, mod in shard_modules``).
        """
        return [(f"trunk.layers.{i}", block) for i, block in enumerate(self.trunk.layers)]

    def encode_image(self, image: Dict[str, torch.Tensor], normalize: bool = False) -> torch.Tensor:
        features = self.visual(image)
        return F.normalize(features, dim=-1) if normalize else features

    def embed_text(self, text: torch.Tensor) -> torch.Tensor:
        """Token ids -> trunk-width text stream (embedding, width projection, optional pre-trunk norm)."""
        return self.text_norm_pre(self.in_proj(self.text_embed(text)))

    def _encode(
            self,
            image: Dict[str, torch.Tensor],
            text: torch.Tensor,
            text_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        """Run the unified trunk over ``[image_patches ; caption_tokens]``.

        Returns ``(hidden, image_seq_len)`` where ``hidden`` is the post-``ln_post``/``out_proj`` sequence of
        shape ``(B, S, text_embed_dim)`` and ``image_seq_len`` is the per-batch image patch count ``Ni``.
        """
        patch_valid = image['patch_valid']
        img_emb = self.patch_embed(image['patches'], image['patch_coord'], patch_valid)  # (B, Ni, width)
        txt_emb = self.embed_text(text)  # (B, Lt, width)
        h = torch.cat([img_emb, txt_emb], dim=1)  # (B, S, width)

        attn_mask = build_prefix_lm_attn_mask(patch_valid, text_valid, self.trunk.attn_backend)
        pos = build_mrope_position_ids(image['patch_coord'], patch_valid, text_valid)
        cos, sin = self.rotary(h, pos)

        h = self.trunk(h, attn_mask, cos, sin, prefix_tokens=img_emb.shape[1])  # ln_post applied inside trunk
        return self.out_proj(h), img_emb.shape[1]

    def forward(
            self,
            image: Dict[str, torch.Tensor],
            text: torch.Tensor,
            text_valid: Optional[torch.Tensor] = None,
            compute_loss: bool = False,
            caption_z_loss: bool = False,
            caption_loss_compute_dtype=torch.float32,
            caption_loss_chunk_size: int = 4096,
    ) -> Dict[str, torch.Tensor]:
        """Run the unified trunk over ``[image_patches ; caption_tokens]``.

        Args:
            image: Dict with ``patches`` ``(B, Ni, P*P*C)``, ``patch_coord`` ``(B, Ni, 2)`` and
                ``patch_valid`` ``(B, Ni)``.
            text: Caption token ids of shape ``(B, Lt)`` padded with ``pad_id``.
            text_valid: Optional ``(B, Lt)`` bool mask; derived from ``text != pad_id`` when omitted.
            compute_loss: When True, return the memory-efficient autoregressive caption CE component
                ``caption_loss_ce`` (fused linear cross-entropy over the text-predicting positions only,
                no full-vocabulary logits are materialized), plus ``caption_loss_z`` when
                ``caption_z_loss`` is set. Objective weighting/composition happens task-side. When
                False, return full ``logits`` ``(B, S, vocab)`` (for inference/generation).

        Returns:
            Dict with either the unweighted caption loss components (``compute_loss=True``) or
            ``logits`` and ``image_seq_len``.
        """
        if text_valid is None:
            text_valid = text != self.pad_id

        if compute_loss and self.pack_prefix:
            # Packed layout: compact [valid image ; valid text ; PAD] per row (no padding between the two).
            caption_loss_ce, caption_loss_z = packed_caption_loss(
                self,
                self.patch_embed(image['patches'], image['patch_coord'], image['patch_valid']), image['patch_valid'],
                build_mrope_position_ids(image['patch_coord'], image['patch_valid'], text_valid),
                text, text_valid,
                z_loss=caption_z_loss,
                compute_dtype=caption_loss_compute_dtype,
                chunk_size=caption_loss_chunk_size,
            )
            out = {'caption_loss_ce': caption_loss_ce}
            if caption_loss_z is not None:
                out['caption_loss_z'] = caption_loss_z
            return out

        hidden, ni = self._encode(image, text, text_valid)  # (B, S, D), Ni

        if compute_loss:
            # Position p predicts token p+1. Caption tokens occupy positions [Ni, S); they are predicted by
            # hidden states at [Ni-1, S-1). Restricting the LM head to this window drops all image positions
            # (never predicted) and avoids the dominant memory cost of full-sequence logits.
            pred = hidden[:, ni - 1:-1, :]  # (B, Lt, D)
            target = torch.where(text_valid, text, torch.full_like(text, -100))  # (B, Lt)
            caption_loss_ce, caption_loss_z = fused_linear_cross_entropy(
                pred.reshape(-1, pred.shape[-1]),
                self.lm_head.weight,
                target.reshape(-1),
                bias=self.lm_head.bias,
                ignore_index=-100,
                chunk_size=caption_loss_chunk_size,
                z_loss=caption_z_loss,
                compute_dtype=caption_loss_compute_dtype,
            )
            # NOTE: return only tensors here. Returning a Python int (e.g. image_seq_len) breaks
            # torch.compile under the DDP graph-splitter (AOTAutograd expects FX nodes with .meta).
            out = {'caption_loss_ce': caption_loss_ce}
            if caption_loss_z is not None:
                out['caption_loss_z'] = caption_loss_z
            return out

        logits = self.lm_head(hidden)
        return {'logits': logits, 'image_seq_len': ni}
