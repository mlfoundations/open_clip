import warnings
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .utils import scaled_matmul, squeeze_scalar

try:
    from torch import distributed as dist
    try:
        from torch.distributed import functional_collectives as dist_fcol
    except ImportError:  # PyTorch < 2.16
        import torch.distributed.nn
        dist_fcol = None

    has_distributed = True
except ImportError:
    has_distributed = False
    dist_fcol = None

# Older PyTorch releases expose separate autograd-aware collectives.
_legacy_gather = _legacy_all_to_all = None
if has_distributed and dist_fcol is None:
    try:
        from torch.distributed._functional_collectives import all_gather_tensor_autograd as _legacy_gather
        from torch.distributed._functional_collectives import all_to_all_single_autograd as _legacy_all_to_all
    except ImportError:
        pass


def _all_gather_with_grad(tensor):
    if dist_fcol is not None:
        return dist_fcol.all_gather_single(tensor.contiguous(), gather_dim=0, group=dist.group.WORLD)
    if _legacy_gather is not None:
        return _legacy_gather(tensor.contiguous(), gather_dim=0, group=dist.group.WORLD)
    return torch.cat(torch.distributed.nn.all_gather(tensor), dim=0)


def _all_to_all_with_grad(tensor, output_splits, input_splits):
    exchange = dist_fcol.all_to_all_single if dist_fcol is not None else _legacy_all_to_all
    return exchange(tensor.contiguous(), output_splits, input_splits, group=dist.group.WORLD)


def gather_features(
        image_features,
        text_features,
        local_loss=True,
        gather_with_grad=True,
        rank=0,
        world_size=1,
):
    """Gather both towers with gradients. The trailing arguments remain for compatibility."""
    assert has_distributed, 'torch.distributed did not import correctly, please use a PyTorch version with support.'
    return _all_gather_with_grad(image_features), _all_gather_with_grad(text_features)


class ClipLoss(nn.Module):
    """Symmetric CLIP loss over local queries and global candidates.

    Each rank returns its local mean. With equal per-rank batch sizes, averaging these
    losses and averaging parameter gradients across ranks gives the global-batch result.
    The legacy local_loss and gather_with_grad arguments are accepted but ignored.
    """

    def __init__(
            self,
            local_loss=True,
            gather_with_grad=True,
            cache_labels=False,
            rank=0,
            world_size=1,
            contrastive_loss_compute_dtype="model",
    ):
        super().__init__()
        if world_size > 1 and (not local_loss or not gather_with_grad):
            warnings.warn(
                "Distributed ClipLoss always uses local queries and differentiable feature gathering. "
                "local_loss=False and gather_with_grad=False no longer select the old behavior.",
                FutureWarning,
                stacklevel=2,
            )
        self.local_loss = True
        self.gather_with_grad = True
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        self.contrastive_loss_compute_dtype = resolve_contrastive_loss_dtype(contrastive_loss_compute_dtype)

        # cache state
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, num_logits) -> torch.Tensor:
        # calculated ground-truth and cache if enabled
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
            if self.world_size > 1:
                labels = labels + num_logits * self.rank
            if self.cache_labels:
                self.labels[device] = labels
                self.prev_num_logits = num_logits
        else:
            labels = self.labels[device]
        return labels

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        bias = squeeze_scalar(logit_bias) if logit_bias is not None else None
        if self.world_size > 1:
            all_image_features, all_text_features = gather_features(image_features, text_features)
        else:
            all_image_features, all_text_features = image_features, text_features

        logits_per_image = scaled_matmul(image_features, all_text_features, logit_scale)
        logits_per_text = scaled_matmul(text_features, all_image_features, logit_scale)

        if bias is not None:
            logits_per_image = logits_per_image + bias
            logits_per_text = logits_per_text + bias

        return logits_per_image, logits_per_text

    def _contrastive_loss(self, logits_per_image, logits_per_text, labels):
        # Cast one direction at a time and keep the original logits for distillation.
        dtype = self.contrastive_loss_compute_dtype
        return (
            F.cross_entropy(logits_per_image.to(dtype=dtype), labels) +
            F.cross_entropy(logits_per_text.to(dtype=dtype), labels)
        ) / 2

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            logit_bias=None,
            output_dict=False,
    ):
        device = image_features.device
        logits_per_image, logits_per_text = self.get_logits(
            image_features,
            text_features,
            logit_scale,
            logit_bias=logit_bias,
        )

        labels = self.get_ground_truth(device, logits_per_image.shape[0])

        total_loss = self._contrastive_loss(logits_per_image, logits_per_text, labels)

        return {"contrastive_loss": total_loss} if output_dict else total_loss


class _CaptionCrossEntropyLoss(nn.CrossEntropyLoss):
    """Keep the model's token precision but reduce low-precision losses in fp32."""

    def forward(self, input, target):
        if (input.dtype not in (torch.float16, torch.bfloat16) or self.reduction != "mean"
                or self.weight is not None or target.is_floating_point()):
            return super().forward(input, target)

        # The sum or the valid-token count can overflow before a scalar cast.
        per_token = F.cross_entropy(
            input, target, ignore_index=self.ignore_index, reduction="none", label_smoothing=self.label_smoothing)
        return per_token.float().sum() / target.ne(self.ignore_index).sum().clamp(min=1)


class CoCaLoss(ClipLoss):
    def __init__(
            self,
            caption_loss_weight,
            clip_loss_weight,
            pad_id=0,  # deprecated legacy convenience, see below; pass None with -100 masked labels
            local_loss=True,
            gather_with_grad=True,
            cache_labels=False,
            rank=0,
            world_size=1,
            z_loss_weight=0.0,
            compute_dtype=torch.float32,
            contrastive_loss_compute_dtype="model",
    ):
        super().__init__(
            local_loss=local_loss,
            gather_with_grad=gather_with_grad,
            cache_labels=cache_labels,
            rank=rank,
            world_size=world_size,
            contrastive_loss_compute_dtype=contrastive_loss_compute_dtype,
        )

        self.clip_loss_weight = clip_loss_weight
        self.caption_loss_weight = caption_loss_weight
        # Preferred contract (pad_id=None): labels arrive with invalid positions already masked to -100
        # (built task-side from the batch text_valid mask; see CoCaTask). pad_id is the legacy value-based
        # convenience: when set, label positions equal to pad_id are additionally ignored -- note this
        # also drops genuine tokens sharing the pad value (e.g. SimpleTokenizer id 0). Default kept at 0
        # for backward compat with external callers passing raw (unmasked) labels.
        self.pad_id = pad_id
        if z_loss_weight < 0:
            raise ValueError(f"z_loss_weight must be non-negative, got {z_loss_weight}")
        self.z_loss_weight = float(z_loss_weight)
        self.compute_dtype = resolve_caption_loss_dtype(compute_dtype)
        # Public module used by the logits path when z-loss is disabled, so replacing it
        # (e.g. label smoothing) keeps working in either loss-compute mode.
        self.caption_loss = _CaptionCrossEntropyLoss(ignore_index=-100)

    def forward(
            self,
            image_features,
            text_features,
            logits=None,
            labels=None,
            logit_scale=None,
            output_dict=False,
            caption_loss_ce=None,
            caption_loss_z=None,
    ):
        """Two ways to supply the caption term:

        * legacy: ``logits`` [B, L, V] + ``labels`` [B, L] -- CE computed here (materialized logits);
        * fused: ``caption_loss_ce`` scalar precomputed by the model via ``fused_linear_cross_entropy``
          (see CoCa/MaMMUT ``forward(labels=...)``), with ``caption_loss_z`` alongside when the model
          also computed the z term -- only the loss weighting is applied here.

        With no valid caption targets, both paths return graph-attached zero caption loss.

        """
        assert logit_scale is not None, 'logit_scale is required'
        if self.clip_loss_weight:
            clip_loss = super().forward(image_features, text_features, logit_scale)
            clip_loss = self.clip_loss_weight * clip_loss
        else:
            clip_loss = torch.tensor(0, device=image_features.device)

        if caption_loss_ce is None:
            assert logits is not None and labels is not None, \
                'CoCaLoss needs (logits, labels) when the model does not supply caption_loss_ce'
            if self.pad_id is not None:
                labels = labels.masked_fill(labels == self.pad_id, -100)
            if self.z_loss_weight == 0:
                # Honor the public module while applying the same optional loss-logit upcast as
                # caption_cross_entropy. Reduced diagnostics/objectives remain fp32.
                loss_logits = logits.to(self.compute_dtype) if self.compute_dtype is not None else logits
                caption_loss_ce = self.caption_loss(loss_logits.permute(0, 2, 1), labels).float()
                # Mean CE is NaN for all-ignored labels; match the fused path's graph-tied zero.
                caption_loss_ce = torch.where(
                    labels.ne(-100).any(), caption_loss_ce, loss_logits[:0].sum().float())
            else:
                caption_loss_ce, caption_loss_z = caption_cross_entropy(
                    logits,
                    labels,
                    ignore_index=-100,
                    z_loss=True,
                    compute_dtype=self.compute_dtype,
                )
        elif self.z_loss_weight and caption_loss_z is None:
            raise ValueError(
                'CoCaLoss has z_loss_weight != 0 but the model-supplied caption term has no '
                'caption_loss_z; pass caption_z_loss=True into the model forward so the fused '
                'loss computes one, or set z_loss_weight=0.')

        # caption_loss_weight scales only the CE term; z applies at exactly z_loss_weight,
        # matching GenLIP/GenLAP semantics for the same flag.
        caption_loss = self.caption_loss_weight * caption_loss_ce
        if self.z_loss_weight:
            caption_loss = caption_loss + self.z_loss_weight * caption_loss_z

        if output_dict:
            output = {"contrastive_loss": clip_loss, "caption_loss": caption_loss}
            output["caption_loss_ce"] = caption_loss_ce.detach()
            if caption_loss_z is not None:
                output["caption_loss_z"] = caption_loss_z.detach()
            return output

        return clip_loss, caption_loss


class DistillClipLoss(ClipLoss):

    def dist_loss(self, teacher_logits, student_logits):
        return -(teacher_logits.softmax(dim=1) * student_logits.log_softmax(dim=1)).sum(dim=1).mean(dim=0)

    def forward(
            self,
            image_features,
            text_features,
            logit_scale,
            dist_image_features,
            dist_text_features,
            dist_logit_scale,
            logit_bias=None,
            dist_logit_bias=None,
            output_dict=False,
    ):
        logits_per_image, logits_per_text = \
            self.get_logits(image_features, text_features, logit_scale, logit_bias=logit_bias)

        dist_logits_per_image, dist_logits_per_text = \
            self.get_logits(dist_image_features, dist_text_features, dist_logit_scale, logit_bias=dist_logit_bias)

        labels = self.get_ground_truth(image_features.device, logits_per_image.shape[0])

        contrastive_loss = self._contrastive_loss(logits_per_image, logits_per_text, labels)

        distill_loss = (
            self.dist_loss(dist_logits_per_image, logits_per_image) +
            self.dist_loss(dist_logits_per_text, logits_per_text)
        ) / 2

        if output_dict:
            return {"contrastive_loss": contrastive_loss, "distill_loss": distill_loss}

        return contrastive_loss, distill_loss


def neighbour_exchange(from_rank, to_rank, tensor, group=None):
    tensor_recv = torch.zeros_like(tensor)
    send_op = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor,
        to_rank,
        group=group,
    )
    recv_op = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_recv,
        from_rank,
        group=group,
    )
    reqs = torch.distributed.batch_isend_irecv([send_op, recv_op])
    for req in reqs:
        req.wait()
    return tensor_recv


def neighbour_exchange_bidir(left_rank, right_rank, tensor_to_left, tensor_to_right, group=None):
    tensor_from_left = torch.zeros_like(tensor_to_right)
    tensor_from_right = torch.zeros_like(tensor_to_left)
    send_op_left = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor_to_left,
        left_rank,
        group=group,
    )
    send_op_right = torch.distributed.P2POp(
        torch.distributed.isend,
        tensor_to_right,
        right_rank,
        group=group,
    )
    recv_op_left = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_from_left,
        left_rank,
        group=group,
    )
    recv_op_right = torch.distributed.P2POp(
        torch.distributed.irecv,
        tensor_from_right,
        right_rank,
        group=group,
    )
    reqs = torch.distributed.batch_isend_irecv([send_op_right, send_op_left, recv_op_right, recv_op_left])
    for req in reqs:
        req.wait()
    return tensor_from_right, tensor_from_left


class NeighbourExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, from_rank, to_rank, group, tensor):
        ctx.group = group
        ctx.from_rank = from_rank
        ctx.to_rank = to_rank
        return neighbour_exchange(from_rank, to_rank, tensor, group=group)

    @staticmethod
    def backward(ctx, grad_output):
        return (None, None, None) + (NeighbourExchange.apply(ctx.to_rank, ctx.from_rank, ctx.group, grad_output),)


def neighbour_exchange_with_grad(from_rank, to_rank, tensor, group=None):
    return NeighbourExchange.apply(from_rank, to_rank, group, tensor)


class NeighbourExchangeBidir(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left_rank, right_rank, group, tensor_to_left, tensor_to_right):
        ctx.group = group
        ctx.left_rank = left_rank
        ctx.right_rank = right_rank
        return neighbour_exchange_bidir(left_rank, right_rank, tensor_to_left, tensor_to_right, group=group)

    @staticmethod
    def backward(ctx, *grad_outputs):
        return (None, None, None) + \
            NeighbourExchangeBidir.apply(ctx.right_rank, ctx.left_rank, ctx.group, *grad_outputs)


def neighbour_exchange_bidir_with_grad(left_rank, right_rank, tensor_to_left, tensor_to_right, group=None):
    return NeighbourExchangeBidir.apply(left_rank, right_rank, group, tensor_to_left, tensor_to_right)


class SigLipLoss(nn.Module):
    """ Sigmoid Loss for Language Image Pre-Training (SigLIP) - https://arxiv.org/abs/2303.15343

    Distributed training defaults to 'gather'. 'bidir' exchanges text features with
    both neighbours. 'a2a' and 'permute' (PyTorch 2.16+) are experimental ring
    implementations for evaluation at scale.

    @article{zhai2023sigmoid,
      title={Sigmoid loss for language image pre-training},
      author={Zhai, Xiaohua and Mustafa, Basil and Kolesnikov, Alexander and Beyer, Lucas},
      journal={arXiv preprint arXiv:2303.15343},
      year={2023}
    }
    """
    def __init__(
            self,
            cache_labels: bool = False,
            rank: int = 0,
            world_size: int = 1,
            dist_impl: Optional[str] = None,
            chunk_size: int = 0,
    ):
        super().__init__()
        self.cache_labels = cache_labels
        self.rank = rank
        self.world_size = world_size
        dist_impl = dist_impl or 'gather'
        aliases = {'reduce': 'gather', 'shift': 'bidir'}
        if dist_impl in aliases:
            warnings.warn(
                f"SigLIP dist_impl='{dist_impl}' is deprecated and now uses '{aliases[dist_impl]}'.",
                FutureWarning,
                stacklevel=2,
            )
            dist_impl = aliases[dist_impl]
        if dist_impl not in ('gather', 'bidir', 'a2a', 'permute'):
            raise ValueError(f"Unknown SigLIP dist_impl '{dist_impl}'.")
        if dist_impl == 'a2a' and dist_fcol is None and _legacy_all_to_all is None:
            raise RuntimeError("SigLIP 'a2a' requires an autograd-aware all_to_all_single.")
        if dist_impl == 'permute' and dist_fcol is None:
            raise RuntimeError("SigLIP 'permute' requires PyTorch 2.16 or newer.")
        self.dist_impl = dist_impl
        self.chunk_size = chunk_size

        # cache state FIXME cache not currently used, worthwhile?
        self.prev_num_logits = 0
        self.labels = {}

    def get_ground_truth(self, device, dtype, num_logits, negative_only=False) -> torch.Tensor:
        labels = -torch.ones((num_logits, num_logits), device=device, dtype=dtype)
        if not negative_only:
            labels = 2 * torch.eye(num_logits, device=device, dtype=dtype) + labels
        return labels

    def get_logits(self, image_features, text_features, logit_scale, logit_bias=None):
        logits = scaled_matmul(image_features, text_features, logit_scale)
        if logit_bias is not None:
            logits = logits + squeeze_scalar(logit_bias)
        return logits

    def _loss(self, image_features, text_features, logit_scale, logit_bias=None, negative_only=False):
        if self.chunk_size > 0:
            return self._chunked_loss(image_features, text_features, logit_scale, logit_bias, negative_only)
        logits = self.get_logits(image_features, text_features, logit_scale, logit_bias)
        # Keep the reduction in fp32.  SigLIP sums B x N binary losses, so an
        # fp16/bfloat16 reduction can overflow for otherwise perfectly valid
        # large-batch logits (the per-pair values are finite).  Upcasting the
        # logits also gives logsigmoid a stable accumulation dtype while the
        # feature projection above remains in the model/autocast dtype.
        logits = logits.float()
        labels = self.get_ground_truth(
            image_features.device,
            logits.dtype,
            image_features.shape[0],
            negative_only=negative_only,
        )
        loss = -F.logsigmoid(labels * logits).sum() / image_features.shape[0]
        return loss

    def _chunked_loss(self, image_features, text_features, logit_scale, logit_bias=None, negative_only=False):
        """Memory-efficient loss that chunks the logit computation.

        Pairwise activation memory: O(chunk_size * N) instead of O(B * N).
        Under autograd, each chunk is checkpointed and recomputed in backward
        so earlier chunks' logits do not remain live until the final reduction.
        This trades additional computation for memory; feature storage is unchanged.
        Useful when per-device batch is large (e.g. B > 4096).

        Uses softplus(logits) for negatives and softplus(-logits) for diagonal
        positives. Flip the diagonal before softplus to avoid cancellation
        from subtracting positive logits after reduction, without a labels tensor.
        """
        B = image_features.shape[0]
        chunk_size = min(self.chunk_size, B)
        total_loss = torch.zeros((), device=image_features.device, dtype=torch.float32)
        use_checkpoint = torch.is_grad_enabled() and any(
            isinstance(tensor, torch.Tensor) and tensor.requires_grad
            for tensor in (image_features, text_features, logit_scale, logit_bias)
        )

        for i in range(0, B, chunk_size):
            img_chunk = image_features[i:i + chunk_size]
            if use_checkpoint:
                # Chunk loss is deterministic, no RNG state to preserve for recompute.
                chunk_loss = checkpoint(
                    self._loss_chunk, img_chunk, text_features, logit_scale, logit_bias, i, negative_only,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                chunk_loss = self._loss_chunk(
                    img_chunk, text_features, logit_scale, logit_bias, i, negative_only)
            total_loss = total_loss + chunk_loss

        return total_loss / B

    def _loss_chunk(self, image_features, text_features, logit_scale, logit_bias, start, negative_only):
        logits = self.get_logits(image_features, text_features, logit_scale, logit_bias)
        # A chunk's fp16 reduction can overflow before being added to the fp32 total.
        logits = logits.float()
        if not negative_only:
            # Logits are a fresh temporary; flipping their diagonal gives stable positive losses.
            logits.diagonal(offset=start).neg_()
        return F.softplus(logits).sum()

    def _gather_loss(self, image_features, text_features, logit_scale, logit_bias):
        # Start the gather before scoring the local block so communication can overlap computation.
        all_text = _all_gather_with_grad(text_features)
        loss = self._loss(image_features, text_features, logit_scale, logit_bias)
        for i, features in enumerate(all_text.chunk(self.world_size)):
            if i != self.rank:
                loss += self._loss(image_features, features, logit_scale, logit_bias, negative_only=True)
        return loss

    def _exchange_bidir(self, left, right, to_left, to_right):
        if self.dist_impl == 'bidir':
            return neighbour_exchange_bidir_with_grad(left, right, to_left, to_right)

        # All-to-all packs sends by destination and receives by source, in rank order.
        # The block from the right continues left, and vice versa.
        splits = [0] * self.world_size
        splits[left] = splits[right] = to_left.shape[0]
        send = torch.cat((to_left, to_right) if left < right else (to_right, to_left))
        first, second = _all_to_all_with_grad(send, splits, splits).chunk(2)
        return (second, first) if left < right else (first, second)

    def _exchange_right(self, left, right, features):
        if self.dist_impl == 'bidir':
            return neighbour_exchange_with_grad(left, right, features)

        # Even world sizes have one remaining block from the opposite rank.
        sends, recvs = [0] * self.world_size, [0] * self.world_size
        sends[right] = recvs[left] = features.shape[0]
        return _all_to_all_with_grad(features, recvs, sends)

    def _bidir_loss(self, image_features, text_features, logit_scale, logit_bias):
        loss = self._loss(image_features, text_features, logit_scale, logit_bias)
        left, right = (self.rank - 1) % self.world_size, (self.rank + 1) % self.world_size
        to_left = to_right = text_features
        pairs, remainder = divmod(self.world_size - 1, 2)
        for _ in range(pairs):
            to_left, to_right = self._exchange_bidir(left, right, to_left, to_right)
            for features in (to_left, to_right):
                loss += self._loss(image_features, features, logit_scale, logit_bias, negative_only=True)
        if remainder:
            features = self._exchange_right(left, right, to_right)
            loss += self._loss(image_features, features, logit_scale, logit_bias, negative_only=True)
        return loss

    def _permute_loss(self, image_features, text_features, logit_scale, logit_bias):
        # Start the next clockwise transfer before scoring the current block.
        # permute_tensor uses numel() for dim-0 splits, so send a flat buffer.
        destinations = list(range(1, self.world_size)) + [0]
        incoming = dist_fcol.permute_tensor(text_features.flatten(), destinations, group=dist.group.WORLD)
        loss = self._loss(image_features, text_features, logit_scale, logit_bias)
        for hop in range(1, self.world_size):
            current = incoming
            if hop < self.world_size - 1:
                incoming = dist_fcol.permute_tensor(current, destinations, group=dist.group.WORLD)
            features = current.view_as(text_features)
            loss += self._loss(image_features, features, logit_scale, logit_bias, negative_only=True)
        return loss

    def forward(self, image_features, text_features, logit_scale, logit_bias, output_dict=False):
        args = (image_features, text_features, logit_scale, logit_bias)
        if self.world_size == 1:
            loss = self._loss(*args)
        elif self.dist_impl == 'gather':
            loss = self._gather_loss(*args)
        elif self.dist_impl == 'permute':
            loss = self._permute_loss(*args)
        else:  # bidir and a2a share the same ring schedule
            loss = self._bidir_loss(*args)

        return {"contrastive_loss": loss} if output_dict else loss


_LOSS_COMPUTE_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "model": None,
}


def _resolve_loss_compute_dtype(dtype, *, name: str) -> Optional[torch.dtype]:
    if dtype is torch.float32:
        return dtype
    if dtype is None:
        return None
    try:
        return _LOSS_COMPUTE_DTYPES[str(dtype).lower()]
    except KeyError as exc:
        choices = ", ".join(sorted(_LOSS_COMPUTE_DTYPES))
        raise ValueError(f"{name} compute dtype must be one of {{{choices}}}, got {dtype!r}") from exc


def resolve_caption_loss_dtype(dtype) -> Optional[torch.dtype]:
    """Resolve the caption-loss mode: fp32 upcast, or None for model/ambient behavior."""
    return _resolve_loss_compute_dtype(dtype, name="caption loss")


def resolve_contrastive_loss_dtype(dtype) -> Optional[torch.dtype]:
    """Resolve the contrastive-loss mode: fp32 upcast, or None for model/ambient behavior."""
    return _resolve_loss_compute_dtype(dtype, name="contrastive loss")


def _caption_ce_z_from_valid_logits(logits, target, z_loss: bool, compute_dtype: Optional[torch.dtype]):
    """Return fp32 CE and squared-log-normalizer sums for already-filtered targets.

    ``compute_dtype`` is the resolved optional fp32 upcast (callers resolve once via
    :func:`resolve_caption_loss_dtype`; this runs per checkpointed chunk). ``z_sum`` is a zero
    scalar when ``z_loss`` is off (kept a tensor for checkpoint-friendly output structure).
    """
    if compute_dtype is not None:
        logits = logits.to(compute_dtype)
    if z_loss:
        # CE = logsumexp(logits) - target_logit. Reusing log_z avoids a second vocabulary reduction
        # when the auxiliary z-loss is enabled.
        log_z = torch.logsumexp(logits, dim=-1)
        target_logits = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        ce_sum = (log_z - target_logits).float().sum()
        z_sum = log_z.float().square().sum()
    else:
        ce_sum = F.cross_entropy(logits, target, reduction="none").float().sum()
        z_sum = ce_sum.new_zeros(())
    return ce_sum, z_sum


def _chunk_linear_ce(hidden, weight, bias, target, z_loss, compute_dtype):
    # F.linear remains in the model's dtype / surrounding AMP context. The optional fp32 upcast applies
    # only to CE/logsumexp after this dominant vocabulary GEMM.
    logits = F.linear(hidden, weight, bias)
    return _caption_ce_z_from_valid_logits(logits, target, z_loss, compute_dtype)


def _graph_tied_zero(hidden, weight, bias):
    """Return an fp32 zero with graph edges to all fused-loss inputs.

    Callers use this with an empty hidden tensor or on meta, so ``hidden.sum()`` reads no storage.
    Scalar parameter selects avoid reducing the full LM head while still producing full-shaped zero
    gradients in backward.
    """
    zero = hidden.sum() + weight[0, 0]
    if bias is not None:
        zero = zero + bias[0]
    return zero.float() * 0.0


@torch.compiler.disable
def fused_linear_cross_entropy(
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        chunk_size: int = 4096,
        reduction: str = "mean",
        z_loss: bool = False,
        compute_dtype=torch.float32,
):
    """Memory-efficient linear projection + cross-entropy without materializing full logits.

    Computes ``cross_entropy(linear(hidden, weight, bias), target)`` in chunks over the token dimension,
    materializing only one ``[chunk_size, vocab]`` block at a time. The loss-compute block defaults to fp32
    or can follow the model dtype and ambient autocast policy; returned scalar components are fp32.
    Under autograd each chunk is gradient-checkpointed so the logits are recomputed in backward, bounding
    peak memory to one chunk regardless of batch/sequence length. This mirrors the fused linear
    cross-entropy used by the GenLIP reference (Liger kernel) and is essential for large vocabularies
    (~100k).

    Returns UNWEIGHTED ``(ce, z)`` components -- objective weighting/composition belongs to the loss
    module or task, never here or in a model forward. ``z`` is None when ``z_loss`` is off.

    TODO(torch>=2.13): compare/dispatch to ``F.linear_cross_entropy`` once the env has it — verify it
    bounds memory (not just kernel fusion), matches ignore_index/mean semantics (run
    tests/test_fused_caption_loss.py against it), and beats this path at ~50k vocab before switching.

    Args:
        hidden: ``[N, D]`` features (already flattened over batch/sequence).
        weight: ``[vocab, D]`` projection (e.g. an untied LM head weight).
        target: ``[N]`` token ids; positions equal to ``ignore_index`` are skipped.
        bias: Optional ``[vocab]`` bias.
        chunk_size: Number of tokens per chunk.
        reduction: ``"mean"`` (over non-ignored tokens) or ``"sum"``.
        z_loss: Also compute the mean ``square(logsumexp(logits))`` z component.
        compute_dtype: ``float32`` explicitly upcasts CE/logsumexp inputs; ``model`` (or ``None``)
            leaves their dtype and ambient autocast behavior unchanged.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(f"unsupported reduction={reduction!r}; expected 'mean' or 'sum'")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    compute_dtype = resolve_caption_loss_dtype(compute_dtype)
    if hidden.is_meta:
        # The valid-mask filtering below is data-dependent, which meta cannot resolve; shape/memory
        # dry runs only need a graph-attached fp32 scalar.
        zero = _graph_tied_zero(hidden, weight, bias)
        return zero, (zero if z_loss else None)
    # Drop ignored (padding) positions before the head GEMM -- they carry zero loss and zero grad,
    # and padded rows are the norm for every caller.
    valid = target != ignore_index
    n_valid = valid.sum()
    hidden = hidden[valid]
    target = target[valid]

    n_tokens = hidden.shape[0]
    use_ckpt = torch.is_grad_enabled() and (
        hidden.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    )
    ce_total = hidden.new_zeros((), dtype=torch.float32)
    z_total = hidden.new_zeros((), dtype=torch.float32)
    if n_tokens == 0 and use_ckpt:
        # The chunk loop never runs; keep backward valid and DDP parameters marked as used.
        zero = _graph_tied_zero(hidden, weight, bias)
        ce_total = ce_total + zero
        z_total = z_total + zero
    for start in range(0, n_tokens, chunk_size):
        h_chunk = hidden[start:start + chunk_size]
        t_chunk = target[start:start + chunk_size]
        if use_ckpt:
            ce_chunk, z_chunk = checkpoint(
                _chunk_linear_ce, h_chunk, weight, bias, t_chunk, z_loss, compute_dtype,
                use_reentrant=False,
            )
        else:
            ce_chunk, z_chunk = _chunk_linear_ce(
                h_chunk, weight, bias, t_chunk, z_loss, compute_dtype)
        ce_total = ce_total + ce_chunk
        z_total = z_total + z_chunk
    if reduction == "mean":
        denominator = n_valid.clamp(min=1)
        ce_total = ce_total / denominator
        z_total = z_total / denominator
    return ce_total, (z_total if z_loss else None)


def fused_caption_loss(hidden, labels, weight, bias=None, *, chunk_size=4096, z_loss=False, compute_dtype=torch.float32):
    """Apply the LM head to hidden positions [0, L-1) using AR-shifted labels [1, L)."""
    pred = hidden[:, :-1]
    ce, z = fused_linear_cross_entropy(
        pred.reshape(-1, pred.shape[-1]), weight, labels.reshape(-1), bias=bias,
        ignore_index=-100, chunk_size=chunk_size, z_loss=z_loss, compute_dtype=compute_dtype,
    )
    output = {"caption_loss_ce": ce}
    if z is not None:
        output["caption_loss_z"] = z
    return output


def caption_cross_entropy(
        logits: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int = -100,
        z_loss: bool = False,
        compute_dtype=torch.float32,
):
    """Materialized-logits counterpart of :func:`fused_linear_cross_entropy`.

    Returns unweighted ``(ce, z)`` components like the fused variant; ``z`` is None when
    ``z_loss`` is off. Reductions are masked rather than the logits boolean-indexed: a
    ``logits[valid]`` gather would materialize (and save for backward) a second
    ``[n_valid, vocab]`` tensor, roughly doubling the activation memory of this already
    logits-bound path.
    """
    compute_dtype = resolve_caption_loss_dtype(compute_dtype)
    logits = logits.reshape(-1, logits.shape[-1])
    target = target.reshape(-1)
    valid = target != ignore_index
    n_valid = valid.sum().clamp(min=1)
    if compute_dtype is not None:
        logits = logits.to(compute_dtype)
    if z_loss:
        zero = logits.new_zeros((), dtype=torch.float32)
        log_z = torch.logsumexp(logits, dim=-1)
        target_logits = logits.gather(-1, target.masked_fill(~valid, 0).unsqueeze(-1)).squeeze(-1)
        # torch.where (not multiply-by-mask) keeps padded rows exactly out of the reductions.
        # Like the historical full-tensor cross_entropy(ignore_index) path, padded logits are
        # still reduced over, so they must be finite (extreme magnitudes are fine).
        ce = torch.where(valid, (log_z - target_logits).float(), zero).sum() / n_valid
        z = torch.where(valid, log_z.float().square(), zero).sum() / n_valid
    else:
        ce = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="none")
        ce = ce.float().sum() / n_valid
        z = None
    return ce, z


class GenLipLoss(nn.Module):
    """Pure autoregressive language-modeling loss for GenLIP.

    Next-token cross-entropy over the (already shifted) caption logits/labels. Image patch positions and
    padding tokens are expected to be masked with ``ignore_index`` in the labels by the task. For training,
    prefer the model's built-in fused loss path (see :func:`fused_linear_cross_entropy`) which avoids
    materializing full-vocabulary logits; this module is the simple logits-based variant for standalone use.
    """

    def __init__(
            self,
            ignore_index: int = -100,
            z_loss_weight: float = 0.0,
            compute_dtype=torch.float32,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        if z_loss_weight < 0:
            raise ValueError(f"z_loss_weight must be non-negative, got {z_loss_weight}")
        self.z_loss_weight = float(z_loss_weight)
        self.compute_dtype = resolve_caption_loss_dtype(compute_dtype)

    def forward(self, logits, labels, output_dict: bool = False):
        ce, z = caption_cross_entropy(
            logits, labels,
            ignore_index=self.ignore_index,
            z_loss=bool(self.z_loss_weight),
            compute_dtype=self.compute_dtype,
        )
        loss = ce if z is None else ce + self.z_loss_weight * z
        if not output_dict:
            return loss
        output = {"caption_loss": loss}
        output["caption_loss_ce"] = ce.detach()
        if z is not None:
            output["caption_loss_z"] = z.detach()
        return output
