import collections.abc
from itertools import repeat
from typing import List, Optional, Tuple, Union

import torch
from torch import nn as nn
from torch import _assert
from torch.nn import functional as F
from torchvision.ops.misc import FrozenBatchNorm2d as FrozenBatchNorm2d

from .layers import FrozenBatchNorm2dFp32


def move_to_device(value, device, input_dtype=None):
    """Move tensors in nested dictionaries, casting only floating-point tensors."""
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            return value.to(device=device, dtype=input_dtype, non_blocking=True)
        return value.to(device=device, non_blocking=True)
    if isinstance(value, dict):
        return {key: move_to_device(val, device, input_dtype) for key, val in value.items()}
    return value


def squeeze_scalar(t):
    """Squeeze a 1-element tensor to 0-dim so it does not take part in dtype promotion; others pass through."""
    if isinstance(t, torch.Tensor) and t.ndim > 0 and t.numel() == 1:
        return t.squeeze()
    return t


def scaled_matmul(a: torch.Tensor, b: torch.Tensor, scale) -> torch.Tensor:
    """Compute ``scale * (a @ b.T)``.

    A scalar / 1-element scale is applied 0-dim on the feature side, so an fp32 ``logit_scale`` does not promote
    fp16/bf16 logits to fp32. Other scale shapes broadcast over the similarity matrix.
    """
    scale = squeeze_scalar(scale)
    if not isinstance(scale, torch.Tensor) or scale.ndim == 0:
        return (scale * a) @ b.T
    return scale * (a @ b.T)


def cat_padded_sequences(tensors: List[torch.Tensor], padding_value: float = 0) -> torch.Tensor:
    """Concatenate ``[batch, length, ...]`` tensors, right-padding length to the maximum.

    Used when accumulating caption logits/labels from microbatches with different text lengths.
    Padding stays outside the model forward and preserves gradients through the live microbatch.
    """
    max_length = max(t.shape[1] for t in tensors)
    return torch.cat([
        F.pad(t, (0, 0) * (t.ndim - 2) + (0, max_length - t.shape[1]), value=padding_value)
        if t.shape[1] != max_length else t
        for t in tensors
    ])


def freeze_batch_norm_2d(module, module_match={}, name=''):
    """
    Converts all `BatchNorm2d` and `SyncBatchNorm` layers of provided module into `FrozenBatchNorm2dFp32`. If `module`
    is itself an instance of either `BatchNorm2d` or `SyncBatchNorm`, it is converted into `FrozenBatchNorm2dFp32` and
    returned. Otherwise, the module is walked recursively and submodules are converted in place. timm `BatchNormAct2d`
    layers (BatchNorm2d subclasses with `drop` / `act` submodules) keep their drop and activation.

    Args:
        module (torch.nn.Module): Any PyTorch module.
        module_match (dict): Dictionary of full module names to freeze (all if empty)
        name (str): Full module name (prefix)

    Returns:
        torch.nn.Module: Resulting module

    Inspired by https://github.com/pytorch/pytorch/blob/a5895f85be0f10212791145bfedc0261d364f103/torch/nn/modules/batchnorm.py#L762
    """
    res = module
    is_match = True
    if module_match:
        is_match = name in module_match
    if is_match and isinstance(module, (nn.modules.batchnorm.BatchNorm2d, nn.modules.batchnorm.SyncBatchNorm)):
        res = FrozenBatchNorm2dFp32(module.num_features)
        res.num_features = module.num_features
        res.affine = module.affine
        if module.affine:
            res.weight.data = module.weight.data.clone().detach()
            res.bias.data = module.bias.data.clone().detach()
        res.running_mean.data = module.running_mean.data
        res.running_var.data = module.running_var.data
        res.eps = module.eps
        # timm BatchNormAct2d / SyncBatchNormAct bundle drop + activation into the norm layer
        for attr in ('drop', 'act'):
            if isinstance(getattr(module, attr, None), nn.Module):
                setattr(res, attr, getattr(module, attr))
    else:
        for child_name, child in module.named_children():
            full_child_name = '.'.join([name, child_name]) if name else child_name
            new_child = freeze_batch_norm_2d(child, module_match, full_child_name)
            if new_child is not child:
                res.add_module(child_name, new_child)
    return res


# From PyTorch internals
def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable):
            return x
        return tuple(repeat(x, n))
    return parse


to_1tuple = _ntuple(1)
to_2tuple = _ntuple(2)
to_3tuple = _ntuple(3)
to_4tuple = _ntuple(4)
to_ntuple = lambda n, x: _ntuple(n)(x)

# Replaces all linear layers with linear_replacement
# TODO: add int8 support for other linear layers including attn and convnets
def replace_linear(model, linear_replacement, include_modules=['c_fc', 'c_proj'], copy_weights=True):
    for name, module in model.named_children():
        if len(list(module.children())) > 0:
            replace_linear(module, linear_replacement, include_modules, copy_weights)

        if isinstance(module, torch.nn.Linear) and name in include_modules:
            old_module = model._modules[name]
            model._modules[name] = linear_replacement(
                module.in_features,
                module.out_features,
                module.bias is not None,
            )
            if copy_weights:
                model._modules[name].weight.data.copy_(old_module.weight.data)
                if model._modules[name].bias is not None:
                    # assign (not .data.copy_) so the bias adopts old_module's dtype rather than
                    # keeping linear_replacement's own default (float32) bias dtype -- a stale fp32
                    # bias silently upcasts this layer's output and corrupts dtype for everything
                    # downstream (e.g. the next LayerNorm, whose own weight/bias stay fp16).
                    model._modules[name].bias.data = old_module.bias.data.clone()

    return model

def convert_int8_model_to_inference_mode(model, dtype: Optional[torch.dtype] = None):
    for m in model.modules():
        if hasattr(m, 'prepare_for_eval'):
            # triton-based bnb layers (e.g. SwitchBackLinear): quantize the float weight and
            # discard the shadow copy. int8_original_dtype tells get_weight_dtype() what dtype
            # to cast activations to, since weight.dtype now reports torch.int8.
            int8_original_dtype = dtype if dtype is not None else m.weight.dtype
            m.prepare_for_eval()
            m.int8_original_dtype = int8_original_dtype
        elif getattr(getattr(m, 'weight', None), 'dtype', None) == torch.int8:
            # e.g. bnb.nn.Linear8bitLt: weight quantizes itself as soon as it's moved to a CUDA
            # device (no separate prepare_for_eval step), so it needs the same stamp applied here.
            # bias, if present, is never quantized and still reflects the pre-quantization dtype.
            if dtype is not None:
                m.int8_original_dtype = dtype
            elif getattr(m, 'bias', None) is not None:
                m.int8_original_dtype = m.bias.dtype
            else:
                m.int8_original_dtype = torch.float16


def feature_take_indices(
        num_features: int,
        indices: Optional[Union[int, List[int]]] = None,
        as_set: bool = False,
) -> Tuple[List[int], int]:
    """ Determine the absolute feature indices to 'take' from.

    Args:
        num_features: total number of features to select from
        indices: indices to select,
          None -> select all
          int -> select last n
          list/tuple of int -> return specified (-ve indices specify from end)
        as_set: return as a set

    Returns:
        List (or set) of absolute (from beginning) indices, Maximum index
    """
    if indices is None:
        indices = num_features  # all features if None

    if isinstance(indices, int):
        # convert int -> last n indices
        _assert(0 < indices <= num_features, f'last-n ({indices}) is out of range (1 to {num_features})')
        take_indices = [num_features - indices + i for i in range(indices)]
    else:
        take_indices: List[int] = []
        for i in indices:
            idx = num_features + i if i < 0 else i
            _assert(0 <= idx < num_features, f'feature index {idx} is out of range (0 to {num_features - 1})')
            take_indices.append(idx)

    if as_set:
        return set(take_indices), max(take_indices)

    return take_indices, max(take_indices)


def _out_indices_as_tuple(x: Union[int, Tuple[int, ...]]) -> Tuple[int, ...]:
    if isinstance(x, int):
        # if indices is an int, take last N features
        return tuple(range(-x, 0))
    return tuple(x)
