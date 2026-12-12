"""Small, self-contained layer primitives shared across the model towers (norms, activations, layer scale).

Kept dependency-free (torch only) so any module -- the CLIP/text transformers, the GenLIP/GenLAP trunk, audio
front-ends -- can import these without pulling in the heavier transformer/model modules.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops.misc import FrozenBatchNorm2d


class LayerNormFp32(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16/bf16 (by casting to float32 and back)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x.to(torch.float32), self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class RmsNormFp32(nn.RMSNorm):
    """Subclass torch's RMSNorm to handle fp16/bf16 (by casting to float32 and back)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.rms_norm(x.to(torch.float32), self.normalized_shape, self.weight, self.eps)
        return x.to(orig_type)


class FrozenBatchNorm2dFp32(FrozenBatchNorm2d):
    """FrozenBatchNorm2d that keeps fp32 stats under fp16/bf16 (casts the output back to the input dtype).

    Optionally carries the ``drop`` / ``act`` of a frozen timm ``BatchNormAct2d``.
    """

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__(num_features, eps=eps)
        self.drop = nn.Identity()
        self.act = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = super().forward(x).to(x.dtype)
        return self.act(self.drop(x))


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm (with cast back to input dtype)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.to(orig_type)


class QuickGELU(nn.Module):
    # NOTE This is slower than nn.GELU or nn.SiLU and uses more GPU memory
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.init_values = init_values
        self.gamma = nn.Parameter(torch.empty(dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x):
        gamma = self.gamma.to(x.dtype)
        return x.mul_(gamma) if self.inplace else x * gamma
