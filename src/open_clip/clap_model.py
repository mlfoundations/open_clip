"""CLAP model."""
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .attention import AttnBackendArg, parse_attn_backend_cfg, resolve_attn_backend
from .model_traits import CLAP_TRAITS
from .audio.config import CLIPAudioCfg
from .model import CLIPTextCfg, _build_text_tower, _compute_logits


def _build_audio_tower(
        embed_dim: int,
        audio_cfg: CLIPAudioCfg,
):
    from .audio.tower import AudioTower

    return AudioTower(audio_cfg, embed_dim)


class CLAP(nn.Module):
    """Contrastive Language-Audio Pretraining model."""

    traits = CLAP_TRAITS  # audio_input / requires_naflex_data resolved per tower by the factory
    output_dict: torch.jit.Final[bool]

    def __init__(
            self,
            embed_dim: int,
            audio_cfg: CLIPAudioCfg,
            text_cfg: CLIPTextCfg,
            quick_gelu: bool = False,
            init_logit_scale: float = np.log(1 / 0.07),
            init_logit_bias: Optional[float] = None,
            nonscalar_logit_scale: bool = False,
            cast_dtype: Optional[torch.dtype] = None,
            output_dict: bool = False,
    ):
        super().__init__()
        self.output_dict = output_dict
        self.embed_dim = embed_dim
        self.audio = _build_audio_tower(embed_dim, audio_cfg)
        self.text = _build_text_tower(embed_dim, text_cfg, quick_gelu, cast_dtype)
        self.context_length = self.text.context_length
        self.vocab_size = self.text.vocab_size
        self._training_head = getattr(self.audio, 'training_head', False)

        lshape = [1] if nonscalar_logit_scale else []
        self.logit_scale = nn.Parameter(torch.ones(lshape) * init_logit_scale)
        if init_logit_bias is not None:
            self.logit_bias = nn.Parameter(torch.ones(lshape) * init_logit_bias)
        else:
            self.logit_bias = None

    def lock_text_tower(self, unlocked_layers: int = 0, freeze_layer_norm: bool = True, pooler_in_head: bool = True):
        self.text.lock(unlocked_layers, freeze_layer_norm, pooler_in_head)

    def set_grad_checkpointing(self, enable: bool = True, impl: str = 'inline'):
        self.audio.set_grad_checkpointing(enable, impl=impl)
        self.text.set_grad_checkpointing(enable, impl=impl)

    def set_attn_backend(self, backend: Optional[AttnBackendArg] = None) -> None:
        cfg = parse_attn_backend_cfg(backend)
        if cfg is None:
            return
        if cfg.vision is not None:
            raise ValueError("attn_backend['vision'] is not supported by CLAP (use 'audio').")
        if cfg.cross is not None:
            raise ValueError("attn_backend['cross'] is not supported by CLAP.")

        applied = False
        if cfg.audio is not None:
            self.audio.set_attn_backend(cfg.audio)
            applied = True
        elif cfg.default is not None and self.audio.supports_attn_backend(cfg.default):
            self.audio.set_attn_backend(cfg.default)
            applied = True

        if cfg.self is not None:
            if hasattr(self.text, 'set_attn_backend'):
                self.text.set_attn_backend(cfg.self)
                applied = True
            else:
                raise ValueError(
                    f"attn_backend['self']={cfg.self!r} is not supported by {type(self.text).__name__}."
                )
        elif cfg.default is not None and hasattr(self.text, 'set_attn_backend'):
            self.text.set_attn_backend(cfg.default)
            applied = True

        if (
                not applied
                and cfg.default is not None
                and resolve_attn_backend(cfg.default) in ('varlen', 'flex')
                and not any((cfg.vision, cfg.audio, cfg.self, cfg.cross))
        ):
            raise ValueError(f"attn_backend={cfg.default!r} is not supported by any tower on this CLAP model.")

    def no_weight_decay(self):
        no_wd = set()
        if hasattr(self.audio, 'no_weight_decay'):
            for n in self.audio.no_weight_decay():
                no_wd.add('audio.' + n)
        if hasattr(self.text, 'no_weight_decay'):
            for n in self.text.no_weight_decay():
                no_wd.add('text.' + n)
        return no_wd

    def _encode_audio(self, audio, normalize: bool = False):
        if self._training_head:
            features = self.audio(audio, apply_proj=False)
        else:
            features = self.audio(audio)
        return F.normalize(features, dim=-1) if normalize else features

    def encode_audio(self, audio, normalize: bool = False):
        return self._encode_audio(audio, normalize=normalize)

    def _encode_text(self, text, normalize: bool = False):
        features = self.text(text)
        return F.normalize(features, dim=-1) if normalize else features

    def encode_text(self, text, normalize: bool = False):
        return self._encode_text(text, normalize=normalize)

    def get_logits(self, audio, text):
        audio_features = self._encode_audio(audio, normalize=True)
        text_features = self._encode_text(text, normalize=True)
        return _compute_logits(audio_features, text_features, self.logit_scale.exp(), self.logit_bias)

    def forward(
            self,
            audio=None,
            text: Optional[torch.Tensor] = None,
    ):
        if self._training_head and audio is not None:
            audio_features = self._encode_audio(audio, normalize=True)
            audio_features = self.audio.proj(audio_features)
            audio_features = F.normalize(audio_features, dim=-1)
        else:
            audio_features = self._encode_audio(audio, normalize=True) if audio is not None else None
        text_features = self._encode_text(text, normalize=True) if text is not None else None

        if self.output_dict:
            out_dict = {
                "audio_features": audio_features,
                "text_features": text_features,
                "logit_scale": self.logit_scale.exp(),
            }
            if self.logit_bias is not None:
                out_dict['logit_bias'] = self.logit_bias.clone()
            return out_dict

        if self.logit_bias is not None:
            return audio_features, text_features, self.logit_scale.exp(), self.logit_bias.clone()
        return audio_features, text_features, self.logit_scale.exp()
