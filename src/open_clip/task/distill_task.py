from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .image_text_task import ImageTextTask


class DistillCLIPTask(ImageTextTask):
    """Distillation task wrapping student model + frozen teacher + DistillClipLoss."""

    def __init__(
            self,
            student_model: nn.Module,
            teacher_model: nn.Module,
            *,
            loss: Optional[nn.Module] = None,
            default_loss: bool = True,
            local_loss: bool = False,
            gather_with_grad: bool = False,
            cache_labels: bool = True,
            rank: int = 0,
            world_size: int = 1,
            contrastive_loss_compute_dtype="model",
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
            verbose: bool = True,
    ):
        super().__init__(student_model, device=device, dtype=dtype, verbose=verbose)
        self.teacher = teacher_model
        self.teacher.eval()
        # Freeze teacher parameters
        for p in self.teacher.parameters():
            p.requires_grad = False
        if loss is not None:
            self.loss = loss
        elif default_loss:
            from open_clip.loss import DistillClipLoss
            self.loss = DistillClipLoss(
                local_loss=local_loss,
                gather_with_grad=gather_with_grad,
                cache_labels=cache_labels,
                rank=rank,
                world_size=world_size,
                contrastive_loss_compute_dtype=contrastive_loss_compute_dtype,
            )
        # else: eval-only construction, no self.loss attribute

    def train(self, mode: bool = True):
        """Override to keep teacher always in eval mode."""
        super().train(mode)
        self.teacher.eval()
        return self

    def accum_shared_inputs(self, accum_batches: List[Dict]) -> Dict[str, torch.Tensor]:
        # Run the frozen teacher once per microbatch. Its scale and bias apply to the whole window.
        outputs = [self.teacher(**self.model_inputs(batch)) for batch in accum_batches]
        return {
            f'dist_{key}': value if key in ('logit_scale', 'logit_bias') else torch.cat([out[key] for out in outputs])
            for key, value in outputs[0].items()
        }

    def training_forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[Dict, Dict]:
        inputs = self.model_inputs(batch)
        model_out = self.trainable_module(**inputs)
        report = self._report(model_out)  # capture before the dist_* merge
        with torch.no_grad():
            teacher_out = self.teacher(**inputs)
        model_out.update({f'dist_{k}': v for k, v in teacher_out.items()})
        losses = self.loss(**model_out, output_dict=True)
        total_loss = sum(v for k, v in losses.items() if k.endswith('_loss'))
        losses["loss"] = total_loss
        return losses, report
