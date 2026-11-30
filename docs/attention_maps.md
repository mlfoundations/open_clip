# Visualizing attention maps

OpenCLIP models do not return attention weights from `encode_image`, but they can be pulled out of any
ViT image tower with the `AttentionExtract` helper in [timm](https://github.com/huggingface/pytorch-image-models).
The same snippet works for native OpenCLIP ViTs (`ViT-B-16`, `ViT-L-14`, ...) and for timm-backed towers
(`EVA02-*`, `ViT-*-SigLIP`, ...).

It needs `timm` and `matplotlib`, and OpenCLIP 4.x (3.x built native ViTs on `nn.MultiheadAttention`, which
does not expose the attention matrix this way).

```python
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from timm.utils import AttentionExtract

import open_clip

# A native ViT. timm-backed towers work too, e.g. ('EVA02-B-16', 'merged2b_s8b_b131k').
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16', pretrained='laion2b_s34b_b88k')
visual = model.visual.eval()

# Attention maps only exist on the explicit softmax path, so turn off F.scaled_dot_product_attention.
for m in visual.modules():
    if hasattr(m, 'use_sdpa'):
        m.use_sdpa = False    # native OpenCLIP attention
    if hasattr(m, 'fused_attn'):
        m.fused_attn = False  # timm attention

extractor = AttentionExtract(visual, method='fx')  # captures every '*attn.softmax' node

image = preprocess(Image.open('image.jpg').convert('RGB')).unsqueeze(0)
with torch.no_grad():
    attn_maps = extractor(image)  # {node name: (batch, heads, tokens, tokens)}, in block order

trunk = getattr(visual, 'trunk', visual)  # timm-backed towers keep the ViT in .trunk
grid_h, grid_w = trunk.patch_embed.grid_size if hasattr(trunk, 'patch_embed') else visual.grid_size
mean = torch.tensor(visual.image_mean).view(3, 1, 1)
std = torch.tensor(visual.image_std).view(3, 1, 1)
rgb = (image[0] * std + mean).clamp(0, 1).permute(1, 2, 0)

block_maps = [(name, attn) for name, attn in attn_maps.items() if 'blocks' in name]
show = [0, 2, 4, 6, len(block_maps) - 1]
fig, axes = plt.subplots(1, len(show), figsize=(3 * len(show), 3.2))
for ax, idx in zip(axes, show):
    name, attn = block_maps[idx]
    attn = attn[0].mean(0)                         # average heads -> (tokens, tokens)
    num_prefix = attn.shape[-1] - grid_h * grid_w  # class / register tokens ahead of the patch tokens
    if num_prefix:
        patch_attn = attn[0, num_prefix:]          # what the class token attends to
    else:
        patch_attn = attn.mean(0)                  # no class token: mean attention each patch receives
    heat = F.interpolate(patch_attn.reshape(1, 1, grid_h, grid_w), size=image.shape[-2:], mode='bilinear')[0, 0]
    ax.imshow(rgb)
    ax.imshow(heat, cmap='jet', alpha=0.5)
    ax.set_title(f'block {idx}')
    ax.axis('off')
plt.show()
```

## Notes

- **Look at several blocks, not just the last.** Early and middle blocks usually follow the image content.
  In later blocks the class token tends to attend to a few fixed background patches instead (the artifact
  behaviour described in [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)), so a
  last-block map alone often looks wrong when the extraction is fine. Which blocks are informative varies
  by model.
- **Fused attention must be off.** `F.scaled_dot_product_attention` never materializes the attention
  matrix, hence the `use_sdpa` / `fused_attn` switches. This changes the output only at float rounding
  level, but it is slower and uses more memory, so use a separate model instance for visualization.
- **Towers without a class token** (e.g. SigLIP, which pools with an attention head) fall back to the mean
  attention each patch receives. That is a different quantity from a class-token map and is dominated by
  the few patches every token attends to.
- **`AttentionExtract` options.** `method='hook'` uses forward hooks on the `*attn_drop` modules instead of
  FX tracing, and `names=[...]` selects specific nodes or modules. For CoCa models the default match also
  returns the attention pooler map (`attn_pool.attn.softmax`); the `'blocks' in name` filter above drops it.
- ConvNeXt and ResNet image towers have no attention maps to extract.
