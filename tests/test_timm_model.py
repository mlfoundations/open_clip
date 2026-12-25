import pytest
import torch

pytest.importorskip("timm")

from open_clip.timm_model import TimmModel


@pytest.mark.parametrize("model_name", ["resnet10t", "mobilenetv3_small_050", "mobilenetv4_conv_small_050"])
@pytest.mark.parametrize("pool, proj", [
    ("avg", "linear"),
    ("", "mlp"),
    ("abs_attn", ""),
    ("rot_attn", "linear"),
])
def test_projection_matches_trunk_output(model_name, pool, proj):
    # The MobileNet trunks return head_hidden_size features, which is more than num_features.
    model = TimmModel(model_name, embed_dim=16, pool=pool, proj=proj).eval()
    with torch.no_grad():
        features = model(torch.zeros(2, 3, 224, 224))
    assert features.shape == (2, 16)
