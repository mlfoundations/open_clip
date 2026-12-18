import pytest
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode

from open_clip.transform import image_transform


def test_image_transform_scalar_zero_mean_not_replaced_by_default():
    # Scalar mean/std broadcast to all channels; 0 is a valid value, not "unset".
    transform = image_transform(32, is_train=False, mean=0.0, std=1.0)
    image = transform(Image.new("RGB", (32, 32), (255, 0, 0)))
    assert torch.equal(image[0], torch.ones(32, 32))


def test_image_transform_train_uses_requested_interpolation():
    transform = image_transform(32, is_train=True, interpolation="bilinear")
    assert transform.transforms[0].interpolation == InterpolationMode.BILINEAR


@pytest.mark.parametrize("kwargs", [
    dict(is_train=True), dict(is_train=False), dict(is_train=False, resize_mode="longest"),
])
def test_image_transform_uint8_tensor(kwargs):
    # torchvision.io.decode_image returns CHW uint8
    transform = image_transform(32, mean=0.0, std=1.0, **kwargs)
    image = transform(torch.full((3, 48, 48), 255, dtype=torch.uint8))
    assert torch.equal(image, torch.ones(3, 32, 32))


def test_image_transform_longest_rgb_padding_matches_pil():
    transform = image_transform(
        32, is_train=False, resize_mode="longest", fill_color=(10, 20, 30), mean=0.0, std=1.0,
    )
    expected = transform(Image.new("RGB", (32, 17), "white"))
    image = transform(torch.full((3, 17, 32), 255, dtype=torch.uint8))
    assert torch.equal(image, expected)
