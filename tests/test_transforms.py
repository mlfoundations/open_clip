import pytest
import torch
from PIL import Image
from torchvision.io import decode_image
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


@pytest.mark.parametrize("is_train", [False, True])
@pytest.mark.parametrize("mode,color", [
    ("L", 91),
    ("LA", (91, 97)),
    ("RGB", (17, 91, 224)),
    ("RGBA", (17, 91, 224, 97)),
])
def test_image_transform_decoded_tensor_matches_rgb_image(tmp_path, is_train, mode, color):
    image = Image.new(mode, (32, 32), color)
    path = tmp_path / "image.png"
    image.save(path)
    transform = image_transform(32, is_train=is_train, mean=0.0, std=1.0)

    actual = transform(decode_image(str(path)))
    torch.testing.assert_close(actual, transform(image.convert("RGB")))
