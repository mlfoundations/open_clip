import warnings

import pytest
import torch
from PIL import Image
from torchvision.transforms import Compose, InterpolationMode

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


@pytest.mark.parametrize("fill_color", [0, 255])
@pytest.mark.parametrize("resize_mode", ["shortest", "longest", "squash"])
@pytest.mark.parametrize("mode", ["1", "P", "PA", "CMYK"])
def test_image_transform_eval_converts_mode_before_resize(mode, resize_mode, fill_color):
    # Resizing and padding must honour interpolation and fill_color, not act on palette indices, 1-bit pixels or inks.
    ramp = torch.arange(256, dtype=torch.uint8).expand(192, 256)
    image = Image.fromarray(torch.stack([ramp, ramp.flip(1), ramp // 2], dim=-1).numpy()).convert(mode)
    transform = image_transform(64, is_train=False, mean=0.0, std=1.0, resize_mode=resize_mode, fill_color=fill_color)
    output = transform(image)
    assert torch.equal(output, transform(image.convert("RGB")))
    if resize_mode == "longest":
        assert torch.equal(output[:, 0], torch.full((3, 64), fill_color / 255))


@pytest.mark.parametrize("resize_mode, size", [("shortest", 64), ("longest", (64, 64)), ("squash", (64, 64))])
def test_image_transform_eval_keeps_transforms_and_repr(resize_mode, size):
    # Callers read transforms[0].size, and scripts/linear_probe.py compares the saved repr.
    transform = image_transform(64, is_train=False, resize_mode=resize_mode)
    assert transform.transforms[0].size == size
    assert repr(transform) == repr(Compose(transform.transforms))


@pytest.mark.parametrize("aug_cfg, unused", [
    (dict(color_jitter=(0.32, 0.32, 0.32, 0.08), color_jitter_prob=0.8, gray_scale_prob=0.2), None),
    (dict(gray_scale_prob=0.2), None),
    (dict(color_jitter=(0.32, 0.32, 0.32, 0.08)), "['color_jitter']"),
    (dict(gray_scale_prob=0.2, re_prob=0.1), "['re_prob']"),
])
def test_image_transform_warns_about_unused_aug_cfg_only(aug_cfg, unused):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        image_transform(32, is_train=True, aug_cfg=aug_cfg)
    messages = [str(w.message) for w in caught if "Unused augmentation cfg" in str(w.message)]
    assert len(messages) == (unused is not None)
    if unused is not None:
        assert f"({unused})" in messages[0]
