import sys

import pytest
import torch

from open_clip import factory
from open_clip_train.legacy_main import main as legacy_main
from open_clip_train.main import main


def _train(model_name, tmp_path, *extra_args):
    main([
        '--device', 'cpu',
        '--logs', str(tmp_path),
        '--save-frequency', '1',
        '--zeroshot-frequency', '1',
        '--dataset-type', 'synthetic',
        '--train-num-samples', '16',
        '--warmup', '1',
        '--batch-size', '4',
        '--lr', '1e-3',
        '--wd', '0.1',
        '--epochs', '1',
        '--workers', '2',
        '--model', model_name,
        *extra_args,
    ])


@pytest.mark.skipif(sys.platform.startswith('darwin'), reason="macos pickle bug with locals")
def test_training(tmp_path):
    _train('RN50', tmp_path)


@pytest.mark.skipif(sys.platform.startswith('darwin'), reason="macos pickle bug with locals")
def test_training_coca(tmp_path):
    _train('coca_ViT-B-32', tmp_path)


@pytest.mark.skipif(sys.platform.startswith('darwin'), reason="macos pickle bug with locals")
@pytest.mark.parametrize("model_name", ['mammut2_ViT-B-32', 'mammut2-moderntext_ViT-B-32'])
def test_training_mammut(model_name, tmp_path):
    _train(model_name, tmp_path, '--coca-caption-loss-weight', '1.0')


@pytest.mark.parametrize("entrypoint", [main, legacy_main], ids=["main", "legacy"])
def test_distill_force_image_size(tmp_path, monkeypatch, entrypoint):
    # Loading a 2x2 teacher grid for a 2x3 batch requires positional interpolation.
    monkeypatch.setitem(factory._MODEL_CONFIGS, "tiny-distill", dict(
        embed_dim=16,
        vision_cfg=dict(image_size=32, patch_size=16, width=32, head_width=16, layers=1),
        text_cfg=dict(context_length=8, width=16, heads=2, layers=1),
    ))
    teacher = tmp_path / "teacher.pt"
    torch.save(factory.create_model("tiny-distill").state_dict(), teacher)
    entrypoint([
        "--model", "tiny-distill", "--distill-model", "tiny-distill", "--distill-pretrained", str(teacher),
        "--force-image-size", "32", "48",
        "--device", "cpu", "--precision", "fp32", "--workers", "0", "--epochs", "1",
        "--dataset-type", "synthetic", "--train-num-samples", "2", "--batch-size", "2",
        "--logs", str(tmp_path), "--name", "distill",
    ])
    checkpoint = tmp_path / "distill" / "checkpoints" / "epoch_1.pt"
    state = torch.load(checkpoint, weights_only=True)["state_dict"]
    assert state["visual.positional_embedding"].shape[0] == 1 + 2 * 3


def test_training_text_attention_mask_rejected_for_clip(tmp_path):
    """An explicit text mask with a non-consumer model must fail before training."""
    with pytest.raises(ValueError, match='text-attention-mask'):
        _train('RN50', tmp_path, '--text-attention-mask')


def test_training_lock_text_rejected_for_mammut(tmp_path):
    """MaMMUT has one decoder for both text passes, there is no separate text tower to lock."""
    with pytest.raises(ValueError, match='--lock-text requires'):
        _train('mammut2_ViT-B-32', tmp_path, '--lock-text')


@pytest.mark.skipif(sys.platform.startswith('darwin'), reason="macos pickle bug with locals")
def test_training_mt5(tmp_path):
    _train('mt5-base-ViT-B-32', tmp_path, '--lock-text', '--lock-text-unlocked-layers', '2')


@pytest.mark.skipif(sys.platform.startswith('darwin'), reason="macos pickle bug with locals")
def test_training_unfreezing_vit(tmp_path):
    _train('ViT-B-32', tmp_path, '--lock-image', '--lock-image-unlocked-groups', '5', '--accum-freq', '2')
