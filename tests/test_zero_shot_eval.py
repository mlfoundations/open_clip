from types import SimpleNamespace

import pytest
import torch

from open_clip import CLIP, build_zero_shot_classifier, build_zero_shot_classifier_legacy
from open_clip.tokenizer import SimpleTokenizer
from open_clip_train import zero_shot as zero_shot_module
from open_clip_train.eval_utils import accuracy


class _BareModel:
    visual = object()

    def encode_image(self, image, normalize=False):
        raise NotImplementedError

    def encode_text(self, text, normalize=False):
        raise NotImplementedError


class _WrappedModel:
    def __init__(self, module):
        self.module = module


class _DataWrapper:
    def __init__(self):
        self.dataloader = object()


def test_zero_shot_eval_handles_already_unwrapped_model(monkeypatch):
    bare_model = _BareModel()
    build_models = []
    run_models = []

    monkeypatch.setattr(zero_shot_module, "get_tokenizer", lambda _model: object())

    class _NullContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(zero_shot_module, "get_autocast", lambda *_args, **_kwargs: _NullContext)
    monkeypatch.setattr(
        zero_shot_module,
        "build_zero_shot_classifier",
        lambda model, **_kwargs: build_models.append(model) or object(),
    )

    def _run(model, classifier, dataloader, args, **kwargs):
        run_models.append(model)
        return 1.0, 1.0

    monkeypatch.setattr(zero_shot_module, "run_zero_shot_classifier", _run)

    args = SimpleNamespace(
        distributed=False,
        zeroshot_frequency=1,
        epochs=1,
        model="ViT-B-32",
        device="cpu",
        precision="fp32",
        batch_size=1,
        rank=0,
        fsdp=False,
    )
    data = {"imagenet-val": _DataWrapper()}

    results = zero_shot_module.zero_shot_eval(bare_model, data, epoch=1, args=args)

    assert results["imagenet-zeroshot-val-top1"] == 1.0
    # get_model_from_task passes the bare model through unchanged
    assert build_models == [bare_model]
    assert run_models == [bare_model]


def test_zero_shot_eval_unwraps_wrapped_model_once(monkeypatch):
    bare_model = _BareModel()
    wrapped_model = _WrappedModel(bare_model)
    build_models = []
    run_models = []

    class _NullContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(zero_shot_module, "get_autocast", lambda *_args, **_kwargs: _NullContext)
    monkeypatch.setattr(zero_shot_module, "get_tokenizer", lambda _model: object())
    monkeypatch.setattr(
        zero_shot_module,
        "build_zero_shot_classifier",
        lambda model, **_kwargs: build_models.append(model) or object(),
    )

    def _run(model, classifier, dataloader, args, **kwargs):
        run_models.append(model)
        return 1.0, 1.0

    monkeypatch.setattr(zero_shot_module, "run_zero_shot_classifier", _run)

    args = SimpleNamespace(
        distributed=True,
        zeroshot_frequency=1,
        epochs=1,
        model="ViT-B-32",
        device="cpu",
        precision="fp32",
        batch_size=1,
        rank=0,
        fsdp=False,
    )
    data = {"imagenet-val": _DataWrapper()}

    results = zero_shot_module.zero_shot_eval(wrapped_model, data, epoch=1, args=args)

    assert results["imagenet-zeroshot-val-top1"] == 1.0
    # get_model_from_task unwraps .module from the DDP-like wrapper
    assert build_models == [wrapped_model]  # build_zero_shot_classifier gets model_or_task
    assert run_models == [wrapped_model]  # run_zero_shot_classifier gets model_or_task


def test_zero_shot_eval_skips_generative_model_without_text_tower():
    """A generative VLM (image tower, but no encode_text) skips the contrastive zero-shot path."""
    class _GenerativeModel:
        visual = object()

        def encode_image(self, image, normalize=False):
            raise NotImplementedError
        # no encode_text -> no contrastive text tower (e.g. GenLIP)

    args = SimpleNamespace(
        distributed=False,
        zeroshot_frequency=1,
        epochs=1,
        model="naflexgenlip_b16",
        device="cpu",
        precision="fp32",
        batch_size=1,
        rank=0,
        fsdp=False,
    )
    data = {"imagenet-val": _DataWrapper()}

    results = zero_shot_module.zero_shot_eval(_GenerativeModel(), data, epoch=1, args=args)

    assert results == {}


def test_zero_shot_eval_rejects_non_image_model():
    class _AudioModel:
        audio = object()

    args = SimpleNamespace(
        distributed=False,
        zeroshot_frequency=1,
        epochs=1,
        model="CLAP-test",
        device="cpu",
        precision="fp32",
        batch_size=1,
        rank=0,
        fsdp=False,
    )
    data = {"imagenet-val": _DataWrapper()}

    with pytest.raises(ValueError, match="ImageNet zero-shot"):
        zero_shot_module.zero_shot_eval(_AudioModel(), data, epoch=1, args=args)


def test_accuracy_returns_python_floats():
    output = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 2.0],
        ]
    )
    target = torch.tensor([0, 1])

    top1, top2 = accuracy(output, target, topk=(1, 2))

    assert isinstance(top1, float)
    assert isinstance(top2, float)
    assert top1 == 1.0
    assert top2 == 2.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_accuracy_only_counts_finite_scores(dtype):
    output = torch.tensor([
        [torch.nan, 0.9, 0.1],  # valid winner behind a broken class
        [torch.nan, 0.9, 0.1],  # broken target, even when k covers every class
        [torch.inf, 0.9, -torch.inf],
        [0.1, -torch.inf, 0.9],
        [torch.nan, torch.nan, torch.nan],
        [0.9, 0.1, 0.5],
    ], dtype=dtype)
    target = torch.tensor([1, 0, 1, 1, 2, 2])

    assert accuracy(output, target, topk=(1, 2, 3)) == [2., 3., 3.]


def test_run_zero_shot_classifier_keeps_invalid_examples_in_denominator():
    class _Model:
        def __call__(self, image):
            return {"image_features": image}

    args = SimpleNamespace(device="cpu", precision="fp32", batch_size=2, rank=0, fsdp=False)
    images = torch.tensor([[1., 0.], [torch.nan, torch.nan]])
    target = torch.tensor([0, 1])
    classifier = torch.eye(2)

    result = zero_shot_module.run_zero_shot_classifier(_Model(), classifier, [(images, target)], args)

    assert result == (0.5, 0.5)


def test_run_zero_shot_classifier_accepts_naflex_image_dict():
    class _Model:
        def __call__(self, image):
            features = torch.zeros(image["patches"].shape[0], 2)
            features[:, 0] = 1
            return {"image_features": features}

    classifier = torch.zeros(2, 5)
    classifier[0, 0] = 1
    images = {
        "patches": torch.zeros(2, 4, 16 * 16 * 3),
        "patch_coord": torch.zeros(2, 4, 2, dtype=torch.long),
        "patch_valid": torch.ones(2, 4, dtype=torch.bool),
        "seq_len": 4,
    }
    target = torch.zeros(2, dtype=torch.long)
    args = SimpleNamespace(
        device="cpu",
        precision="fp32",
        batch_size=2,
        rank=0,
        fsdp=False,
        use_naflex=True,
    )

    top1, top5 = zero_shot_module.run_zero_shot_classifier(_Model(), classifier, [(images, target)], args)

    assert top1 == 1.0
    assert top5 == 1.0


def test_run_zero_shot_classifier_uses_task_dummy_batch_for_fsdp_non_rank0(monkeypatch):
    calls = []

    class _Task:
        def create_dummy_batch(self, batch_size, device, dtype):
            calls.append((batch_size, device, dtype))
            return {
                "image": {
                    "patches": torch.zeros(batch_size, 4, 16 * 16 * 3, device=device, dtype=dtype),
                    "patch_coord": torch.zeros(batch_size, 4, 2, device=device, dtype=torch.long),
                    "patch_valid": torch.ones(batch_size, 4, device=device, dtype=torch.bool),
                    "seq_len": 4,
                },
                "text": torch.zeros(batch_size, 77, device=device, dtype=torch.long),
            }

        def __call__(self, image):
            raise AssertionError("rank 1 should stop before forward when broadcast signal is zero")

    monkeypatch.setattr(torch.distributed, "broadcast", lambda *_args, **_kwargs: None)
    args = SimpleNamespace(
        device="cpu",
        precision="fp32",
        batch_size=2,
        rank=1,
        fsdp=True,
        use_naflex=True,
    )

    top1, top5 = zero_shot_module.run_zero_shot_classifier(
        _Task(),
        torch.zeros(2, 5),
        [],
        args,
        use_fsdp_eval=True,
    )

    assert (top1, top5) == (0., 0.)
    assert calls == [(1, torch.device("cpu"), None)]


@pytest.mark.parametrize("modality", ["image", "audio"])
@pytest.mark.parametrize("output_dict", [False, True])
def test_classifier_fsdp_ranks_match_local_execution(modality, output_dict, monkeypatch):
    from open_clip_train.audio_zero_shot import run_audio_zero_shot_classifier

    class Model:
        def __init__(self):
            self.batch_sizes = []

        def create_dummy_batch(self, batch_size, device, dtype):
            value = torch.ones(batch_size, 3, device=device, dtype=dtype)
            return {modality: {"waveform": value} if modality == "audio" else value}

        def __call__(self, **inputs):
            value = inputs[modality]
            features = value["waveform"] if modality == "audio" else value
            self.batch_sizes.append(len(features))
            return {f"{modality}_features": features} if output_dict else (features,)

    runner = zero_shot_module.run_zero_shot_classifier if modality == "image" else run_audio_zero_shot_classifier
    batches = []
    for n in (2, 3):
        features, targets = torch.eye(3)[:n], torch.arange(n)
        batches.append((features, targets) if modality == "image" else
                       {"audio": {"waveform": features}, "target": targets})
    args = SimpleNamespace(device="cpu", precision="fp32", rank=0, fsdp=True, batch_size=2)
    expected = runner(Model(), torch.eye(3), batches, args)
    signals = []
    monkeypatch.setattr(torch.distributed, "broadcast", lambda signal, src: signals.append(signal.item()))
    model = Model()
    assert runner(model, torch.eye(3), batches, args, use_fsdp_eval=True) == expected == (1., 1.)
    assert model.batch_sizes == [2, 3]
    assert signals == [1, 1, 0]

    pending = iter(signals)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda signal, src: signal.fill_(next(pending)))
    args.rank = 1
    model = Model()
    assert runner(model, torch.eye(3), None, args, use_fsdp_eval=True) == (0., 0.)
    assert model.batch_sizes == [1, 1]
    assert next(pending, None) is None


@pytest.mark.parametrize("builder", [build_zero_shot_classifier, build_zero_shot_classifier_legacy])
def test_build_zero_shot_classifier_mixed_templates(builder):
    torch.manual_seed(0)
    model = CLIP(
        embed_dim=8,
        vision_cfg=dict(image_size=16, patch_size=8, width=32, head_width=8, layers=1),
        text_cfg=dict(context_length=8, vocab_size=49408, width=32, heads=4, layers=1),
    ).eval()
    tokenizer = SimpleTokenizer(context_length=8)
    classnames = ["cat", "dog", "bird"]
    templates = ["a photo of a {}.", lambda name: f"a drawing of a {name}."]

    expected = build_zero_shot_classifier(
        model,
        tokenizer,
        classnames,
        ["a photo of a {}.", "a drawing of a {}."],
    )
    actual = builder(model, tokenizer, classnames, templates)

    assert actual.shape == (8, 3)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("builder", [build_zero_shot_classifier, build_zero_shot_classifier_legacy])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_zero_shot_classifier_cancelling_templates(builder, dtype):
    def tokenizer(prompts):
        features = {"up": [1, 0], "down": [-1, 0], "left": [0, 1]}
        return torch.tensor([features[p] for p in prompts], dtype=dtype)

    def model(text):
        return {"text_features": text}

    weights = builder(model, tokenizer, ["up", "left"], ["{}", lambda name: "down" if name == "up" else name])

    torch.testing.assert_close(weights, torch.tensor([[0, 0], [0, 1]], dtype=dtype))
