"""Gradient-accumulation equivalence (github.com/mlfoundations/open_clip issue #761).

open_clip's accumulation is the cached-feature scheme: every accumulation step computes the loss
over the FULL effective batch with only that step's microbatch features live. The per-step backward
therefore yields one term of the chain-rule partition d(L_full)/dtheta = sum_j (dL/df_j)(df_j/dtheta),
and the accumulated gradient must EQUAL the single full-batch gradient -- no 1/accum_freq scaling
(adding one, as #761 proposed, would be wrong). logit_scale/logit_bias are the exception: they are
live on every step, so without the detach fix their gradient is over-counted by accum_freq.
"""
import contextlib
import types

import pytest
import torch

from open_clip.model import CLIP
from open_clip.coca_model import CoCa
from open_clip.mammut_model import MaMMUT
from open_clip.task import CLIPTask, CoCaTask, DistillCLIPTask
from open_clip_train.loss import create_loss_from_args
from open_clip_train.train import _train_step_eager, make_loss_scale_fn

ACCUM_FREQ = 4
MICRO_BS = 2


def _make_args(accum_freq=1):
    return types.SimpleNamespace(
        device="cpu",
        accum_freq=accum_freq,
        grad_clip_norm=None,
        naflex_loss_scale='none',
        batch_size=MICRO_BS,
    )


def _tiny_task(patch_dropout=0.0):
    torch.manual_seed(0)
    model = CLIP(
        embed_dim=32,
        vision_cfg=dict(image_size=32, layers=2, width=64, patch_size=16, patch_dropout=patch_dropout),
        text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=2),
        output_dict=True,
    ).double()
    task = CLIPTask(model, verbose=False)
    task.train()
    return task, model


def _grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_grad_accum_matches_full_batch():
    task, model = _tiny_task()
    # lr=0 optimizer: _train_step_eager steps internally; keep params fixed so grads are comparable
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    torch.manual_seed(1)
    images = torch.randn(ACCUM_FREQ * MICRO_BS, 3, 32, 32, dtype=torch.float64)
    texts = torch.randint(1, 60, (ACCUM_FREQ * MICRO_BS, 8))

    # reference: single full-batch backward
    optimizer.zero_grad()
    losses, _ = task.training_forward({'image': images, 'text': texts})
    losses['loss'].backward()
    grads_full = _grads(model)

    # accumulation through the real train-step code
    optimizer.zero_grad()
    args = _make_args(accum_freq=ACCUM_FREQ)
    accum_state = ([], {})
    result = None
    for j in range(ACCUM_FREQ):
        batch = {
            'image': images[j * MICRO_BS:(j + 1) * MICRO_BS],
            'text': texts[j * MICRO_BS:(j + 1) * MICRO_BS],
            # variable-text collators always emit text_valid; CLIP's forward doesn't take it
            'text_valid': torch.ones(MICRO_BS, 8, dtype=torch.bool),
        }
        result = _train_step_eager(
            task, batch, accum_state, optimizer, scaler=None,
            autocast=contextlib.nullcontext, args=args,
        )
        if result is not None:
            accum_state = result[-1]
    assert result is not None, 'final accumulation step must produce a result'
    grads_accum = _grads(model)

    assert grads_full.keys() == grads_accum.keys()
    for name in grads_full:
        g_full, g_accum = grads_full[name], grads_accum[name]
        ratio = (g_accum.norm() / g_full.norm()).item()
        # the whole point of #761: NO 1/accum_freq scaling is needed -- gradients must match 1:1,
        # including logit_scale (over-counted by exactly accum_freq before the detach fix)
        assert torch.allclose(g_accum, g_full, rtol=1e-9, atol=1e-12), (
            f'{name}: accumulated gradient diverges from full-batch gradient (norm ratio {ratio:.4f})'
        )


@pytest.mark.parametrize("legacy", [False, True])
def test_grad_accum_replays_patch_dropout(legacy):
    task, model = _tiny_task(patch_dropout=0.5)
    batches = [
        {"image": torch.randn(n, 3, 32, 32, dtype=torch.float64), "text": torch.randint(1, 60, (n, 8))}
        for n in (2, 3)
    ]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    class Loader:
        num_batches = len(batches)
        num_samples = sum(len(b["text"]) for b in batches)

        def __iter__(self):
            for batch in batches:
                torch.rand(1)  # Data augmentation can consume randomness between forwards.
                yield batch

    # Keep both graphs for the reference. A single larger forward can draw different masks.
    before = torch.get_rng_state()
    outputs = [model(**batch) for batch in Loader()]
    loss = task.loss(
        torch.cat([out["image_features"] for out in outputs]),
        torch.cat([out["text_features"] for out in outputs]),
        outputs[-1]["logit_scale"],
    )
    loss.backward()
    expected = _grads(model)
    after = torch.get_rng_state()
    optimizer.zero_grad()

    torch.set_rng_state(before)
    args = _make_args(accum_freq=len(batches))
    if legacy:
        from open_clip_train.legacy_train import train_one_epoch

        data = {"train": types.SimpleNamespace(dataloader=Loader(), set_epoch=lambda epoch: None)}
        args.precision = "fp32"
        args.distill = False
        args.skip_scheduler = True
        args.log_every_n_steps = 0
        train_one_epoch(model, data, task.loss, 0, optimizer, None, None, None, args)
    else:
        state = ([], {})
        for batch in Loader():
            _train_step_eager(task, batch, state, optimizer, None, contextlib.nullcontext, args)

    torch.testing.assert_close(_grads(model), expected, rtol=1e-9, atol=1e-12)
    assert torch.equal(torch.get_rng_state(), after)


@pytest.mark.parametrize('bias', [None, -1.0])
def test_distill_grad_accum_matches_full_batch(bias):
    _, student = _tiny_task()
    teacher = CLIP(
        embed_dim=16,
        vision_cfg=dict(image_size=32, layers=1, width=64, patch_size=16),
        text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
        init_logit_scale=1.0, init_logit_bias=bias, nonscalar_logit_scale=bias is not None, output_dict=True,
    ).double()
    task = DistillCLIPTask(student, teacher, verbose=False).train()
    optimizer = torch.optim.SGD(student.parameters(), lr=0.0)
    full = {
        'image': torch.randn(5, 3, 32, 32, dtype=torch.float64),
        'text': torch.randint(1, 60, (5, 8)),
        'text_valid': torch.ones(5, 8, dtype=torch.bool),
    }
    expected, _ = task(full)
    expected['loss'].backward()
    grads = _grads(student)
    optimizer.zero_grad()

    calls = []

    def record_teacher(module, args, output):
        calls.append((output['image_features'].shape[0], torch.is_grad_enabled()))

    def check_teacher_scalars(module, args, kwargs):
        # A constant bias cancels in softmax, so comparing the losses alone cannot check it.
        torch.testing.assert_close(kwargs.get('dist_logit_bias'), teacher.logit_bias)
        torch.testing.assert_close(kwargs['dist_logit_scale'], teacher.logit_scale.exp())

    teacher.register_forward_hook(record_teacher)
    task.loss.register_forward_pre_hook(check_teacher_scalars, with_kwargs=True)
    state = ([], {})
    for start, end in [(0, 2), (2, 3), (3, 5)]:
        batch = {k: v[start:end] for k, v in full.items()}
        result = _train_step_eager(
            task, batch, state, optimizer, scaler=None,
            autocast=contextlib.nullcontext, args=_make_args(accum_freq=3),
        )

    losses, report, count, next_state = result
    assert count == 5
    assert next_state == ([], {})
    assert calls == [(2, False), (1, False), (2, False)]
    assert all(p.grad is None for p in teacher.parameters())
    assert set(report) == {'logit_scale'}
    torch.testing.assert_close(losses, expected)
    torch.testing.assert_close(_grads(student), grads, rtol=1e-9, atol=1e-12)


def test_grad_accum_no_accum_path_unchanged():
    """accum_freq=1 goes through the direct path and produces the same grads as a plain backward."""
    task, model = _tiny_task()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    torch.manual_seed(2)
    batch = {
        'image': torch.randn(MICRO_BS, 3, 32, 32, dtype=torch.float64),
        'text': torch.randint(1, 60, (MICRO_BS, 8)),
    }

    optimizer.zero_grad()
    losses, _ = task.training_forward(batch)
    losses['loss'].backward()
    grads_ref = _grads(model)

    optimizer.zero_grad()
    result = _train_step_eager(
        task, batch, None, optimizer, scaler=None,
        autocast=contextlib.nullcontext, args=_make_args(accum_freq=1),
    )
    assert result is not None
    grads_step = _grads(model)
    for name in grads_ref:
        assert torch.allclose(grads_step[name], grads_ref[name], rtol=1e-9, atol=1e-12), name


@pytest.mark.parametrize('sizes,loss_scale', [
    ((1, 2), 'linear'),
    ((1, 2), 'sqrt'),
    ((1, 2), 'none'),
    ((2, 2), 'linear'),
    ((2, 2), 'sqrt'),
])
def test_naflex_loss_scale_accum_matches_scaled_full_batch(sizes, loss_scale):
    """Issue #1211: every replay in a window differentiates the same window-wide loss, so all replays must share
    one loss scale. Per-microbatch scales make the gradient depend on how the window is split."""
    task, model = _tiny_task()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    reference_batch_size = 3.0
    count = sum(sizes)

    torch.manual_seed(3)
    full = {
        'image': torch.randn(count, 3, 32, 32, dtype=torch.float64),
        'text': torch.randint(1, 60, (count, 8)),
    }
    ratio = count / (len(sizes) * reference_batch_size)
    scale = {'linear': ratio, 'sqrt': ratio ** 0.5, 'none': 1.0}[loss_scale]

    optimizer.zero_grad()
    losses, _ = task.training_forward(full)
    (losses['loss'] * scale).backward()
    grads_ref = _grads(model)

    args = _make_args(accum_freq=len(sizes))
    args.naflex_loss_scale = loss_scale
    loss_scale_fn = make_loss_scale_fn(args, types.SimpleNamespace(naflex_mean_batch_size=reference_batch_size))
    accum_state = ([], {})
    optimizer.zero_grad()
    start = 0
    for size in sizes:
        batch = {k: v[start:start + size] for k, v in full.items()}
        start += size
        result = _train_step_eager(
            task, batch, accum_state, optimizer, scaler=None,
            autocast=contextlib.nullcontext, args=args, loss_scale_fn=loss_scale_fn,
        )
    assert result is not None
    grads_step = _grads(model)
    for name in grads_ref:
        assert torch.allclose(grads_step[name], grads_ref[name], rtol=1e-6, atol=1e-10), name


def _tiny_caption_task(arch, z_loss_weight):
    torch.manual_seed(0)
    vision_cfg = dict(image_size=32, layers=1, width=32, head_width=16, patch_size=16, output_tokens=True)
    text_cfg = dict(context_length=12, vocab_size=64, width=32, heads=2, layers=1, pad_id=63, variable_text=True)
    if arch == 'coca':
        model = CoCa(
            embed_dim=32, vision_cfg=vision_cfg,
            text_cfg=dict(text_cfg, text_arch='modern', pool_type='mean', output_tokens=True),
            multimodal_cfg=dict(text_cfg, text_arch='modern'),
        )
    else:
        model = MaMMUT(
            embed_dim=32, vision_cfg=vision_cfg,
            multimodal_cfg=dict(text_cfg, text_arch='modern' if arch == 'mammut-modern' else 'clip'),
        )
    task = CoCaTask(
        model.double(), caption_loss_weight=0.7, clip_loss_weight=1.3,
        caption_z_loss_weight=z_loss_weight, caption_loss_compute_dtype='model', verbose=False,
    )
    task.train()
    return task, model


def _variable_caption_batches(mixed_masks=False):
    torch.manual_seed(1)
    # Unequal microbatch sizes, padded lengths, and valid-token counts catch averaging each
    # microbatch's caption mean equally instead of weighting by the effective batch's valid tokens.
    lengths = torch.tensor([5, 3, 9, 7, 2])
    valid = torch.arange(9).unsqueeze(0) < lengths.unsqueeze(1)
    full = {
        'image': torch.randn(5, 3, 32, 32, dtype=torch.float64),
        'text': torch.randint(1, 63, (5, 9)).masked_fill(~valid, 63),
    }
    if mixed_masks:
        full['text_valid'] = valid
        full['text'][0, 1] = 63  # a real target equal to pad_id: only the explicit mask can preserve it
    batches = []
    for start, end, seq_len in ((0, 2, 5), (2, 3, 9), (3, 5, 7)):
        batch = {'image': full['image'][start:end], 'text': full['text'][start:end, :seq_len]}
        if mixed_masks and start == 0:
            batch['text_valid'] = valid[start:end, :seq_len]
        batches.append(batch)
    return full, batches


@pytest.mark.parametrize('arch', ['coca', 'mammut', 'mammut-modern'])
@pytest.mark.parametrize('mixed_masks', [False, True])
@pytest.mark.parametrize('z_loss_weight', [0.0, 1e-4])
def test_caption_variable_text_accum_matches_full_batch(arch, mixed_masks, z_loss_weight):
    task, model = _tiny_caption_task(arch, z_loss_weight)
    full, batches = _variable_caption_batches(mixed_masks)
    losses_full, _ = task.training_forward(full)
    losses_full['loss'].backward()
    grads_full = _grads(model)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    optimizer.zero_grad()
    forward_lengths = []
    hook = model.register_forward_pre_hook(
        lambda module, args, kwargs: forward_lengths.append(kwargs['text'].shape[1]), with_kwargs=True,
    )
    accum_state = ([], {})
    try:
        for batch in batches:
            result = _train_step_eager(
                task, batch, accum_state, optimizer, scaler=None,
                autocast=contextlib.nullcontext, args=_make_args(accum_freq=len(batches)),
            )
    finally:
        hook.remove()
    assert result is not None
    losses_accum = result[0]
    for key in ('contrastive_loss', 'caption_loss', 'loss'):
        torch.testing.assert_close(losses_accum[key], losses_full[key], rtol=1e-6, atol=1e-7)
    grads_accum = _grads(model)
    assert grads_accum.keys() == grads_full.keys()
    for name, grad in grads_full.items():
        torch.testing.assert_close(grads_accum[name], grad, rtol=1e-6, atol=1e-8, msg=name)
    # Padding is limited to the loss inputs, preserving the shorter model forwards on cache and replay.
    assert forward_lengths == [5, 9, 7, 5, 9, 7]


@pytest.mark.parametrize('arch', ['coca', 'mammut', 'mammut-modern'])
@pytest.mark.parametrize('z_loss_weight', [0.0, 1e-4])
def test_legacy_caption_variable_text_accum_matches_full_batch(arch, z_loss_weight):
    from open_clip_train.legacy_train import train_one_epoch

    task, model = _tiny_caption_task(arch, z_loss_weight)
    full, batches = _variable_caption_batches()
    losses_full, _ = task.training_forward(full)
    losses_full['loss'].backward()
    grads_full = _grads(model)

    class Loader(list):
        num_batches = len(batches)
        num_samples = len(full['text'])

    data = {'train': types.SimpleNamespace(dataloader=Loader(batches), set_epoch=lambda epoch: None)}
    args = types.SimpleNamespace(
        device='cpu', precision='fp32', distill=False, accum_freq=len(batches), skip_scheduler=True,
        grad_clip_norm=None, rank=0, world_size=1, batch_size=MICRO_BS, log_every_n_steps=1, wandb=False,
        local_loss=False, gather_with_grad=False,
        coca_caption_loss_weight=0.7, coca_contrastive_loss_weight=1.3,
        caption_z_loss_weight=z_loss_weight, caption_loss_compute_dtype='model',
    )
    loss = create_loss_from_args(args, model=model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    optimizer.zero_grad()
    train_one_epoch(model, data, loss, 0, optimizer, None, None, None, args)
    grads_accum = _grads(model)
    assert grads_accum.keys() == grads_full.keys()
    for name, grad in grads_full.items():
        torch.testing.assert_close(grads_accum[name], grad, rtol=1e-6, atol=1e-8, msg=name)
