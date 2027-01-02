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
from open_clip.task import CLIPTask, CoCaTask, DistillCLIPTask, SigLIPTask
from open_clip_train.loss import create_loss_from_args
from open_clip_train.train import _train_step_eager, make_loss_scale_fn
from open_clip_train.utils import pop_accum_scalars

ACCUM_FREQ = 4
MICRO_BS = 2


def _make_args(accum_freq=1):
    return types.SimpleNamespace(
        accum_freq=accum_freq,
        grad_clip_norm=None,
        naflex_loss_scale='none',
        batch_size=MICRO_BS,
    )


def _tiny_task():
    torch.manual_seed(0)
    model = CLIP(
        embed_dim=32,
        vision_cfg=dict(image_size=32, layers=2, width=64, patch_size=16),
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


def test_pop_accum_scalars_zero_grad():
    scale_param = torch.nn.Parameter(torch.tensor(1.5))
    bias_param = torch.nn.Parameter(torch.tensor(-0.5))
    model_out = {
        'image_features': torch.zeros(1),
        'logit_scale': scale_param.exp(),
        'logit_bias': bias_param.clone(),
    }

    # Non-final replay: connected to autograd (for FSDP2 grad dtype uniformity) with exact zero grad.
    scalars = pop_accum_scalars(model_out, is_last_step=False)
    assert set(model_out) == {'image_features'}
    assert set(scalars) == {'logit_scale', 'logit_bias'}
    assert scalars['logit_scale'].requires_grad and scalars['logit_bias'].requires_grad
    torch.testing.assert_close(scalars['logit_scale'], scale_param.exp())
    torch.testing.assert_close(scalars['logit_bias'], bias_param)
    (scalars['logit_scale'] * 3.0 + scalars['logit_bias'] * 5.0).backward()
    assert scale_param.grad is not None and scale_param.grad.item() == 0.0
    assert bias_param.grad is not None and bias_param.grad.item() == 0.0

    # Non-finite upstream gradients (e.g. fp16 GradScaler overflow) must yield finite zeros, not NaN.
    scale_param.grad = None
    bias_param.grad = None
    scalars = pop_accum_scalars(
        {'logit_scale': scale_param.exp(), 'logit_bias': bias_param.clone()},
        is_last_step=False,
    )
    scalars['logit_scale'].backward(torch.tensor(float('inf')))
    scalars['logit_bias'].backward(torch.tensor(float('-inf')))
    assert torch.isfinite(scale_param.grad) and scale_param.grad.item() == 0.0
    assert torch.isfinite(bias_param.grad) and bias_param.grad.item() == 0.0

    # Frozen / non-differentiable scalars stay detached with no grad.
    frozen = torch.nn.Parameter(torch.tensor(1.5), requires_grad=False)
    scalars = pop_accum_scalars({'logit_scale': frozen.exp()}, is_last_step=False)
    assert not scalars['logit_scale'].requires_grad and scalars['logit_scale'].grad_fn is None

    # Inside no_grad(), returned scalars must not require grad.
    with torch.no_grad():
        scalars = pop_accum_scalars({'logit_scale': scale_param.exp()}, is_last_step=False)
        assert not scalars['logit_scale'].requires_grad

    # Final replay: full gradients pass through unmodified.
    scale_param.grad = None
    bias_param.grad = None
    scalars = pop_accum_scalars(
        {'logit_scale': scale_param.exp(), 'logit_bias': bias_param.clone()},
        is_last_step=True,
    )
    (scalars['logit_scale'] * 3.0 + scalars['logit_bias'] * 5.0).backward()
    torch.testing.assert_close(scale_param.grad, 3.0 * scale_param.exp().detach())
    torch.testing.assert_close(bias_param.grad, torch.tensor(5.0))


def test_siglip_grad_accum_matches_full_batch():
    torch.manual_seed(0)
    model = CLIP(
        embed_dim=32,
        vision_cfg=dict(image_size=32, layers=2, width=64, patch_size=16),
        text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=2),
        init_logit_bias=-1.0,
        output_dict=True,
    ).double()
    task = SigLIPTask(model, verbose=False).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    torch.manual_seed(4)
    images = torch.randn(ACCUM_FREQ * MICRO_BS, 3, 32, 32, dtype=torch.float64)
    texts = torch.randint(1, 60, (ACCUM_FREQ * MICRO_BS, 8))

    optimizer.zero_grad()
    losses, _ = task.training_forward({'image': images, 'text': texts})
    losses['loss'].backward()
    grads_full = _grads(model)

    optimizer.zero_grad()
    args = _make_args(accum_freq=ACCUM_FREQ)
    accum_state = ([], {})
    for j in range(ACCUM_FREQ):
        batch = {
            'image': images[j * MICRO_BS:(j + 1) * MICRO_BS],
            'text': texts[j * MICRO_BS:(j + 1) * MICRO_BS],
        }
        result = _train_step_eager(
            task, batch, accum_state, optimizer, scaler=None,
            autocast=contextlib.nullcontext, args=args,
        )
        if result is not None:
            accum_state = result[-1]
    assert result is not None
    grads_accum = _grads(model)
    assert 'logit_scale' in grads_accum and 'logit_bias' in grads_accum
    assert grads_accum.keys() == grads_full.keys()
    for name, grad in grads_full.items():
        torch.testing.assert_close(grads_accum[name], grad, rtol=1e-9, atol=1e-12, msg=name)


def _fsdp2_accum_check(task, images, texts, accum_freq=2, use_scaler=False):
    """Compare FSDP2 accum_freq>1 grads against full-batch accum_freq=1 and run optimizer steps."""
    # 1) Gradient equivalence with lr=0 (no parameter updates).
    opt_zero = torch.optim.SGD(task.trainable_module.parameters(), lr=0.0)
    full_batch = {'image': images, 'text': texts}
    _train_step_eager(
        task, full_batch, None, opt_zero, scaler=None,
        autocast=contextlib.nullcontext, args=_make_args(accum_freq=1),
    )
    grads_full = _grads(task.trainable_module)

    accum_state = ([], {})
    micro_bs = images.shape[0] // accum_freq
    for j in range(accum_freq):
        batch = {
            'image': images[j * micro_bs:(j + 1) * micro_bs],
            'text': texts[j * micro_bs:(j + 1) * micro_bs],
        }
        result = _train_step_eager(
            task, batch, accum_state, opt_zero, scaler=None,
            autocast=contextlib.nullcontext, args=_make_args(accum_freq=accum_freq),
        )
        if result is not None:
            accum_state = result[-1]
    assert result is not None
    grads_accum = _grads(task.trainable_module)
    assert grads_accum.keys() == grads_full.keys()
    for name, grad in grads_full.items():
        actual = grads_accum[name].to_local() if hasattr(grads_accum[name], 'to_local') else grads_accum[name]
        expected = grad.to_local() if hasattr(grad, 'to_local') else grad
        assert torch.isfinite(actual).all(), f'{name}: non-finite accumulated grad'
        if name in ('logit_scale', 'logit_bias'):
            if actual.numel() > 0:
                assert actual.abs().max() > 0, f'{name}: expected non-zero gradient'
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2, msg=name)
        else:
            # Low-precision (bf16/fp16) matmul/SDPA rounding across microbatches differs slightly from
            # full-batch kernels, so check tensor-wide relative L2 error (<5%).
            assert (actual - expected).norm() <= 5e-2 * expected.norm() + 1e-4, f'{name}: grad mismatch'

    # 2) Two real optimizer steps (including GradScaler for fp16).
    optimizer = torch.optim.SGD(task.trainable_module.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda') if use_scaler else None
    accum_state = ([], {})
    for _ in range(2):
        for j in range(accum_freq):
            batch = {
                'image': images[j * micro_bs:(j + 1) * micro_bs],
                'text': texts[j * micro_bs:(j + 1) * micro_bs],
            }
            result = _train_step_eager(
                task, batch, accum_state, optimizer, scaler=scaler,
                autocast=contextlib.nullcontext, args=_make_args(accum_freq=accum_freq),
            )
            if result is not None:
                accum_state = result[-1]
        assert result is not None
    for name, param in task.trainable_module.named_parameters():
        local = param.to_local() if hasattr(param, 'to_local') else param
        assert torch.isfinite(local).all(), f'{name}: non-finite param after FSDP2 accum steps'


def test_fsdp2_mixed_precision_grad_accum_cpu(tmp_path):
    """FSDP2 mixed-precision accum_freq>1 must not fail reduce-scatter with mixed grad dtypes."""
    cfsdp = pytest.importorskip('torch.distributed._composable.fsdp')
    device_mesh = pytest.importorskip('torch.distributed.device_mesh')
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip('gloo distributed backend unavailable')
    if torch.distributed.is_initialized():
        pytest.skip('process group already initialized')

    store = torch.distributed.FileStore(str(tmp_path / 'fsdp2_cpu_store'), 1)
    torch.distributed.init_process_group('gloo', store=store, rank=0, world_size=1)
    try:
        mesh = device_mesh.init_device_mesh('cpu', (1,))
        torch.manual_seed(0)
        model = CLIP(
            embed_dim=32,
            vision_cfg=dict(image_size=32, layers=1, width=64, patch_size=16),
            text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
            init_logit_bias=-1.0,
            output_dict=True,
        )
        task = SigLIPTask(model, rank=0, world_size=1, verbose=False).train()
        task.prepare_fsdp(
            mesh=mesh,
            mp_policy=cfsdp.MixedPrecisionPolicy(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
            ),
        )
        torch.manual_seed(1)
        images = torch.randn(4, 3, 32, 32)
        texts = torch.randint(1, 60, (4, 8))
        _fsdp2_accum_check(task, images, texts, accum_freq=2, use_scaler=False)
    finally:
        torch.distributed.destroy_process_group()


def _fsdp2_cuda_accum_worker(rank, world_size, store_path, param_dtype, use_scaler):
    from torch.distributed._composable.fsdp import MixedPrecisionPolicy

    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    store = torch.distributed.FileStore(store_path, world_size)
    torch.distributed.init_process_group(
        'nccl', store=store, rank=rank, world_size=world_size, device_id=device,
    )
    try:
        torch.manual_seed(0)
        model = CLIP(
            embed_dim=32,
            vision_cfg=dict(image_size=32, layers=1, width=64, patch_size=16),
            text_cfg=dict(context_length=8, vocab_size=64, width=32, heads=2, layers=1),
            init_logit_bias=-1.0,
            output_dict=True,
        ).to(device)
        task = SigLIPTask(model, rank=rank, world_size=world_size, verbose=False).train()
        task.prepare_fsdp(
            mp_policy=MixedPrecisionPolicy(
                param_dtype=param_dtype,
                reduce_dtype=torch.float32,
            ),
        )
        torch.manual_seed(10 + rank)
        images = torch.randn(4, 3, 32, 32, device=device)
        texts = torch.randint(1, 60, (4, 8), device=device)
        _fsdp2_accum_check(task, images, texts, accum_freq=2, use_scaler=use_scaler)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or not torch.distributed.is_available()
    or not torch.distributed.is_nccl_available(),
    reason='requires >= 2 CUDA GPUs with NCCL',
)
@pytest.mark.parametrize(
    'param_dtype,use_scaler',
    [(torch.bfloat16, False), (torch.float16, True)],
    ids=['bf16', 'fp16_scaler'],
)
def test_fsdp2_mixed_precision_grad_accum_cuda(tmp_path, param_dtype, use_scaler):
    pytest.importorskip('torch.distributed._composable.fsdp')
    torch.multiprocessing.spawn(
        _fsdp2_cuda_accum_worker,
        args=(2, str(tmp_path / 'fsdp2_nccl_store'), param_dtype, use_scaler),
        nprocs=2,
        join=True,
    )
