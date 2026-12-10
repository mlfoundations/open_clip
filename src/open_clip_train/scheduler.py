import math

import torch


def assign_learning_rate(optimizer, new_lr, *, lr_factor=1.0, lr_offset=0.0):
    """Apply the scheduled global LR or the same schedule to a group's tower base LR."""
    for param_group in optimizer.param_groups:
        tower_lr = param_group.get("tower_lr")
        group_lr = new_lr if tower_lr is None else lr_factor * tower_lr + lr_offset
        scaled_lr = group_lr * param_group.get("lr_scale", 1.0)
        lr = param_group["lr"]
        if isinstance(lr, torch.Tensor):
            lr.fill_(scaled_lr)
        else:
            param_group["lr"] = scaled_lr


def get_learning_rate(optimizer):
    # Report the largest actual group LR. For a flat schedule every group has the same LR.
    lrs = [
        pg["lr"].item() if isinstance(pg["lr"], torch.Tensor) else pg["lr"]
        for pg in optimizer.param_groups
    ]
    return max(lrs) if lrs else 0.0


def tensorize_learning_rate(optimizer, device):
    for param_group in optimizer.param_groups:
        lr = param_group["lr"]
        if isinstance(lr, torch.Tensor):
            lr = lr.detach().to(device=device)
        else:
            lr = torch.tensor(float(lr), device=device)
        param_group["lr"] = lr


def _warmup_lr(base_lr, warmup_length, step):
    return base_lr * (step + 1) / warmup_length


def const_lr(optimizer, base_lr, warmup_length, steps):
    def _lr_adjuster(step):
        if step < warmup_length:
            lr = _warmup_lr(base_lr, warmup_length, step)
            factor = (step + 1) / warmup_length
        else:
            lr = base_lr
            factor = 1.0
        assign_learning_rate(optimizer, lr, lr_factor=factor)
        return lr

    return _lr_adjuster


def const_lr_cooldown(optimizer, base_lr, warmup_length, steps, cooldown_steps, cooldown_power=1.0, cooldown_end_lr=0.):
    def _lr_adjuster(step):
        start_cooldown_step = steps - cooldown_steps
        offset = 0.0
        if step < warmup_length:
            lr = _warmup_lr(base_lr, warmup_length, step)
            factor = (step + 1) / warmup_length
        else:
            if step < start_cooldown_step:
                lr = base_lr
                factor = 1.0
            else:
                e = step - start_cooldown_step
                es = steps - start_cooldown_step
                # linear decay if power == 1; polynomial decay otherwise;
                decay = (1 - (e / es)) ** cooldown_power
                lr = decay * (base_lr - cooldown_end_lr) + cooldown_end_lr
                factor = decay
                offset = (1 - decay) * cooldown_end_lr
        assign_learning_rate(optimizer, lr, lr_factor=factor, lr_offset=offset)
        return lr

    return _lr_adjuster


def cosine_lr(optimizer, base_lr, warmup_length, steps):
    def _lr_adjuster(step):
        if step < warmup_length:
            lr = _warmup_lr(base_lr, warmup_length, step)
            factor = (step + 1) / warmup_length
        else:
            e = step - warmup_length
            es = steps - warmup_length
            factor = 0.5 * (1 + math.cos(math.pi * e / es))
            lr = factor * base_lr
        assign_learning_rate(optimizer, lr, lr_factor=factor)
        return lr

    return _lr_adjuster
