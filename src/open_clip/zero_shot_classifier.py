from functools import partial
from itertools import islice
from typing import Callable, Optional, Sequence, Union

import torch

from .tokenizer import Tokenizer


def batched(iterable, n):
    """Batch data into lists of length *n*. The last batch may be shorter.
    NOTE based on more-itertools impl, to be replaced by python 3.12 itertools.batched impl
    """
    it = iter(iterable)
    while True:
        batch = list(islice(it, n))
        if not batch:
            break
        yield batch


def _normalize_class_embeddings(embeddings):
    # Opposing prompts can cancel exactly. Keep their zero vector even in fp16.
    norms = embeddings.norm(dim=-1, keepdim=True)
    return embeddings / norms.masked_fill(norms == 0, 1)


def build_zero_shot_classifier(
        model,
        tokenizer: Tokenizer,
        classnames: Sequence[str],
        templates: Sequence[Union[Callable, str]],
        num_classes_per_batch: Optional[int] = 10,
        device: Union[str, torch.device] = 'cpu',
        use_tqdm: bool = False,
):
    """ Build zero-shot classifier weights by iterating over class names in batches
    Args:
        model: CLIP model instance
        tokenizer: CLIP tokenizer instance
        classnames: A sequence of class (label) names
        templates: A sequence of callables or format() friendly strings to produce templates per class name.
            Strings and callables can be mixed in the same sequence.
        num_classes_per_batch: The number of classes to batch together in each forward, all if None
        device: Device to use.
        use_tqdm: Enable TQDM progress bar.
    """
    assert isinstance(templates, Sequence) and len(templates) > 0
    assert isinstance(classnames, Sequence) and len(classnames) > 0
    num_templates = len(templates)
    num_classes = len(classnames)
    if use_tqdm:
        import tqdm
        num_iter = 1 if num_classes_per_batch is None else ((num_classes - 1) // num_classes_per_batch + 1)
        iter_wrap = partial(tqdm.tqdm, total=num_iter, unit_scale=num_classes_per_batch)
    else:
        iter_wrap = iter

    def _process_batch(batch_classnames):
        num_batch_classes = len(batch_classnames)
        texts = [
            template.format(c) if isinstance(template, str) else template(c)
            for c in batch_classnames
            for template in templates
        ]
        texts = tokenizer(texts).to(device)
        output = model(text=texts)
        if isinstance(output, dict):
            class_embeddings = output['text_features']
        elif isinstance(output, (tuple, list)):
            class_embeddings = output[1]
        else:
            class_embeddings = output
        class_embeddings = class_embeddings.reshape(num_batch_classes, num_templates, -1).mean(dim=1)
        return _normalize_class_embeddings(class_embeddings).T

    with torch.no_grad():
        if num_classes_per_batch:
            batched_embeds = [_process_batch(batch) for batch in iter_wrap(batched(classnames, num_classes_per_batch))]
            zeroshot_weights = torch.cat(batched_embeds, dim=1)
        else:
            zeroshot_weights = _process_batch(classnames)
    return zeroshot_weights


def build_zero_shot_classifier_legacy(
        model,
        tokenizer: Tokenizer,
        classnames: Sequence[str],
        templates: Sequence[Union[Callable, str]],
        device: Union[str, torch.device] = 'cpu',
        use_tqdm: bool = False,
):
    """ Build zero-shot classifier weights by iterating over class names 1 by 1
    Args:
        model: CLIP model instance
        tokenizer: CLIP tokenizer instance
        classnames: A sequence of class (label) names
        templates: A sequence of callables or format() friendly strings to produce templates per class name.
            Strings and callables can be mixed in the same sequence.
        device: Device to use.
        use_tqdm: Enable TQDM progress bar.
    """
    assert isinstance(templates, Sequence) and len(templates) > 0
    assert isinstance(classnames, Sequence) and len(classnames) > 0
    if use_tqdm:
        import tqdm
        iter_wrap = tqdm.tqdm
    else:
        iter_wrap = iter

    with torch.no_grad():
        zeroshot_weights = []
        for classname in iter_wrap(classnames):
            texts = [
                template.format(classname) if isinstance(template, str) else template(classname)
                for template in templates
            ]
            texts = tokenizer(texts).to(device)  # tokenize
            output = model(text=texts)
            if isinstance(output, dict):
                class_embeddings = output['text_features']
            elif isinstance(output, (tuple, list)):
                class_embeddings = output[1]
            else:
                class_embeddings = output
            # forward() returns L2-normalized features; mean then re-normalize
            class_embedding = class_embeddings.mean(dim=0)
            zeroshot_weights.append(_normalize_class_embeddings(class_embedding))
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(device)

    return zeroshot_weights
