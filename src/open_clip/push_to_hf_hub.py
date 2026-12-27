import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Tuple, Union

import torch

try:
    from huggingface_hub import (
        create_repo,
        get_hf_file_metadata,
        hf_hub_download,
        hf_hub_url,
        upload_folder,
        list_repo_files,
    )
    from huggingface_hub.utils import EntryNotFoundError
    _has_hf_hub = True
except ImportError:
    _has_hf_hub = False

try:
    import safetensors.torch
    _has_safetensors = True
except ImportError:
    _has_safetensors = False

from .constants import HF_WEIGHTS_NAME, HF_SAFE_WEIGHTS_NAME, HF_CONFIG_NAME
from .factory import create_model_from_pretrained, get_tokenizer
from .tokenizer import HFTokenizer, SigLipTokenizer, TikTokenTokenizer, Tokenizer


_HF_TOKENIZER_FILE_PATTERNS = (
    'tokenizer.json',
    'tokenizer_config.json',
    'special_tokens_map.json',
    'added_tokens.json',
    'vocab.json',
    'merges.txt',
    'spiece.model',
    'sentencepiece.bpe.model',
)


def _resolve_model_config(model, model_config: Optional[dict]) -> dict:
    if model_config is None:
        model_config = getattr(model, 'model_cfg', None)
    if model_config is None:
        raise ValueError("Pass model_config when exporting a model without model.model_cfg.")
    return model_config


def _get_text_config(model_config: Optional[dict]) -> dict:
    if not model_config:
        return {}
    return model_config.get('text_cfg') or model_config.get('multimodal_cfg') or {}


def _uses_tiktoken(tokenizer, model_config: Optional[dict]) -> bool:
    text_cfg = _get_text_config(model_config)
    return isinstance(tokenizer, TikTokenTokenizer) or text_cfg.get('tokenizer_type') == 'tiktoken'


def _with_tiktoken_assets(model_config: Optional[dict], tokenizer_assets: Optional[dict]) -> Optional[dict]:
    if not model_config or not isinstance(tokenizer_assets, dict):
        return model_config
    model_config = deepcopy(model_config)
    text_cfg = model_config.get('text_cfg') or model_config.get('multimodal_cfg')
    if text_cfg is not None:
        text_cfg.update({
            k: v for k, v in tokenizer_assets.items()
            if k in ('tiktoken_bpe_path', 'tiktoken_config_path') and v
        })
    return model_config


def save_config_for_hf(
        model,
        config_path: Union[str, Path],
        model_config: Optional[dict] = None,
):
    hf_config = {
        'model_cfg': _resolve_model_config(model, model_config),
    }
    visual = getattr(model, 'visual', None)
    if visual is not None:
        preprocess_cfg = {
            'mean': visual.image_mean,
            'std': visual.image_std,
        }
        other_pp = getattr(visual, 'preprocess_cfg', {})
        if 'interpolation' in other_pp:
            preprocess_cfg['interpolation'] = other_pp['interpolation']
        if 'resize_mode' in other_pp:
            preprocess_cfg['resize_mode'] = other_pp['resize_mode']
        hf_config['preprocess_cfg'] = preprocess_cfg

    try:
        config_json = json.dumps(hf_config, indent=2)
    except TypeError as e:
        raise TypeError(
            f"Cannot serialize the Hugging Face config to JSON: {e}. "
            "Pass an explicit JSON-compatible model_config for export."
        ) from e
    Path(config_path).write_text(config_json, encoding='utf-8')


def save_for_hf(
    model,
    tokenizer: Tokenizer,
    model_config: Optional[dict] = None,
    save_directory: Optional[str] = None,
    safe_serialization: Union[bool, str] = 'both',
    skip_weights : bool = False,
):
    """Save weights, tokenizer and config. Defaults to the factory model's resolved architecture."""
    if save_directory is None:
        raise ValueError("save_directory is required")
    model_config = _resolve_model_config(model, model_config)
    config_filename = HF_CONFIG_NAME

    save_directory = Path(save_directory)
    save_directory.mkdir(exist_ok=True, parents=True)

    if not skip_weights:
        tensors = model.state_dict()
        if safe_serialization is True or safe_serialization == "both":
            assert _has_safetensors, "`pip install safetensors` to use .safetensors"
            safetensors.torch.save_file(tensors, save_directory / HF_SAFE_WEIGHTS_NAME)
        if safe_serialization is False or safe_serialization == "both":
            torch.save(tensors, save_directory / HF_WEIGHTS_NAME)

    tokenizer_assets = None
    save_pretrained = getattr(tokenizer, 'save_pretrained', None)
    if callable(save_pretrained):
        tokenizer_assets = save_pretrained(save_directory)

    config_path = save_directory / config_filename
    save_config_for_hf(
        model,
        config_path,
        model_config=_with_tiktoken_assets(model_config, tokenizer_assets),
    )


def push_to_hf_hub(
    model,
    tokenizer: Tokenizer,
    model_config: Optional[dict] = None,
    repo_id: Optional[str] = None,
    commit_message: str = 'Add model',
    token: Optional[str] = None,
    revision: Optional[str] = None,
    private: bool = False,
    create_pr: bool = False,
    model_card: Optional[dict] = None,
    safe_serialization: Union[bool, str] = 'both',
):
    """Push a model to the Hub, using model.model_cfg unless an explicit config is supplied."""
    if repo_id is None:
        raise ValueError("repo_id is required")
    model_config = _resolve_model_config(model, model_config)
    uses_tiktoken = _uses_tiktoken(tokenizer, model_config)
    delete_patterns = _HF_TOKENIZER_FILE_PATTERNS if uses_tiktoken else None
    if not isinstance(tokenizer, (HFTokenizer, SigLipTokenizer)) and not uses_tiktoken:
        # FIXME this makes it awkward to push models with new tokenizers, come up with better soln.
        # default CLIP tokenizers use https://huggingface.co/openai/clip-vit-large-patch14
        tokenizer = HFTokenizer('openai/clip-vit-large-patch14')

    # Create repo if it doesn't exist yet
    repo_url = create_repo(repo_id, token=token, private=private, exist_ok=True)

    # Infer complete repo_id from repo_url
    # Can be different from the input `repo_id` if repo_owner was implicit
    repo_id = repo_url.repo_id

    # Check if repo already exists and determine what needs updating
    repo_exists = False
    repo_files = {}
    try:
        repo_files = set(list_repo_files(repo_id, token=token))
        repo_exists = True
        print('Repo exists', repo_files)
    except Exception as e:
        print('Repo does not exist', e)

    try:
        get_hf_file_metadata(hf_hub_url(repo_id=repo_id, filename="README.md", revision=revision), token=token)
        has_readme = True
    except EntryNotFoundError:
        has_readme = False

    # Dump model and push to Hub
    with TemporaryDirectory() as tmpdir:
        # Save model weights and config.
        save_for_hf(
            model,
            tokenizer=tokenizer,
            model_config=model_config,
            save_directory=tmpdir,
            safe_serialization=safe_serialization,
        )

        # Add readme if it does not exist
        if not has_readme:
            model_card = model_card or {}
            model_name = repo_id.split('/')[-1]
            readme_path = Path(tmpdir) / "README.md"
            readme_text = generate_readme(model_card, model_name)
            readme_path.write_text(readme_text, encoding="utf-8")

        # Upload model and return
        return upload_folder(
            repo_id=repo_id,
            token=token,
            folder_path=tmpdir,
            revision=revision,
            create_pr=create_pr,
            commit_message=commit_message,
            delete_patterns=delete_patterns,
        )


def push_pretrained_to_hf_hub(
    model_name,
    pretrained: str,
    repo_id: str,
    precision: str = 'fp32',
    image_mean: Optional[Tuple[float, ...]] = None,
    image_std: Optional[Tuple[float, ...]] = None,
    image_interpolation: Optional[str] = None,
    image_resize_mode: Optional[str] = None,  # only effective for inference
    commit_message: str = 'Add model',
    token: Optional[str] = None,
    revision: Optional[str] = None,
    private: bool = False,
    create_pr: bool = False,
    model_card: Optional[dict] = None,
    hf_tokenizer_self: bool = False,
    **kwargs,
):
    # Preserve the OpenAI export default on the model itself.
    if pretrained == 'openai':
        kwargs.setdefault('force_quick_gelu', True)
    model = create_model_from_pretrained(
        model_name,
        pretrained=pretrained,
        return_transform=False,
        precision=precision,
        image_mean=image_mean,
        image_std=image_std,
        image_interpolation=image_interpolation,
        image_resize_mode=image_resize_mode,
        **kwargs,
    )
    model_config = model.model_cfg
    tokenizer = get_tokenizer(model_name, model_cfg=model_config, cache_dir=kwargs.get('cache_dir'))
    if hf_tokenizer_self:
        # make hf tokenizer config in the uploaded model point to self instead of original location
        model_config = deepcopy(model_config)
        _get_text_config(model_config)['hf_tokenizer_name'] = repo_id

    push_to_hf_hub(
        model=model,
        tokenizer=tokenizer,
        model_config=model_config,
        repo_id=repo_id,
        commit_message=commit_message,
        token=token,
        revision=revision,
        private=private,
        create_pr=create_pr,
        model_card=model_card,
        safe_serialization='both',
    )


def generate_readme(model_card: dict, model_name: str):
    tags = model_card.pop('tags', ('clip',))
    pipeline_tag = model_card.pop('pipeline_tag', 'zero-shot-image-classification')
    readme_text = "---\n"
    if tags:
        readme_text += "tags:\n"
        for t in tags:
            readme_text += f"- {t}\n"
    readme_text += "library_name: open_clip\n"
    readme_text += f"pipeline_tag: {pipeline_tag}\n"
    readme_text += f"license: {model_card.get('license', 'mit')}\n"
    if 'details' in model_card and 'Dataset' in model_card['details']:
        readme_text += 'datasets:\n'
        readme_text += f"- {model_card['details']['Dataset'].lower()}\n"
    readme_text += "---\n"
    readme_text += f"# Model card for {model_name}\n"
    if 'description' in model_card:
        readme_text += f"\n{model_card['description']}\n"
    if 'details' in model_card:
        readme_text += f"\n## Model Details\n"
        for k, v in model_card['details'].items():
            if isinstance(v, (list, tuple)):
                readme_text += f"- **{k}:**\n"
                for vi in v:
                    readme_text += f"  - {vi}\n"
            elif isinstance(v, dict):
                readme_text += f"- **{k}:**\n"
                for ki, vi in v.items():
                    readme_text += f"  - {ki}: {vi}\n"
            else:
                readme_text += f"- **{k}:** {v}\n"
    if 'usage' in model_card:
        readme_text += f"\n## Model Usage\n"
        readme_text += model_card['usage']
        readme_text += '\n'

    if 'comparison' in model_card:
        readme_text += f"\n## Model Comparison\n"
        readme_text += model_card['comparison']
        readme_text += '\n'

    if 'citation' in model_card:
        readme_text += f"\n## Citation\n"
        if not isinstance(model_card['citation'], (list, tuple)):
            citations = [model_card['citation']]
        else:
            citations = model_card['citation']
        for c in citations:
            readme_text += f"```bibtex\n{c}\n```\n"

    return readme_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push to Hugging Face Hub")
    parser.add_argument(
        "--model", type=str, help="Name of the model to use.",
    )
    parser.add_argument(
        "--pretrained", type=str,
        help="Use a pretrained CLIP model weights with the specified tag or file path.",
    )
    parser.add_argument(
        "--repo-id", type=str,
        help="Destination HF Hub repo-id ie 'organization/model_id'.",
    )
    parser.add_argument(
        "--precision", type=str, default='fp32',
    )
    parser.add_argument(
        '--image-mean', type=float, nargs='+', default=None, metavar='MEAN',
        help='Override default image mean value of dataset')
    parser.add_argument(
        '--image-std', type=float, nargs='+', default=None, metavar='STD',
        help='Override default image std deviation of of dataset')
    parser.add_argument(
        '--image-interpolation',
        default=None, type=str, choices=['bicubic', 'bilinear', 'random'],
        help="image resize interpolation"
    )
    parser.add_argument(
        '--image-resize-mode',
        default=None, type=str, choices=['shortest', 'longest', 'squash'],
        help="image resize mode during inference"
    )
    parser.add_argument(
        "--hf-tokenizer-self",
        default=False,
        action="store_true",
        help="make hf_tokenizer_name point in uploaded config point to itself"
    )
    args = parser.parse_args()

    print(f'Saving model {args.model} with pretrained weights {args.pretrained} to Hugging Face Hub at {args.repo_id}')

    # FIXME add support to pass model_card json / template from file via cmd line

    push_pretrained_to_hf_hub(
        args.model,
        args.pretrained,
        args.repo_id,
        precision=args.precision,
        image_mean=args.image_mean,  # override image mean/std if trained w/ non defaults
        image_std=args.image_std,
        image_interpolation=args.image_interpolation,
        image_resize_mode=args.image_resize_mode,
        hf_tokenizer_self=args.hf_tokenizer_self,
    )

    print(f'{args.model} saved.')
