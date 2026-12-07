import os
import pytest
import util_test
import collections
import tarfile
import io
from PIL import Image

import torch
from torchvision import transforms

from open_clip.tokenizer import SimpleTokenizer
from open_clip_train.data import get_wds_dataset
from open_clip.model_traits import CLIP_TRAITS
from open_clip_train.params import parse_args
from open_clip_train.main import random_seed

TRAIN_NUM_SAMPLES = 10_000
RTOL = 0.2

# NOTE: we use two test tar files, which are created on the fly and saved to data/input.
# 000.tar has 10 samples, and the captions are 000_0, 000_1, ..., 000_9
# 001.tar has 5 samples, and the captions are 001_0, 001_1, ..., 001_4
def build_inputs(test_name):
    base_input_dir, _ = util_test.get_data_dirs()
    input_dir = os.path.join(base_input_dir, test_name)
    os.makedirs(input_dir, exist_ok=True)
    
    def save_tar(idx, num_samples):
        filename = os.path.join(input_dir, f'test_data_{idx:03d}.tar')
        tar = tarfile.open(filename, 'w')
        
        for sample_idx in range(num_samples):
            # Image
            image = Image.new('RGB', (32, 32))
            info = tarfile.TarInfo(f'{sample_idx}.png')
            bio = io.BytesIO()
            image.save(bio, format='png')
            size = bio.tell()
            bio.seek(0)
            info.size = size
            tar.addfile(info, bio)
            
            # Caption
            info = tarfile.TarInfo(f'{sample_idx}.txt')
            bio = io.BytesIO()
            bio.write(f'{idx:03d}_{sample_idx}'.encode('utf-8'))
            size = bio.tell()
            bio.seek(0)
            info.size = size
            tar.addfile(info, bio)
        
        tar.close()          

    save_tar(0, 10)
    save_tar(1, 5)

    return input_dir


def build_params(input_shards, seed=0):
    args = parse_args([])
    args.train_data = input_shards
    args.train_num_samples = TRAIN_NUM_SAMPLES
    args.dataset_resampled = True
    args.seed = seed
    args.workers = 0
    args.world_size = 1
    args.batch_size = 1
    random_seed(seed)

    preprocess_img = transforms.ToTensor()
    tokenizer = lambda x: [x.strip()]

    return args, preprocess_img, tokenizer


def get_dataloader(input_shards):
    args, preprocess_img, tokenizer = build_params(input_shards)
    dataset = get_wds_dataset(args, preprocess_img, is_train=True, tokenizer=tokenizer, model_traits=CLIP_TRAITS)
    dataloader = dataset.dataloader
    return dataloader


def test_single_source():
    """Test webdataset with a single tar file."""
    input_dir = build_inputs('single_source')    
    input_shards = os.path.join(input_dir, 'test_data_000.tar')
    dataloader = get_dataloader(input_shards)
    
    counts = collections.defaultdict(int)
    for sample in dataloader:
        txts = sample["text"]
        for txt in txts:
            counts[txt] += 1
    
    for key, count in counts.items():
        assert count == pytest.approx(TRAIN_NUM_SAMPLES / 10, RTOL)


def test_two_sources():
    """Test webdataset with a single two tar files."""
    input_dir = build_inputs('two_sources')
    input_shards = os.path.join(input_dir, 'test_data_{000..001}.tar')
    dataloader = get_dataloader(input_shards)

    counts = collections.defaultdict(int)
    for sample in dataloader:
        txts = sample["text"]
        for txt in txts:
            counts[txt] += 1
    
    for key, count in counts.items():
        assert count == pytest.approx(TRAIN_NUM_SAMPLES / 15, RTOL), f'{key}, {count}'


def test_two_sources_same_weights():
    """Test webdataset with a two tar files, using --train-data-weights=1::1."""
    input_dir = build_inputs('two_sources_same_weights')
    input_shards = f"{os.path.join(input_dir, 'test_data_000.tar')}::{os.path.join(input_dir, 'test_data_001.tar')}"
    args, preprocess_img, tokenizer = build_params(input_shards)
    args.train_data_upsampling_factors = '1::1'
    dataset = get_wds_dataset(args, preprocess_img, is_train=True, tokenizer=tokenizer, model_traits=CLIP_TRAITS)
    dataloader = dataset.dataloader

    counts = collections.defaultdict(int)
    for sample in dataloader:
        txts = sample["text"]
        for txt in txts:
            counts[txt] += 1
    
    for key, count in counts.items():
        assert count == pytest.approx(TRAIN_NUM_SAMPLES / 15, RTOL), f'{key}, {count}'

def test_two_sources_with_upsampling():
    """Test webdataset with a two tar files with upsampling."""
    input_dir = build_inputs('two_sources_with_upsampling')
    input_shards = f"{os.path.join(input_dir, 'test_data_000.tar')}::{os.path.join(input_dir, 'test_data_001.tar')}"
    args, preprocess_img, tokenizer = build_params(input_shards)
    args.train_data_upsampling_factors = '1::2'
    dataset = get_wds_dataset(args, preprocess_img, is_train=True, tokenizer=tokenizer, model_traits=CLIP_TRAITS)
    dataloader = dataset.dataloader

    counts = collections.defaultdict(int)
    for sample in dataloader:
        txts = sample["text"]
        for txt in txts:
            counts[txt] += 1
    
    for key, count in counts.items():
        if key.startswith('000'):
            assert count == pytest.approx(TRAIN_NUM_SAMPLES / 20, RTOL), f'{key}, {count}'
        else:
            assert count == pytest.approx(TRAIN_NUM_SAMPLES / 10, RTOL), f'{key}, {count}'


def test_wds_variable_text_pads_to_batch_max():
    input_dir = build_inputs('variable_text')
    input_shards = os.path.join(input_dir, 'test_data_000.tar')
    args, preprocess_img, _ = build_params(input_shards)
    args.train_num_samples = 2
    args.dataset_resampled = False
    args.workers = 1
    args.batch_size = 2
    args.variable_text = True

    dataset = get_wds_dataset(
        args, preprocess_img, is_train=True, tokenizer=util_test.VariableTokenizer(), model_traits=CLIP_TRAITS)
    batch = next(iter(dataset.dataloader))

    assert batch["image"].shape[0] == 2
    assert batch["text"].shape[0] == 2
    # text_valid is always emitted; tasks select the batch keys they consume. Padding is exactly the batch-max
    # real length, right-padded with pad_token_id.
    valid = batch["text"] != util_test.VariableTokenizer.pad_token_id
    assert torch.equal(batch["text_valid"], valid)
    lengths = valid.sum(dim=1)
    assert batch["text"].shape[1] == int(lengths.max())  # padded to batch max (no text_pad_multiple)
    seq_len = batch["text"].shape[1]
    prefix = torch.arange(seq_len)[None, :] < lengths[:, None]
    assert torch.equal(valid, prefix)  # right-padded: valid tokens form a contiguous prefix


def test_wds_variable_text_pad_multiple_rounds_seq_len():
    input_dir = build_inputs('variable_text')
    input_shards = os.path.join(input_dir, 'test_data_000.tar')
    args, preprocess_img, _ = build_params(input_shards)
    args.train_num_samples = 2
    args.dataset_resampled = False
    args.workers = 1
    args.batch_size = 2
    args.variable_text = True
    args.text_pad_multiple = 8

    dataset = get_wds_dataset(
        args, preprocess_img, is_train=True, tokenizer=util_test.VariableTokenizer(), model_traits=CLIP_TRAITS)
    batch = next(iter(dataset.dataloader))
    assert batch["text"].shape[1] % 8 == 0  # --text-pad-multiple rounds the batch sequence length


def test_wds_fixed_text_attention_mask_does_not_add_none_key():
    input_dir = build_inputs('fixed_text_attention_mask')
    input_shards = os.path.join(input_dir, 'test_data_000.tar')
    args, preprocess_img, _ = build_params(input_shards)
    args.train_num_samples = 2
    args.dataset_resampled = False
    args.workers = 0
    args.batch_size = 2
    args.text_attention_mask = True

    dataset = get_wds_dataset(args, preprocess_img, is_train=True, tokenizer=SimpleTokenizer(), model_traits=CLIP_TRAITS)
    batch = next(iter(dataset.dataloader))

    assert set(batch) == {"image", "text", "text_valid"}
    assert batch["image"].shape[0] == 2
    assert batch["text"].shape == batch["text_valid"].shape
    assert batch["text_valid"].dtype == torch.bool


def test_wds_variable_text_length_bucketing_standard_vit():
    """Standard ViT (non-NaFlex) image tower + variable text + --length-bucketing: the bucketed pipeline
    (tokenize -> reorder by caption length -> image transform -> batch) runs and yields well-formed batches."""
    import itertools

    input_dir = build_inputs('variable_text')
    input_shards = os.path.join(input_dir, 'test_data_000.tar')
    args, preprocess_img, _ = build_params(input_shards)
    args.train_num_samples = 10
    args.dataset_resampled = False
    args.workers = 0
    args.batch_size = 2
    args.variable_text = True
    args.length_bucketing = True
    args.bucket_pool = 8
    args.bucket_chunk = 2

    # Length varies with the caption's trailing digit so the length-sort actually reorders samples.
    tokenizer = util_test.VariableTokenizer(length_fn=lambda text: int(text[-1]) + 2)
    dataset = get_wds_dataset(args, preprocess_img, is_train=True, tokenizer=tokenizer, model_traits=CLIP_TRAITS)
    batches = list(itertools.islice(iter(dataset.dataloader), 3))
    assert batches, "bucketed standard-ViT pipeline produced no batches"
    for batch in batches:
        assert batch["image"].shape[0] == batch["text"].shape[0]
        valid = batch["text"] != util_test.VariableTokenizer.pad_token_id
        assert torch.equal(batch["text_valid"], valid)
        seq_len = batch["text"].shape[1]
        prefix = torch.arange(seq_len)[None, :] < valid.sum(dim=1)[:, None]
        assert torch.equal(valid, prefix)  # right-padded


def _non_resampled_train_loader(test_name, *, batch_size, train_num_samples):
    input_dir = build_inputs(test_name)
    input_shards = os.path.join(input_dir, 'test_data_001.tar')  # 5 samples
    args, preprocess_img, tokenizer = build_params(input_shards)
    args.dataset_resampled = False
    args.batch_size = batch_size
    args.train_num_samples = train_num_samples
    dataset = get_wds_dataset(args, preprocess_img, is_train=True, tokenizer=tokenizer, model_traits=CLIP_TRAITS)
    return dataset.dataloader


def test_wds_non_resampled_restarts_pass_to_fill_epoch():
    """A non-resampled worker restarts its shard pass until it has produced its per-epoch batch quota."""
    # 5 samples -> 2 full batches of 2 per pass; the epoch owes 5 batches, so the pipeline is restarted twice.
    dataloader = _non_resampled_train_loader('restart_pass', batch_size=2, train_num_samples=10)
    assert dataloader.num_batches == 5
    batches = list(dataloader)
    assert len(batches) == 5
    assert all(len(batch["text"]) == 2 for batch in batches)


def test_wds_worker_with_less_than_one_batch_raises_instead_of_hanging():
    """A worker whose shards cannot fill a single batch must fail fast rather than restart its pass forever."""
    import threading

    # 5 samples < batch size 8: every pass drops the partial batch and yields nothing.
    dataloader = _non_resampled_train_loader('empty_pass', batch_size=8, train_num_samples=5)
    assert dataloader.num_batches == 1

    result = {}

    def consume():
        try:
            result["batches"] = len(list(dataloader))
        except Exception as e:  # surfaced to the main thread below
            result["error"] = e

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    thread.join(timeout=60)
    assert not thread.is_alive(), "train loader hung on a worker that cannot produce a full batch"
    assert isinstance(result.get("error"), RuntimeError), result
    assert "produced no batches" in str(result["error"])
