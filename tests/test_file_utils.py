import fsspec
import pytest
import torch

from open_clip_train.file_utils import pt_load, remote_sync


def test_remote_sync_fsspec_replaces_same_size_checkpoint(tmp_path):
    src = tmp_path / 'local'
    src.mkdir()
    dst = (tmp_path / 'remote').as_posix()
    checkpoint = src / 'epoch_1.pt'
    torch.save({'step': torch.tensor(1)}, checkpoint)
    assert remote_sync(src.as_posix(), dst, 'fsspec')
    size = checkpoint.stat().st_size

    torch.save({'step': torch.tensor(2)}, checkpoint)
    assert checkpoint.stat().st_size == size
    assert remote_sync(src.as_posix(), dst, 'fsspec')
    assert pt_load(dst + '/epoch_1.pt')['step'].item() == 2


@pytest.mark.parametrize('suffix', [b'', b'2', b'12'])
def test_remote_sync_fsspec_updates_after_shared_prefix(tmp_path, suffix):
    src = fsspec.get_mapper((tmp_path / 'local').as_posix())
    dst = fsspec.get_mapper((tmp_path / 'remote').as_posix())
    prefix = b'x' * (1024 * 1024)
    src['nested/data'] = prefix + suffix
    dst['nested/data'] = prefix + b'1'
    assert remote_sync(src.root, dst.root, 'fsspec')
    assert dst['nested/data'] == prefix + suffix


def test_remote_sync_fsspec_skips_identical_files_and_latest(tmp_path, monkeypatch):
    src = fsspec.get_mapper(tmp_path.as_posix())
    remote = 'memory://' + tmp_path.name
    dst = fsspec.get_mapper(remote)
    src['results.jsonl'] = dst['results.jsonl'] = b'{"accuracy": 0.5}\n'
    src['checkpoints/epoch_latest.pt'] = b'latest'

    def unexpected_write(*args, **kwargs):
        raise AssertionError('unexpected remote write')

    monkeypatch.setattr(dst.fs, 'pipe_file', unexpected_write)
    try:
        assert remote_sync(tmp_path.as_posix(), remote, 'fsspec')
        assert list(dst) == ['results.jsonl']
    finally:
        dst.clear()
