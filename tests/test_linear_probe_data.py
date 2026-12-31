import pytest
from PIL import Image

from scripts.linear_probe_data import make_source, sample_values


def test_webdataset_cls_ids_take_priority_over_numeric_class_names(tmp_path, monkeypatch):
    import webdataset as wds

    monkeypatch.chdir(tmp_path)
    with wds.TarWriter('samples.tar') as writer:
        for index in range(3):
            writer.write({'__key__': str(index), 'png': Image.new('RGB', (2, 2)), 'cls': index})

    config = {
        'type': 'webdataset',
        'task': 'single-label',
        'classnames': ['1', '2', '3'],
        'splits': {'train': 'samples.tar'},
    }
    source = make_source(config, 'train')
    assert [row['target'] for row in source] == [0, 1, 2]


def test_webdataset_cls_id_is_range_checked_before_name_lookup():
    spec = {'type': 'webdataset', 'target_key': 'cls'}
    with pytest.raises(ValueError, match='Class ID 3 outside'):
        sample_values({'jpg': b'', 'cls': b'3'}, spec, ['1', '2', '3'], 'single-label', 'x')


def test_webdataset_cls_still_accepts_named_classes():
    spec = {'type': 'webdataset', 'target_key': 'cls'}
    row = {'png': b'', 'cls': b'dog'}
    assert sample_values(row, spec, ['cat', 'dog'], 'single-label', 'x')[1] == 1


def test_csv_label_can_still_be_a_numeric_class_name():
    spec = {'type': 'csv', 'target_key': 'label'}
    row = {'image': 'x.png', 'label': '1'}
    assert sample_values(row, spec, ['1', '2', '3'], 'single-label', 'x')[1] == 0
