"""CPU equivalence, bounded representation, corruption and exact-resume checks."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_v51 as train
from slll.token_dataset import MMapTokenDataset, file_identity, pack_jsonl


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps({'input_ids': row}) + '\n' for row in rows), encoding='utf-8')


def test_sharded_pack_matches_legacy_validation_truncation_and_row_order(tmp_path):
    rows = [[2, 4, 3, 0, 0], [2, 3], [2, 5, 6, 7, 8, 9, 3], [2, 6, 3]]
    a, b = tmp_path / 'a.jsonl', tmp_path / 'b.jsonl'
    write_rows(a, rows[:2]); write_rows(b, rows[2:])
    write_rows(tmp_path / 'en_train.jsonl', rows)
    descriptor = tmp_path / 'mmap/en_train.mmap.json'
    manifest = pack_jsonl([a, b], descriptor, 12, buffer_rows=1)
    dataset = MMapTokenDataset(descriptor, max_length=4, vocab=12)
    try:
        assert isinstance(dataset._tokens, np.memmap) and not dataset._tokens.flags.writeable
        assert isinstance(dataset._offsets, np.memmap) and not dataset._offsets.flags.writeable
        assert dataset[:] == train.load('english', 'train', tmp_path, max_length=4, vocab=12)
        assert dataset[-1] == [2, 6, 3] and dataset[::2] == [dataset[0], dataset[2]]
        assert manifest['canonicalization']['trailing_pad_tokens_removed'] == 2
        assert manifest['max_stored_length'] == 7  # Runtime truncates; the pack retains full content.
        assert [s['path'] for s in manifest['sources']] == [str(a), str(b)]
        assert dataset.data_fingerprint['path'] == str(descriptor)
        with pytest.raises(IndexError):
            dataset[len(dataset)]
    finally:
        dataset.close()
    with pytest.raises(FileExistsError):
        pack_jsonl([a, b], descriptor, 12)


def test_identical_epoch_batches_tails_independent_seeds_and_resume(tmp_path):
    rows = [[2, 4 + i, 3] for i in range(7)]
    path = tmp_path / 'en_train.jsonl'
    write_rows(path, rows)
    descriptor = tmp_path / 'mmap/en_train.mmap.json'
    pack_jsonl([path], descriptor, 20)
    dataset = train.load('english', 'train', tmp_path, vocab=20, data_format='mmap')
    try:
        assert {k: dataset.data_fingerprint[k] for k in ('path', 'bytes', 'sha256')} == train.fingerprint(path)
        for seed in (42, 1051):
            expected = [train.get(rows, step, 3, seed) for step in range(9)]
            sampler = train.EpochBatchSampler(dataset, 3, seed)
            assert [sampler.get(step) for step in range(9)] == expected
            resumed = train.EpochBatchSampler(dataset, 3, seed)
            assert [resumed.get(step) for step in range(4, 9)] == expected[4:]
            assert list(map(len, expected[:3])) == [3, 3, 1]
        assert train.get(rows, 0, 3, 42) != train.get(rows, 0, 3, 1051)
    finally:
        dataset.close()


@pytest.mark.parametrize('row', [[2, 1, 3], [2, 4, 0, 5, 3], [2, True, 3], [2, 12, 3], [4, 5, 3]])
def test_invalid_rows_never_get_a_completion_manifest(tmp_path, row):
    source, descriptor = tmp_path / 'source.jsonl', tmp_path / 'bad.mmap.json'
    write_rows(source, [row])
    with pytest.raises(ValueError):
        pack_jsonl([source], descriptor, 12)
    assert not descriptor.exists()


def test_component_hash_and_offset_structure_are_both_enforced(tmp_path):
    source, descriptor = tmp_path / 'source.jsonl', tmp_path / 'a.mmap.json'
    write_rows(source, [[2, 4, 3], [2, 5, 6, 3]])
    manifest = pack_jsonl([source], descriptor, 12)
    offset_path = descriptor.parent / manifest['offsets']['file']
    offset_path.write_bytes(np.asarray([0, 6, 7], dtype='<u8').tobytes())
    with pytest.raises(ValueError, match='offsets SHA256'):
        MMapTokenDataset(descriptor, vocab=12)
    manifest['offsets']['sha256'] = file_identity(offset_path)['sha256']
    descriptor.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='offsets'):
        MMapTokenDataset(descriptor, vocab=12)


@pytest.fixture
def corpus(tmp_path):
    data = tmp_path / 'data'
    for lang in ('en', 'de'):
        for split in ('train', 'valid'):
            path = data / f'{lang}_{split}.jsonl'
            write_rows(path, [[2, 4, 3], [2, 5, 6, 7, 3], [2, 8, 9, 3]])
            pack_jsonl([path], data / 'mmap' / f'{lang}_{split}.mmap.json', 12)
    return data


def options(data, out, storage='mmap', *extra):
    return train.parser().parse_args(['--out', str(out), '--data-dir', str(data), '--data-format', storage,
        '--task', 'en_de', '--encoder-position', 'sinusoidal', '--device', 'cpu', '--precision', 'fp32',
        '--steps', '4', '--bs', '2', '--d', '8', '--heads', '2', '--enc-layers', '1',
        '--shared-layers', '1', '--private-layers', '1', '--decoder-layers', '1',
        '--english-vocab', '12', '--german-vocab', '12', '--dropout', '.2',
        '--save-every', '2', '--log-every', '1', '--eval-limit', '3', *extra])


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_nested_equal(x, y)
    else:
        assert a == b


def test_full_training_matches_jsonl_and_mmap_exact_resume(corpus, tmp_path):
    legacy, full, resumed = [tmp_path / name for name in ('jsonl', 'mmap_full', 'mmap_resumed')]
    train.run(options(corpus, legacy, 'jsonl'))
    train.run(options(corpus, full))
    train.run(options(corpus, resumed, 'mmap', '--stop-after', '2'))
    before = file_identity(resumed / 'last.pt')['sha256']
    with pytest.raises(ValueError, match='manifest'):
        train.run(options(corpus, resumed, 'jsonl', '--resume'))
    assert file_identity(resumed / 'last.pt')['sha256'] == before
    train.run(options(corpus, resumed, 'mmap', '--resume'))
    payloads = [torch.load(p / 'final.pt', map_location='cpu', weights_only=False) for p in (legacy, full, resumed)]
    for key in ('model', 'model_config', 'optimizer', 'scheduler', 'rng', 'step'):
        assert_nested_equal(payloads[0][key], payloads[1][key])
        assert_nested_equal(payloads[1][key], payloads[2][key])
    assert_nested_equal(payloads[1]['extra'], payloads[2]['extra'])
    assert payloads[0]['extra']['content_tokens'] == payloads[1]['extra']['content_tokens']
    assert payloads[1]['extra']['training_state']['contract']['run_config']['data_format'] == 'mmap'


def test_resume_rejects_changed_valid_component_even_with_updated_descriptor(corpus, tmp_path):
    out = tmp_path / 'paused'
    train.run(options(corpus, out, 'mmap', '--stop-after', '2'))
    before = file_identity(out / 'last.pt')['sha256']
    descriptor = corpus / 'mmap/en_train.mmap.json'
    manifest = json.loads(descriptor.read_text(encoding='utf-8'))
    tokens = descriptor.parent / manifest['tokens']['file']
    with tokens.open('r+b') as stream:
        stream.seek(4)  # First content ID: valid substitution, unchanged size and maxima.
        stream.write(np.asarray([5], dtype='<u4').tobytes())
    manifest['tokens']['sha256'] = file_identity(tokens)['sha256']
    descriptor.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='manifest'):
        train.run(options(corpus, out, 'mmap', '--resume'))
    assert file_identity(out / 'last.pt')['sha256'] == before


def test_packing_cli_and_explicit_mmap_directory(tmp_path):
    source = tmp_path / 'en_train.jsonl'
    write_rows(source, [[2, 4, 3]])
    descriptor = tmp_path / 'elsewhere/en_train.mmap.json'
    command = [sys.executable, '-B', str(Path(train.R) / 'scripts/pack_token_dataset.py'),
               '--inputs', str(source), '--out', str(descriptor), '--vocab-size', '12']
    completed = subprocess.run(command, text=True, capture_output=True, check=True)
    assert json.loads(completed.stdout)['rows'] == 1
    assert train.data_path('english', 'train', tmp_path, 'mmap', descriptor.parent) == descriptor
    dataset = train.load('english', 'train', tmp_path, vocab=12, data_format='mmap', mmap_dir=descriptor.parent)
    try:
        assert dataset[0] == [2, 4, 3]
    finally:
        dataset.close()
