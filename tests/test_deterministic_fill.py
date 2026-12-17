"""CPU regressions for explicit allocation-fill policy and exact continuation."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_v51 as train


@pytest.fixture(autouse=True)
def restore_process_settings():
    threads = torch.get_num_threads()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
    torch.utils.deterministic.fill_uninitialized_memory = fill
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@pytest.fixture
def data(tmp_path):
    path = tmp_path / 'data'
    path.mkdir()
    rows = [[2, 3], [2, 4, 3], [2, 5, 6, 7, 3]]
    for lang in ('en', 'de'):
        for split in ('train', 'valid'):
            (path / f'{lang}_{split}.jsonl').write_text(
                ''.join(json.dumps({'input_ids': row}) + '\n' for row in rows), encoding='utf-8')
    return path


def options(data, out, *extra):
    return train.parser().parse_args([
        '--out', str(out), '--data-dir', str(data), '--device', 'cpu', '--precision', 'fp32',
        '--task', 'en_de', '--encoder-position', 'sinusoidal', '--steps', '4', '--bs', '2',
        '--d', '8', '--heads', '2', '--enc-layers', '1', '--shared-layers', '1',
        '--private-layers', '1', '--decoder-layers', '1', '--english-vocab', '12',
        '--german-vocab', '12', '--dropout', '0.1', '--save-every', '2', '--log-every', '2',
        '--eval-limit', '3', *extra])


def exact(a, b):
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            exact(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            exact(x, y)
    else:
        assert a == b


def test_fill_defaults_on_and_both_cli_switches_are_explicit():
    assert train.parser().parse_args(['--out', 'unused']).fill_uninitialized_memory is True
    assert train.parser().parse_args(['--out', 'unused', '--fill-uninitialized-memory']).fill_uninitialized_memory is True
    assert train.parser().parse_args(['--out', 'unused', '--no-fill-uninitialized-memory']).fill_uninitialized_memory is False


@pytest.mark.parametrize('flag', [True, False])
def test_same_fill_exact_resume_and_active_deterministic_policy(data, tmp_path, monkeypatch, flag):
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    switches = [] if flag else ['--no-fill-uninitialized-memory']
    original_model = train.V51
    observations = []
    def observed_model(*args, **kwargs):
        observations.append((torch.are_deterministic_algorithms_enabled(),
                             torch.utils.deterministic.fill_uninitialized_memory))
        return original_model(*args, **kwargs)
    monkeypatch.setattr(train, 'V51', observed_model)
    torch.utils.deterministic.fill_uninitialized_memory = not flag
    train.run(options(data, full, *switches))
    assert torch.utils.deterministic.fill_uninitialized_memory is (not flag)
    train.run(options(data, resumed, *switches, '--stop-after', '2'))
    train.run(options(data, resumed, *switches, '--resume'))
    assert observations == [(True, flag)] * 3
    assert torch.utils.deterministic.fill_uninitialized_memory is (not flag)
    left = torch.load(full / 'final.pt', map_location='cpu', weights_only=False)
    right = torch.load(resumed / 'final.pt', map_location='cpu', weights_only=False)
    exact(left, right)  # Includes Python/NumPy/Torch RNG, all optimizer state and validation.
    manifest = json.loads((resumed / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['contract']['run_config']['fill_uninitialized_memory'] is flag
    assert right['extra']['config']['fill_uninitialized_memory'] is flag
    assert right['extra']['training_state']['contract'] == manifest['contract']


@pytest.mark.parametrize('initial_flag', [True, False])
def test_resume_rejects_changed_fill_without_writing_checkpoint(data, tmp_path, initial_flag):
    out = tmp_path / 'run'
    initial_switch = '--fill-uninitialized-memory' if initial_flag else '--no-fill-uninitialized-memory'
    changed_switch = '--no-fill-uninitialized-memory' if initial_flag else '--fill-uninitialized-memory'
    train.run(options(data, out, initial_switch, '--stop-after', '2'))
    hashes = {name: train.fingerprint(out / name)['sha256'] for name in ('last.pt', 'run_manifest.json', 'train.jsonl')}
    with pytest.raises(ValueError, match='manifest'):
        train.run(options(data, out, changed_switch, '--resume'))
    assert hashes == {name: train.fingerprint(out / name)['sha256'] for name in hashes}
    assert not (out / '.training.lock').exists()
    assert not (out / 'final.pt').exists()


@pytest.mark.parametrize('requested_flag', [True, False])
def test_failed_initialization_restores_process_fill_and_cleans_lock(data, tmp_path, monkeypatch, requested_flag):
    out = tmp_path / 'failed'
    torch.utils.deterministic.fill_uninitialized_memory = not requested_flag
    def fail_model(*args, **kwargs):
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.utils.deterministic.fill_uninitialized_memory is requested_flag
        raise RuntimeError('simulated initialization failure')
    monkeypatch.setattr(train, 'V51', fail_model)
    switch = '--fill-uninitialized-memory' if requested_flag else '--no-fill-uninitialized-memory'
    with pytest.raises(RuntimeError, match='simulated initialization failure'):
        train.run(options(data, out, switch))
    assert torch.utils.deterministic.fill_uninitialized_memory is (not requested_flag)
    assert not (out / '.training.lock').exists()
    assert not (out / 'last.pt').exists()


def test_fill_flag_does_not_change_original_training_numerical_state(data, tmp_path):
    enabled, disabled = tmp_path / 'enabled', tmp_path / 'disabled'
    train.run(options(data, enabled))
    train.run(options(data, disabled, '--no-fill-uninitialized-memory'))
    left = torch.load(enabled / 'final.pt', map_location='cpu', weights_only=False)
    right = torch.load(disabled / 'final.pt', map_location='cpu', weights_only=False)
    for key in ('model', 'model_config', 'optimizer', 'scheduler', 'rng', 'step'):
        exact(left[key], right[key])
    for key in ('scaler', 'val', 'content_tokens'):
        exact(left['extra'][key], right['extra'][key])
    # These are the only deliberate full-payload differences: the policy contract.
    for payload in (left, right):
        payload['extra']['config'].pop('fill_uninitialized_memory')
        # Torch serialization preserves the alias between these two run-config dictionaries.
        payload['extra']['training_state']['contract']['run_config'].pop('fill_uninitialized_memory', None)
    exact(left, right)
