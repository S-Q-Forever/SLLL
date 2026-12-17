"""Original architecture defaults and isolated monolingual training regressions."""
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_v51 as train
from slll.model_v51 import Config, V51


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def options(data, out, language='english', *extra):
    return train.parser().parse_args([
        '--out', str(out), '--data-dir', str(data), '--task', 'en_de', '--train-language', language,
        '--device', 'cpu', '--precision', 'fp32', '--steps', '4', '--bs', '2', '--d', '8', '--heads', '2',
        '--enc-layers', '1', '--shared-layers', '1', '--private-layers', '1', '--decoder-layers', '1',
        '--english-vocab', '12', '--german-vocab', '12', '--dropout', '0.1', '--save-every', '2',
        '--log-every', '1', '--eval-limit', '3', *extra])


def write_data(folder, language):
    folder.mkdir(exist_ok=True)
    prefix = {'english': 'en', 'german': 'de'}[language]
    rows = [[2, 4, 3], [2, 5, 6, 7, 3], [2, 8, 9, 3]]
    for split in ('train', 'valid'):
        (folder / f'{prefix}_{split}.jsonl').write_text(''.join(json.dumps({'input_ids': row}) + '\n' for row in rows))


def assert_nested_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_exact(a, b)
    else:
        assert left == right


def test_original_none_is_default_and_position_is_explicit():
    args = train.parser().parse_args(['--out', 'unused'])
    assert args.encoder_position == 'none' and args.train_language == 'both'
    assert train.parser().parse_args(['--out', 'unused', '--encoder-position', 'sinusoidal']).encoder_position == 'sinusoidal'


def test_epoch_sampler_caches_identical_indices_and_reconstructs_resume(monkeypatch):
    data = list(range(7))
    expected = [train.get(data, step, 3, 1051) for step in range(9)]
    calls, original = [], torch.randperm
    def tracked(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, 'randperm', tracked)
    sampler = train.EpochBatchSampler(data, 3, 1051)
    assert [sampler.get(step) for step in range(9)] == expected
    assert len(calls) == 3  # One permutation per epoch, including its tail.
    resumed = train.EpochBatchSampler(data, 3, 1051)
    assert [resumed.get(step) for step in range(4, 9)] == expected[4:]
    assert sampler.indices.numel() == len(data)


@pytest.mark.parametrize('language,inactive', [('english', 'german'), ('german', 'english')])
def test_single_language_retains_three_queries_and_leaves_other_branch_unchanged(tmp_path, language, inactive):
    data, out = tmp_path / 'data', tmp_path / 'run'
    write_data(data, language)  # No files for the inactive language exist.
    args = options(data, out, language)
    train.run(args)
    checkpoint = torch.load(out / 'final.pt', map_location='cpu', weights_only=False)
    cfg = Config(**checkpoint['model_config'])
    assert cfg.encoder_position == 'none' and set(cfg.vocabs) == {'english', 'german'}
    torch.manual_seed(args.seed)
    initial = V51(cfg).state_dict()
    final = checkpoint['model']
    prefixes = [f'{prefix}.{inactive}' for prefix in
                ('emb', 'enc', 'q_priv', 'private_extract', 'priv', 'merge', 'dec', 'mlm', 'null_s', 'null_p')]
    inactive_keys = [key for key in initial if any(key == prefix or key.startswith(prefix + '.') for prefix in prefixes)]
    assert inactive_keys and all(torch.equal(initial[key], final[key]) for key in inactive_keys)
    assert any(not torch.equal(initial[key], final[key]) for key in initial
               if key == 'q_shared' or key.startswith(('shared.', 'shared_extract.')))
    assert all(key in final for key in ('q_shared', 'q_priv.english', 'q_priv.german'))
    state = checkpoint['extra']['training_state']
    assert state['content_tokens_by_modality'][inactive] == 0
    assert state['content_tokens_by_modality'][language] == state['content_tokens'] > 0
    assert state['contract']['run_config']['active_languages'] == [language]
    assert set(checkpoint['extra']['val']) == {language}


def test_monolingual_resume_is_exact_and_rejects_language_or_position_change(tmp_path):
    data = tmp_path / 'data'
    write_data(data, 'english')
    write_data(data, 'german')
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    train.run(options(data, full))
    train.run(options(data, resumed, 'english', '--stop-after', '2'))
    before = train.fingerprint(resumed / 'last.pt')['sha256']
    for extra in (('--train-language', 'both'), ('--train-language', 'german'), ('--encoder-position', 'sinusoidal')):
        with pytest.raises(ValueError, match='manifest'):
            train.run(options(data, resumed, 'english', '--resume', *extra))
        assert train.fingerprint(resumed / 'last.pt')['sha256'] == before
    train.run(options(data, resumed, 'english', '--resume'))
    a = torch.load(full / 'final.pt', map_location='cpu', weights_only=False)
    b = torch.load(resumed / 'final.pt', map_location='cpu', weights_only=False)
    for key in ('model', 'model_config', 'optimizer', 'scheduler'):
        assert_nested_exact(a[key], b[key])
    assert_nested_exact(a['extra']['training_state'], b['extra']['training_state'])
    assert torch.equal(a['rng']['torch'], b['rng']['torch'])
