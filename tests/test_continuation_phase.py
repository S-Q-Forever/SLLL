"""Full-state restart tests for a separately disclosed second OneCycle phase."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_v51 as original
from research import continue_v51_training as phase


def exact(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            exact(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            exact(x, y)
    else:
        assert a == b


@pytest.fixture
def parent(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    data, out = tmp_path/'data', tmp_path/'parent'
    data.mkdir()
    rows = [[2, 4, 3], [2, 5, 6, 7, 3], [2, 8, 9, 3]]
    for split in ('train', 'valid'):
        (data/f'en_{split}.jsonl').write_text(''.join(json.dumps({'input_ids': r})+'\n' for r in rows), encoding='utf-8')
    args = original.parser().parse_args([
        '--out', str(out), '--data-dir', str(data), '--train-language', 'english',
        '--device', 'cpu', '--precision', 'fp32', '--steps', '4', '--bs', '2', '--d', '8', '--heads', '2',
        '--enc-layers', '1', '--shared-layers', '1', '--private-layers', '1', '--decoder-layers', '1',
        '--english-vocab', '12', '--german-vocab', '12', '--dropout', '0.1', '--save-every', '2',
        '--log-every', '1', '--eval-limit', '3', '--encoder-position', 'sinusoidal'])
    original.run(args)
    yield out/'final.pt'
    torch.set_num_threads(previous)


def options(parent, out, *extra):
    return phase.parser().parse_args(['--parent', str(parent), '--out', str(out), '--additional-steps', '4', *extra])


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def test_continuation_resume_exactly_matches_uninterrupted_with_dropout(parent, tmp_path):
    before = original.fingerprint(parent)
    full, split = tmp_path/'full', tmp_path/'split'
    phase.run(options(parent, full))
    phase.run(options(parent, split, '--stop-after', '6'))
    phase.run(options(parent, split, '--resume'))
    a, b = load(full/'final.pt'), load(split/'final.pt')
    for name in ('model', 'optimizer', 'scheduler', 'rng', 'model_config', 'extra', 'step'):
        exact(a[name], b[name])
    assert a['step'] == 8 and a['scheduler']['last_epoch'] == 4
    assert a['extra']['training_state']['content_tokens_by_modality'] == {'english': 24, 'german': 0}
    assert original.fingerprint(parent) == before
    assert not (split/'.training.lock').exists()


def test_phase_initial_state_inherits_weights_moments_rng_and_absolute_data_position(parent, tmp_path, monkeypatch):
    seen = []
    real_get = original.EpochBatchSampler.get
    def tracked(self, step):
        seen.append(step)
        return real_get(self, step)
    monkeypatch.setattr(original.EpochBatchSampler, 'get', tracked)
    out = tmp_path/'continued'
    phase.run(options(parent, out))
    old, initial, final = load(parent), load(out/'initial.pt'), load(out/'final.pt')
    exact(initial['model'], old['model'])
    exact(initial['optimizer']['state'], old['optimizer']['state'])
    exact(initial['rng'], old['rng'])
    assert initial['step'] == 4 and initial['scheduler']['last_epoch'] == 0
    assert initial['extra']['training_state']['phase_updates'] == 0
    assert seen == [4, 5, 6, 7]
    assert initial['extra']['training_state']['content_tokens_by_modality'] == {'english': 12, 'german': 0}
    contract = initial['extra']['training_state']['contract']
    assert contract['continuation']['new_learning_rate_cycle']
    assert not contract['continuation']['exact_resume_of_parent_schedule']
    assert contract['run_config']['scheduler']['origin_step'] == 4
    inactive = [k for k in old['model'] if '.german.' in k or 'q_private.german' in k]
    assert inactive
    for k in inactive:
        exact(old['model'][k], final['model'][k])
    increments = [int(final['optimizer']['state'][k]['step']-state['step'])
                  for k, state in old['optimizer']['state'].items()]
    # Some learned null-route parameters receive gradients only on shared
    # batches; their AdamW local counter must not be conflated with global step.
    assert all(0 <= n <= 4 for n in increments) and max(increments) == 4


def test_incomplete_parent_and_changed_resume_plan_are_rejected(parent, tmp_path):
    out = tmp_path/'partial'
    phase.run(options(parent, out, '--stop-after', '6'))
    before = original.fingerprint(out/'last.pt')
    with pytest.raises(ValueError, match='Parent schedule must be complete'):
        phase.run(options(out/'last.pt', tmp_path/'bad'))
    args = options(parent, out, '--resume')
    args.additional_steps = 5
    with pytest.raises(ValueError, match='manifest mismatch'):
        phase.run(args)
    assert original.fingerprint(out/'last.pt') == before
    assert not (out/'.training.lock').exists()


def test_changed_parent_data_and_nonempty_output_are_rejected(parent, tmp_path):
    out = tmp_path/'first'
    phase.run(options(parent, out))
    with pytest.raises(ValueError, match='nonempty'):
        phase.run(options(parent, out))
    source = tmp_path/'data/en_train.jsonl'
    source.write_text(source.read_text(encoding='utf-8').replace('[2, 4, 3]', '[2, 5, 3]'), encoding='utf-8')
    with pytest.raises(ValueError, match='data identity changed'):
        phase.run(options(parent, tmp_path/'changed'))


def test_failure_before_first_new_update_can_resume_initial_full_state(parent, tmp_path, monkeypatch):
    out, complete = tmp_path/'interrupted', tmp_path/'complete'
    real_get = original.EpochBatchSampler.get
    def fail(self, step):
        raise RuntimeError('simulated first-batch failure')
    monkeypatch.setattr(original.EpochBatchSampler, 'get', fail)
    with pytest.raises(RuntimeError, match='simulated'):
        phase.run(options(parent, out))
    initial = load(out/'last.pt')
    assert initial['step'] == 4 and initial['scheduler']['last_epoch'] == 0
    monkeypatch.setattr(original.EpochBatchSampler, 'get', real_get)
    phase.run(options(parent, out, '--resume'))
    phase.run(options(parent, complete))
    exact(load(out/'final.pt'), load(complete/'final.pt'))


@pytest.mark.parametrize('field', ['scheduler', 'sampler', 'tokens', 'phase_updates'])
def test_corrupted_resume_state_fails_closed(parent, tmp_path, field):
    out = tmp_path/'continued'
    phase.run(options(parent, out, '--stop-after', '6'))
    checkpoint = copy.deepcopy(load(out/'last.pt'))
    state = checkpoint['extra']['training_state']
    if field == 'scheduler':
        checkpoint['scheduler']['last_epoch'] += 1
    elif field == 'sampler':
        state['sampler_step'] -= 1
    elif field == 'tokens':
        state['content_tokens'] += 1
    else:
        state['phase_updates'] += 1
    with pytest.raises(ValueError):
        phase.validate_phase(checkpoint, state['contract'])
