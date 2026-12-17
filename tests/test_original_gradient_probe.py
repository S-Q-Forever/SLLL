"""CPU-only tests of unchanged weights and original-loss gradient diagnostics."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import original_shared_gradient_probe as diagnostic
from slll.model_v51 import Config, V51


@pytest.fixture
def model():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    value = V51(Config(d=8, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
                      decoder_layers=1, dropout=.1, max_len=12, encoder_position='none',
                      vocabs={'english':12, 'german':12})).eval()
    yield value
    torch.set_num_threads(before)


def test_original_losses_finite_gradients_and_frozen_weights(model, monkeypatch):
    rows = [[2, 4, 5, 3], [2, 6, 7, 8, 3], [2, 9, 3], [2, 10, 11, 3]]
    before = {name: value.clone() for name, value in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    called, original = [], diagnostic.training.routing_losses
    def tracked(*args, **kwargs):
        called.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(diagnostic.training, 'routing_losses', tracked)
    result = diagnostic.probe(model, {'english': rows, 'german': rows[::-1]}, batches=2, batch_size=2)
    assert len(called) == 4 and result['weights_and_buffers_unchanged']
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state()) and model.training is False
    assert all(parameter.grad is None for parameter in model.parameters())
    assert result['summary']['defined_cosine_batches'] == 2
    for batch in result['batches']:
        assert -1.000001 <= batch['gradient_cosine'] <= 1.000001
        for language in diagnostic.LANGUAGES:
            values = batch['languages'][language]
            loss = values['loss']
            assert loss['total'] == pytest.approx(loss['normal'] + .5 * loss['shared'] + .5 * loss['MLM'], rel=1e-6)
            assert values['shared_gradient_norm'] > 0


def test_reader_stops_before_unrequested_tail_and_never_reads_reference_fields(tmp_path):
    path = tmp_path / 'train.jsonl'
    path.write_text(json.dumps({'input_ids':[2,4,5,3], 'reference':'NOT_USED'}) + '\nINVALID UNREQUESTED TAIL\n')
    rows, stats = diagnostic.read_fixed_rows(path, 1, 12, 12)
    assert rows == [[2,4,5,3]] and stats['parsed_rows'] == 1


def test_cpu_cli_uses_saved_actual_positions_and_needs_no_reference(model, tmp_path):
    model.cfg.encoder_position = 'sinusoidal'
    checkpoint = tmp_path / 'checkpoint.pt'
    torch.save({'model_config':asdict(model.cfg), 'model':model.state_dict(), 'step':3}, checkpoint)
    paths = []
    for language in diagnostic.LANGUAGES:
        path = tmp_path / (language + '.jsonl')
        path.write_text(json.dumps({'input_ids':[2,4,5,3]}) + '\n' + json.dumps({'input_ids':[2,6,7,3]}) + '\n')
        paths.append(path)
    result = diagnostic.main(['--ckpt',str(checkpoint),'--en-train',str(paths[0]),'--de-train',str(paths[1]),
                              '--out',str(tmp_path/'result.json'),'--batches','1','--batch-size','2'])
    assert result['model_config']['encoder_position'] == 'sinusoidal'
    assert result['method']['reference_inputs'] is False and result['method']['optimizer_created'] is False
    assert result['weights_before_sha256'] == result['weights_after_sha256']
