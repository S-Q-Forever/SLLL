from dataclasses import asdict
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import evaluate_original_mlm as mlm
from slll.model_v51 import Config, V51


@pytest.fixture
def model():
    torch.set_num_threads(1)
    return V51(Config(d=8, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
                     decoder_layers=1, dropout=0., max_len=32, vocabs={'english': 12})).eval()


def test_masked_statistics_ignore_every_unselected_position():
    logits = torch.randn(1, 5, 12)
    targets = torch.tensor([[-100, 4, -100, 6, -100]])
    before = mlm.masked_statistics(logits, targets)
    logits[:, [0, 2, 4], :] = 9999 * torch.randn(1, 3, 12)
    assert mlm.masked_statistics(logits, targets) == before
    assert before['tokens'] == 2


@pytest.mark.parametrize('position', ['none', 'sinusoidal'])
def test_mlm_path_is_exact_original_h_without_decoder(model, position):
    model.cfg.encoder_position = position
    ids = torch.tensor([[2, 4, 1, 6, 3]])
    with torch.inference_mode():
        expected = model.mlm['english'](model.encode('english', ids, ids.eq(0))['h'])
        actual = mlm.mlm_logits(model, 'english', ids)
    torch.testing.assert_close(actual, expected)


def test_fixed_mask_batch_independence_no_gold_prefix_and_no_updates(model, monkeypatch):
    rows = [[2] + list(range(4, 12)) + [3], [2, 5, 4, 8, 7, 11, 10, 6, 9, 3]]
    records = mlm.fixed_masks(rows)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    seen = []
    def forbidden(*args, **kwargs):
        raise AssertionError('Decoder/shared reconstruction must not be called')
    monkeypatch.setattr(model, 'forward', forbidden)
    monkeypatch.setattr(model.dec['english'], 'forward', forbidden)
    monkeypatch.setattr(model.shared, 'forward', forbidden)
    handle = model.emb['english'].register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
    a = mlm.evaluate_masks(model, 'english', records, 1)
    b = mlm.evaluate_masks(model, 'english', records, 2)
    handle.remove()
    assert a['tokens'] == b['tokens'] == 2
    assert a['correct'] == b['correct']
    assert a['token_CE'] == pytest.approx(b['token_CE'], abs=1e-6)
    assert mlm.mask_identity(records) == mlm.mask_identity(mlm.fixed_masks(rows))
    for i, record in enumerate(records):
        for position, target in enumerate(record['targets']):
            assert seen[i][0, position].item() == record['masked_ids'][position]
            if target != -100:
                assert record['masked_ids'][position] == 1 and target == rows[i][position]
    for key, value in before.items():
        assert torch.equal(value, model.state_dict()[key])


def test_load_preserves_actual_position_config_and_unigram_is_counts_only(tmp_path, model):
    model.cfg.encoder_position = 'sinusoidal'
    path = tmp_path / 'model.pt'
    torch.save({'model_config': asdict(model.cfg), 'model': model.state_dict()}, path)
    loaded, metadata = mlm.load_model(path, 'cpu')
    assert loaded.cfg.encoder_position == metadata['model_config']['encoder_position'] == 'sinusoidal'
    records = mlm.fixed_masks([[2, 4, 5, 6, 7, 8, 9, 10, 11, 3]])
    scores = mlm.unigram_scores({'counts': [0, 0, 0, 0, 10, 1, 1, 1, 1, 1, 1, 1]}, records)
    assert scores['most_frequent_token_id'] == 4
    assert not scores['used_for_model_training_or_alignment']
    assert scores['tokens'] == 1 and scores['add_one_token_CE'] > 0
