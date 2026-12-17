import math

import pytest
import torch

from research.evaluate_reconstruction_components import components, original_ids
from slll.model_v51 import Config, V51


def test_original_reference_restores_only_masked_content():
    assert original_ids({'masked_ids': [2, 5, 1, 7, 3], 'targets': [-100, -100, 6, -100, -100]}) == [2, 5, 6, 7, 3]
    with pytest.raises(ValueError, match='MASK'):
        original_ids({'masked_ids': [2, 5, 3], 'targets': [-100, 6, -100]})
    with pytest.raises(ValueError, match='BOS/content/EOS'):
        original_ids({'masked_ids': [2, 1, 3], 'targets': [-100, -100, -100]})


def test_shifted_groups_partition_targets_and_ignore_padding():
    ids = torch.tensor([[2, 5, 6, 3, 0], [2, 7, 3, 0, 0]])
    labels = torch.tensor([[-100, -100, 6, -100, -100], [-100, 7, -100, -100, -100]])
    logits = torch.zeros(2, 4, 10)
    logits[0, 1, 6] = 4  # Correct masked target at original position 2.
    logits[1, 0, 8] = 4  # Incorrect masked target at original position 1.
    logits[0, 0, 5] = 4  # Correct visible content, distinct from the masked slot.
    result = components(logits, ids, labels)
    assert result['masked_content']['targets'] == [1, 1]
    assert result['masked_content']['top1_correct'] == [1, 0]
    assert result['visible_content']['targets'] == [1, 0]
    assert result['visible_content']['top1_correct'] == [1, 0]
    assert result['EOS']['targets'] == [1, 1]
    assert result['all_targets']['targets'] == [3, 2]
    assert result['masked_content']['nll_sum'][0] == pytest.approx(math.log(math.exp(4)+9)-4)
    for i in range(2):
        assert sum(result[g]['nll_sum'][i] for g in ('masked_content', 'visible_content', 'EOS')) == pytest.approx(result['all_targets']['nll_sum'][i])


def test_invalid_masked_targets_and_nonfinite_logits_fail_closed():
    ids = torch.tensor([[2, 5, 3]])
    with pytest.raises(ValueError, match='special'):
        components(torch.zeros(1, 2, 8), ids, torch.tensor([[-100, -100, 3]]))
    with pytest.raises(ValueError, match='differs'):
        components(torch.zeros(1, 2, 8), ids, torch.tensor([[-100, 6, -100]]))
    with pytest.raises(FloatingPointError, match='Nonfinite'):
        components(torch.full((1, 2, 8), float('nan')), ids, torch.full_like(ids, -100))


def test_original_none_route_removes_source_content_at_fixed_length():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(7)
        model = V51(Config(d=16, heads=2, enc_layers=1, shared_layers=1,
                          private_layers=1, decoder_layers=1, dropout=0,
                          encoder_position='sinusoidal', vocabs={'english': 12})).eval()
        first = torch.tensor([[2, 5, 6, 3]])
        second = torch.tensor([[2, 8, 9, 3]])
        prompt = torch.tensor([[2, 5, 6]])
        with torch.inference_mode():
            a = model('english', first, prompt, first.eq(0), 'none')['logits']
            b = model('english', second, prompt, second.eq(0), 'none')['logits']
            normal = model('english', first, prompt, first.eq(0), 'normal')['logits']
        assert torch.equal(a, b)
        assert not torch.equal(a, normal)
    finally:
        torch.set_num_threads(previous)
