import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slll.model_v51 import Config, V51
from research.diagnose_original_gradient_paths import observe


def test_native_MLM_does_not_directly_train_shared_path_and_reconstruction_does():
    before_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(17)
        model = V51(Config(d=8, heads=2, enc_layers=1, shared_layers=1,
                           private_layers=1, decoder_layers=1, dropout=0,
                           vocabs={'english': 12, 'german': 12}, encoder_position='sinusoidal'))
        ids = torch.tensor([[2, 4, 5, 3], [2, 6, 7, 3]])
        source = ids.clone(); source[:, 1] = 1
        labels = torch.full_like(ids, -100); labels[:, 1] = ids[:, 1]
        old = {k: v.clone() for k, v in model.state_dict().items()}
        result = observe(model, 'english', source, ids, labels, torch.tensor([False, True]))
        mlm = result['weighted_MLM']['parameter_groups']
        assert mlm['active_encoder']['gradient_L2_norm'] > 0
        assert mlm['active_MLM_head']['gradient_L2_norm'] > 0
        for group in ('shared_path', 'active_private_path', 'active_decoder', 'active_merge', 'inactive_language_parameters'):
            assert mlm[group]['connected_parameters'] == 0
        for key in ('normal_reconstruction', 'weighted_shared_reconstruction'):
            groups = result[key]['parameter_groups']
            assert groups['shared_path']['gradient_L2_norm'] > 0
            assert groups['active_decoder']['gradient_L2_norm'] > 0
            assert groups['inactive_language_parameters']['gradient_L2_norm'] == 0
        assert all(torch.equal(v, old[k]) for k, v in model.state_dict().items())
        assert all(p.grad is None for p in model.parameters())
    finally:
        torch.set_num_threads(before_threads)
