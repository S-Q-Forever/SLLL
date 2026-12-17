"""CPU-only observation of where the unchanged original losses send gradients.

Uses fixed development masks with dropout disabled for reproducibility. No
optimizer, weight update, new training objective or capability gate is added.
Small-batch gradient magnitudes are descriptive, not causal evidence.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts import train_v51 as original
from research.evaluate_original_mlm import load_model, mask_identity
from research.evaluate_scale_mlm import evaluation_records, verify_assets
from research.evaluate_reconstruction_components import original_ids


def parameter_group(name, language):
    if name.startswith(('emb.'+language+'.', 'enc.'+language+'.')):
        return 'active_encoder'
    if name.startswith('mlm.'+language+'.'):
        return 'active_MLM_head'
    if name == 'q_shared' or name.startswith(('shared_extract.', 'shared.')):
        return 'shared_path'
    if name == 'q_priv.'+language or name.startswith(('private_extract.'+language+'.', 'priv.'+language+'.')):
        return 'active_private_path'
    if name.startswith('merge.'+language+'.'):
        return 'active_merge'
    if name.startswith('dec.'+language+'.'):
        return 'active_decoder'
    if name in ('null_s.'+language, 'null_p.'+language):
        return 'active_nulls'
    return 'inactive_language_parameters'


def observe(model, language, source, ids, labels, shared_rows):
    named = list(model.named_parameters())
    params = [p for _, p in named]
    out = model(language, source, ids[:, :-1], source.eq(0), 'normal')
    selected = model(language, source[shared_rows], ids[shared_rows, :-1], source[shared_rows].eq(0), 'shared')['logits'] if shared_rows.any() else None
    normal, shared = original.routing_losses(out['logits'], selected, ids[:, 1:], shared_rows)
    losses = {'normal_reconstruction': normal, 'weighted_shared_reconstruction': original.SHARED_WEIGHT*shared,
              'weighted_MLM': original.MLM_WEIGHT*original.masked_mlm_loss(out['mlm'], labels)}
    result = {}
    for key, loss in losses.items():
        gradients = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        groups = {}
        for (name, p), grad in zip(named, gradients):
            group = groups.setdefault(parameter_group(name, language),
                                      {'parameter_count': 0, 'connected_parameters': 0, 'nonzero_gradient_parameters': 0, 'gradient_squared_norm': 0.0})
            group['parameter_count'] += p.numel()
            if grad is not None:
                if not torch.isfinite(grad).all():
                    raise FloatingPointError('Nonfinite diagnostic gradient')
                group['connected_parameters'] += p.numel()
                group['nonzero_gradient_parameters'] += int(torch.count_nonzero(grad))
                group['gradient_squared_norm'] += float(torch.sum(grad.double().square()))
        for group in groups.values():
            group['gradient_L2_norm'] = math.sqrt(group.pop('gradient_squared_norm'))
        result[key] = {'weighted_loss': float(loss.detach()), 'parameter_groups': groups}
        del gradients
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'manifest', 'tokenizer', 'input', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--language', choices=('english', 'german'), required=True)
    p.add_argument('--limit', type=int, default=32)
    p.add_argument('--bs', type=int, default=8)
    args = p.parse_args(argv)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Run this CPU-only diagnostic with CUDA_VISIBLE_DEVICES empty')
    if min(args.limit, args.bs) < 1 or args.out.exists():
        raise ValueError('Positive limits and a new output path required')
    started = time.monotonic()
    torch.set_num_threads(2)
    assets = verify_assets(args.checkpoint, args.language, args.manifest, args.tokenizer, args.input, 'valid')
    model, _ = load_model(args.checkpoint, 'cpu')
    model.eval()
    records = evaluation_records(args.input, args.tokenizer, model.cfg.vocabs[args.language],
                                 model.cfg.max_len, assets['dataset_content_cap'], args.limit)
    batches = []
    for first in range(0, len(records), args.bs):
        part = records[first:first+args.bs]
        ids, _ = original.pad([original_ids(r) for r in part])
        source, _ = original.pad([r['masked_ids'] for r in part])
        labels = torch.full_like(ids, -100)
        for i, row in enumerate(part):
            labels[i, :len(row['targets'])] = torch.tensor(row['targets'])
        rng = random.Random(2026121510+first)
        shared = torch.tensor([rng.random() < .4 for _ in part])
        observed = observe(model, args.language, source, ids, labels, shared)
        batches.append({'first_index': first, 'rows': len(part), 'shared_rows': int(shared.sum()),
                        'masked_tokens': int(labels.ne(-100).sum()), 'losses': observed})
    if original.fingerprint(args.checkpoint) != assets['checkpoint']:
        raise ValueError('Checkpoint changed during observation')
    result = {'status': 'complete', 'verified_assets': assets, 'batches': batches,
              'fixed_mask_records_sha256': mask_identity(records), 'device': 'cpu', 'dropout_enabled': False,
              'weights_updated': False, 'new_architecture_or_loss': False,
              'source': original.fingerprint(Path(__file__)), 'elapsed_seconds': time.monotonic()-started,
              'limitations': ['Only32 fixed development sentences, with dropout disabled; not representative training-gradient estimates.',
                              'Gradient connectivity explains direct optimization paths; magnitudes do not establish causal training failure.',
                              'MLM improvement is evidence about encoder predictions, not proof of semantic alignment in the shared path.']}
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({'status': 'complete', 'batches': len(batches), 'elapsed_seconds': result['elapsed_seconds']}))


if __name__ == '__main__':
    main()
