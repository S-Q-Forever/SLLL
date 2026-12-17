"""Evaluation-only original decoder losses on visible, masked and EOS targets.

The decoder receives the correct previous target tokens. These diagnostics are
not free-generation or translation accuracy, and never update any weights.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from scripts.train_v51 import fingerprint, pad
from research.evaluate_original_mlm import load_model, mask_identity
from research.evaluate_scale_mlm import evaluation_records, paired_bootstrap, verify_assets

MODES = ('normal', 'shared', 'none')


def original_ids(record):
    masked, targets = record['masked_ids'], record['targets']
    if len(masked) != len(targets):
        raise ValueError('Mask/target lengths differ')
    if any(target != -100 and (token != 1 or target < 4) for token, target in zip(masked, targets)):
        raise ValueError('Targets must refer to original content replaced by MASK')
    ids = [target if target != -100 else token for token, target in zip(masked, targets)]
    if ids[0] != 2 or ids[-1] != 3 or any(token < 4 for token in ids[1:-1]):
        raise ValueError('Invalid original BOS/content/EOS sequence')
    return ids


def components(logits, ids, labels):
    """Targets use source positions 1..L-1, matching the original training shift."""
    if ids.shape != labels.shape or logits.shape[:2] != (ids.shape[0], ids.shape[1]-1):
        raise ValueError('Logits/ids/labels shape mismatch')
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite reconstruction logits')
    truth = ids[:, 1:]
    masked = labels[:, 1:].ne(-100)
    if torch.any(masked & truth.lt(4)):
        raise ValueError('A special or padding token was marked as a masked target')
    if torch.any(masked & labels[:, 1:].ne(truth)):
        raise ValueError('A masked label differs from the original reference')
    groups = {'masked_content': masked, 'visible_content': truth.ge(4) & ~masked,
              'EOS': truth.eq(3), 'all_targets': truth.ne(0)}
    nll = F.cross_entropy(logits.float().transpose(1, 2), truth, reduction='none')
    correct = logits.argmax(-1).eq(truth)
    return {name: {'targets': keep.sum(1).cpu().tolist(),
                   'nll_sum': (nll.double()*keep).sum(1).cpu().tolist(),
                   'top1_correct': (correct & keep).sum(1).cpu().tolist()}
            for name, keep in groups.items()}


def summary(rows):
    count = sum(row['targets'] for row in rows)
    nll = sum(row['nll_sum'] for row in rows)
    correct = sum(row['top1_correct'] for row in rows)
    return {'rows': len(rows), 'targets': count, 'nll_sum': nll,
            'token_CE': nll/count if count else None,
            'top1_correct': correct, 'top1_accuracy': correct/count if count else None}


def evaluate(args):
    started = time.monotonic()
    deadline = started+args.max_seconds
    if min(args.limit, args.bs, args.max_seconds) <= 0 or not math.isfinite(args.max_seconds):
        raise ValueError('Positive finite limits required')
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    assets = verify_assets(args.checkpoint, args.language, args.manifest, args.tokenizer,
                           eval_path=args.input, split='valid')
    model, _ = load_model(args.checkpoint, args.device)
    records = evaluation_records(args.input, args.tokenizer, model.cfg.vocabs[args.language],
                                  model.cfg.max_len, assets['dataset_content_cap'], args.limit)
    output = {mode: {name: [] for name in ('masked_content', 'visible_content', 'EOS', 'all_targets')}
              for mode in MODES}
    with torch.inference_mode():
        for first in range(0, len(records), args.bs):
            part = records[first:first+args.bs]
            ids, _ = pad([original_ids(row) for row in part])
            source, _ = pad([row['masked_ids'] for row in part])
            labels = torch.full_like(ids, -100)
            for i, row in enumerate(part):
                labels[i, :len(row['targets'])] = torch.tensor(row['targets'])
            ids, source, labels = ids.to(args.device), source.to(args.device), labels.to(args.device)
            for mode in MODES:
                if time.monotonic() >= deadline:
                    raise TimeoutError('Component diagnostic time budget exhausted; no result written')
                result = model(args.language, source, ids[:, :-1], source.eq(0), mode)
                stats = components(result['logits'], ids, labels)
                for group, values in stats.items():
                    for i, row in enumerate(part):
                        output[mode][group].append({'index': row['index'], 'document_id': row['document_id'],
                            'sample_id': row['sample_id'], **{key: value[i] for key, value in values.items()}})
                del result
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'language': args.language, 'split': 'valid', 'verified_assets': assets,
              'fixed_mask_records_sha256': mask_identity(records),
              'summary_by_mode': {mode: {group: summary(rows) for group, rows in groups.items()}
                                  for mode, groups in output.items()},
              'paired_masked_none_minus_normal': paired_bootstrap(output['normal']['masked_content'],
                    output['none']['masked_content'], records),
              'paired_masked_shared_minus_normal': paired_bootstrap(output['normal']['masked_content'],
                    output['shared']['masked_content'], records),
              'records': output, 'teacher_forced_correct_reference_prefix': True,
              'weights_updated': False, 'training_changed': False, 'new_architecture_or_loss': False,
              'source_files': {name: fingerprint(ROOT/name) for name in
                  ('research/evaluate_reconstruction_components.py', 'research/evaluate_scale_mlm.py',
                   'research/evaluate_original_mlm.py', 'scripts/train_v51.py', 'slll/model_v51.py')},
              'limitations': [
                  'Correct target prefix is given; these numbers cannot pass the free-generation or translation gate.',
                  'The none route is an existing model ablation, not an independently trained language-model baseline.',
                  'Both-null memory is outside ordinary normal/shared training routes; a none-route gap alone is not evidence of semantic understanding.',
                  'Masked-target exact prediction may have several plausible alternatives; semantic review remains separate.'
              ]}
    if fingerprint(args.checkpoint) != assets['checkpoint']:
        raise ValueError('Checkpoint changed during evaluation')
    result['elapsed_seconds'] = time.monotonic()-started
    if result['elapsed_seconds'] >= args.max_seconds:
        raise TimeoutError('Component diagnostic time budget exhausted; no result written')
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'manifest', 'tokenizer', 'input', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--language', choices=('english', 'german'), required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--limit', type=int, default=5000)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--max-seconds', type=float, default=180)
    return p


if __name__ == '__main__':
    result = evaluate(parser().parse_args())
    print(json.dumps({'status': result['status'], 'summary_by_mode': result['summary_by_mode'],
                      'elapsed_seconds': result['elapsed_seconds']}))
