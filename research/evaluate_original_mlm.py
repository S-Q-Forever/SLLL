"""Fixed-mask, original-MLM-head diagnostics; never a translation score."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slll.model_v51 import Config, V51, sinusoidal_positions
from scripts.train_v51 import mk, pad, fingerprint

MASK_SEED = 20261214


def budget(deadline):
    if time.monotonic() > deadline:
        raise TimeoutError('MLM diagnostic exceeded its wall-time budget; no partial score is written')


def sequences(path, vocab, max_len, limit=None):
    count = 0
    with Path(path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            ids = row.get('input_ids')
            if not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < vocab for t in ids):
                raise ValueError('Require processed input_ids within the checkpoint vocabulary')
            ids = list(ids)
            while ids and ids[-1] == 0:
                ids.pop()
            if len(ids) < 3 or ids[0] != 2 or ids[-1] != 3 or any(t < 4 for t in ids[1:-1]):
                raise ValueError('Expected BOS, nonempty content IDs >=4, EOS')
            if len(ids) > max_len:
                ids = ids[:max_len - 1] + [3]
            yield ids
            count += 1
            if limit is not None and count >= limit:
                break


def fixed_masks(rows):
    """Mask each unpadded row independently, before any batching."""
    result = []
    for index, row in enumerate(rows):
        masked, targets = mk(torch.tensor(row, dtype=torch.long), random.Random(MASK_SEED + index))
        result.append({'index': index, 'seed': MASK_SEED + index,
                       'masked_ids': masked.tolist(), 'targets': targets.tolist()})
    if not result:
        raise ValueError('Empty validation data')
    return result


def mask_identity(records):
    encoded = json.dumps(records, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def load_model(path, device):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('snapshot_kind') is not None or not isinstance(saved.get('model_config'), dict):
        raise ValueError('Require an original V51 checkpoint with explicit model_config')
    cfg = Config(**saved['model_config'])
    with torch.random.fork_rng(devices=[]):
        model = V51(cfg)
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device).eval(), {'step': saved.get('step'), 'model_config': asdict(cfg)}


def mlm_logits(model, language, masked_ids):
    """Exactly encode()['h'] -> original MLM head; shared/private/decoder unused."""
    padding = masked_ids.eq(0)
    embedded = model.emb[language](masked_ids)
    if model.cfg.encoder_position == 'sinusoidal':
        embedded = embedded + sinusoidal_positions(masked_ids.shape[1], model.cfg.d,
                                                  masked_ids.device, embedded.dtype)[None]
    hidden = model.enc[language](embedded, padding)
    return model.mlm[language](hidden)


def masked_statistics(logits, targets):
    active = targets.ne(-100)
    count = int(active.sum())
    if not count:
        return {'nll_sum': 0., 'correct': 0, 'tokens': 0}
    selected = logits[active].float()
    truth = targets[active]
    return {'nll_sum': float(F.cross_entropy(selected, truth, reduction='sum')),
            'correct': int(selected.argmax(-1).eq(truth).sum()), 'tokens': count}


def evaluate_masks(model, language, records, bs, deadline=float('inf')):
    if bs < 1:
        raise ValueError('bs must be positive')
    previous = model.training
    model.eval()
    totals = {'nll_sum': 0., 'correct': 0, 'tokens': 0}
    device = next(model.parameters()).device
    try:
        with torch.inference_mode():
            for start in range(0, len(records), bs):
                budget(deadline)
                part = records[start:start + bs]
                ids, _ = pad([r['masked_ids'] for r in part])
                targets = torch.full_like(ids, -100)
                for i, row in enumerate(part):
                    targets[i, :len(row['targets'])] = torch.tensor(row['targets'])
                scores = masked_statistics(mlm_logits(model, language, ids.to(device)), targets.to(device))
                for key in totals:
                    totals[key] += scores[key]
    finally:
        model.train(previous)
    if not totals['tokens']:
        raise ValueError('No masked target tokens')
    ce = totals['nll_sum'] / totals['tokens']
    return {**totals, 'token_CE': ce, 'PPL': math.exp(ce) if ce < 700 else None,
            'top1_accuracy': totals['correct'] / totals['tokens']}


def unigram(path, cache, vocab, max_len, deadline):
    identity = fingerprint(path)
    contract = {'train': identity, 'vocab_size': vocab, 'max_len': max_len,
                'count_policy': 'All training rows after original max_len truncation; content IDs >=4 only; add-one over IDs 4..vocab-1'}
    if cache.exists():
        saved = json.loads(cache.read_text(encoding='utf-8'))
        if saved.get('contract') != contract:
            raise ValueError('Existing unigram cache contract differs; choose a separate cache path')
        counts = saved['counts']
        if len(counts) != vocab or any(type(c) is not int or c < 0 for c in counts):
            raise ValueError('Malformed unigram counts')
        return saved
    counts = [0] * vocab
    row_count = 0
    for row_count, ids in enumerate(sequences(path, vocab, max_len), 1):
        for token in ids[1:-1]:
            counts[token] += 1
        if row_count % 1000 == 0:
            budget(deadline)
    if not row_count:
        raise ValueError('Empty training data')
    saved = {'contract': contract, 'training_rows': row_count, 'training_content_tokens': sum(counts), 'counts': counts}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open('x', encoding='utf-8') as stream:
        json.dump(saved, stream, indent=2)
    return saved


def unigram_scores(saved, records):
    counts = saved['counts']
    total = sum(counts)
    winner = max(range(4, len(counts)), key=lambda i: counts[i])
    truth = [t for row in records for t in row['targets'] if t != -100]
    ce = sum(-math.log((counts[t] + 1) / (total + len(counts) - 4)) for t in truth) / len(truth)
    correct = sum(t == winner for t in truth)
    return {'tokens': len(truth), 'most_frequent_token_id': winner, 'correct': correct,
            'most_frequent_token_accuracy': correct / len(truth), 'add_one_token_CE': ce,
            'add_one_PPL': math.exp(ce), 'used_for_model_training_or_alignment': False}


def evaluate(args):
    start = time.monotonic()
    deadline = start + args.max_seconds
    if min(args.limit, args.bs, args.max_seconds) <= 0:
        raise ValueError('limit, bs and max-seconds must be positive')
    torch.set_num_threads(4)
    output = Path(args.out).resolve()
    if output.exists():
        raise FileExistsError('Preserve existing evidence; choose a new output')
    model, checkpoint = load_model(args.ckpt, args.device)
    vocab = model.cfg.vocabs[args.lang]
    records = fixed_masks(sequences(args.valid, vocab, model.cfg.max_len, args.limit))
    cache = Path(args.unigram_cache).resolve() if args.unigram_cache else output.parent / ('unigram_' + args.lang + '.json')
    frequencies = unigram(args.train, cache, vocab, model.cfg.max_len, deadline)
    metrics = evaluate_masks(model, args.lang, records, args.bs, deadline)
    budget(deadline)
    result = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'language': args.lang, 'checkpoint': checkpoint,
        'inputs': {'checkpoint': fingerprint(args.ckpt), 'valid': fingerprint(args.valid),
                   'train': frequencies['contract']['train'], 'unigram_cache': fingerprint(cache)},
        'source_files': {'evaluator': fingerprint(__file__), 'mask_implementation': fingerprint(ROOT / 'scripts/train_v51.py'),
                         'model': fingerprint(ROOT / 'slll/model_v51.py')},
        'runtime': {'device': args.device, 'torch': torch.__version__, 'threads': torch.get_num_threads(),
                    'batch_size': args.bs, 'elapsed_seconds': time.monotonic() - start},
        'masking': {'algorithm': 'Original train_v51.mk; each row independently seeded 20261214+zero_based_index before padding',
                    'seed': MASK_SEED, 'first_valid_rows': len(records), 'requested_limit': args.limit,
                    'mask_and_targets_sha256': mask_identity(records), 'records': records},
        'model_metrics': metrics, 'unigram_baseline': unigram_scores(frequencies, records),
        'decoder_called': False, 'gold_decoder_prefix_supplied': False, 'weights_updated': False,
        'external_models_loaded': False, 'paired_references_used': False,
        'limitations': ['Masked token prediction only; not translation or general language competence accuracy.',
            'Original mk masks content IDs >=4, including UNK=4 if present; only selected targets are scored.',
            'Encoder sees unmasked context and MASK substitutions, never the true token at a masked position.',
            'Unigram is an evaluation-only baseline from this language training data, not a model input.',
            'Different models are comparable only when vocabulary, valid data, truncation and mask hash agree.']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('ckpt', 'train', 'valid', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--lang', choices=['english', 'german'], required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--limit', type=int, default=256)
    p.add_argument('--bs', type=int, default=8)
    p.add_argument('--max-seconds', type=float, default=120)
    p.add_argument('--unigram-cache')
    return p


if __name__ == '__main__':
    result = evaluate(parser().parse_args())
    print(json.dumps({k: result[k] for k in ('model_metrics', 'unigram_baseline', 'runtime')}, ensure_ascii=True))
