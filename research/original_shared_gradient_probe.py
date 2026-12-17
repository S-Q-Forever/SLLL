"""Frozen-checkpoint diagnostic of existing V51 monolingual loss gradients.

No optimizer, weight update, reference translations, or new objective is used.
EN and DE batches are independently the first fixed training rows. Matching
batch ordinals compares gradients only and does not pair training sentences.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import train_v51 as training
from slll.model_v51 import Config, V51

LANGUAGES = ('english', 'german')


def resolve(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def shared_parameters(model):
    selected = [(name, parameter) for name, parameter in model.named_parameters()
                if name == 'q_shared' or name.startswith(('shared_extract.', 'shared.'))]
    if not selected or any(not parameter.requires_grad for _, parameter in selected):
        raise ValueError('The original shared parameters must remain trainable for diagnostic autograd')
    return selected


def read_fixed_rows(path, count, maximum, vocabulary):
    """Parse only the requested prefix; never materialize the full training set."""
    if count < 1:
        raise ValueError('Requested row count must be positive')
    rows, truncated = [], 0
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            ids = json.loads(line).get('input_ids')
            if (not isinstance(ids, list) or len(ids) < 2 or
                    any(type(value) is not int or not 0 <= value < vocabulary for value in ids)):
                raise ValueError(f'{path}:{number}: invalid training input_ids')
            while ids and ids[-1] == 0:
                ids.pop()
            if len(ids) < 2 or ids[0] != 2 or ids[-1] != 3 or any(value < 4 for value in ids[1:-1]):
                raise ValueError(f'{path}:{number}: require BOS/content/EOS without internal specials')
            if len(ids) > maximum:
                ids = ids[:maximum - 1] + [3]
                truncated += 1
            rows.append(ids)
            if len(rows) == count:
                break
    if len(rows) != count:
        raise ValueError(f'Need exactly {count} fixed prefix rows, found {len(rows)}')
    return rows, {'parsed_rows': len(rows), 'last_physical_line': number,
                  'truncated_rows': truncated, 'content_tokens': sum(len(row) - 2 for row in rows)}


def language_gradient(model, language, rows, *, seed=42, step=1, p=.4, precision='fp32'):
    """Differentiate the existing summed language loss only w.r.t. shared weights."""
    if language not in LANGUAGES or language not in model.cfg.vocabs:
        raise ValueError('Need an original English/German model')
    if type(seed) is not int or not 0 <= seed < 2**32 or step < 1 or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('Invalid diagnostic RNG/step/routing probability')
    device = next(model.parameters()).device
    if precision not in ('fp32', 'bf16') or (device.type == 'cpu' and precision != 'fp32'):
        raise ValueError('CPU requires fp32; CUDA supports fp32/bf16')
    if device.type == 'cuda' and precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('CUDA BF16 is unsupported on this device')
    names, parameters = zip(*shared_parameters(model))
    modes = [(module, module.training) for module in model.modules()]
    language_index = LANGUAGES.index(language)
    dropout_seed = (seed * 100000 + step * 53 + language_index) % (2**63 - 1)
    devices = list(range(torch.cuda.device_count())) if device.type == 'cuda' else []
    try:
        model.train()
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            torch.manual_seed(dropout_seed)
            ids, valid = training.pad(rows)
            ids, valid = ids.to(device), valid.to(device)
            mask_rng = random.Random(seed * 100000 + step * 17 + language_index)
            masked, labels = [torch.stack(values) for values in zip(*(training.mk(row, mask_rng) for row in ids))]
            route_rng = random.Random(seed * 100000 + step * 31 + language_index)
            shared_rows = torch.tensor([route_rng.random() < p for _ in rows], device=device)
            with training.autocast_context(device, precision):
                normal = model(language, masked, ids[:, :-1], ~valid, 'normal')
                shared_logits = None
                if shared_rows.any():
                    shared_logits = model(language, masked[shared_rows], ids[shared_rows, :-1],
                                          ~valid[shared_rows], 'shared')['logits']
                normal_loss, shared_loss = training.routing_losses(normal['logits'], shared_logits, ids[:, 1:], shared_rows)
                mlm_loss = training.masked_mlm_loss(normal['mlm'], labels)
                total = normal_loss + training.SHARED_WEIGHT * shared_loss + training.MLM_WEIGHT * mlm_loss
            if not torch.isfinite(total):
                raise FloatingPointError('Nonfinite original training loss')
            gradients = torch.autograd.grad(total, parameters, allow_unused=True)
            cpu_gradients = [torch.zeros_like(parameter, device='cpu', dtype=torch.float32) if gradient is None
                             else gradient.detach().float().cpu() for parameter, gradient in zip(parameters, gradients)]
            if any(not torch.isfinite(gradient).all() for gradient in cpu_gradients):
                raise FloatingPointError('Nonfinite shared gradient')
            vector = torch.cat([gradient.flatten() for gradient in cpu_gradients])
            grouped = {}
            for name, gradient in zip(names, cpu_gradients):
                group = 'q_shared' if name == 'q_shared' else name.split('.')[0]
                grouped[group] = grouped.get(group, 0.) + float(gradient.double().square().sum())
            terms = {name: float(value.detach()) for name, value in
                     [('normal', normal_loss), ('shared', shared_loss), ('MLM', mlm_loss), ('total', total)]}
            return vector, {'language': language, 'probe_step': step, 'samples': len(rows),
                'content_tokens': int(ids.ge(4).sum()), 'target_tokens': int(ids[:, 1:].ne(0).sum()),
                'masked_tokens': int(labels.ne(-100).sum()), 'shared_rows': int(shared_rows.sum()),
                'normal_rows': int((~shared_rows).sum()), 'loss': terms,
                'shared_gradient_norm': float(vector.double().norm()),
                'gradient_norm_by_shared_module': {key: math.sqrt(value) for key, value in grouped.items()},
                'dropout_seed': dropout_seed, 'mask_seed': seed * 100000 + step * 17 + language_index,
                'routing_seed': seed * 100000 + step * 31 + language_index}
    finally:
        for module, previous in modes:
            module.training = previous


def cosine(left, right):
    denominator = float(left.double().norm() * right.double().norm())
    return float(torch.dot(left.double(), right.double()) / denominator) if denominator > 0 else None


def probe(model, data, *, batches=4, batch_size=16, seed=42, p=.4, precision='fp32'):
    if batches < 1 or batch_size < 1 or set(data) != set(LANGUAGES):
        raise ValueError('Need positive batch count/size and independent English/German data')
    if any(len(data[language]) != batches * batch_size for language in LANGUAGES):
        raise ValueError('Each language must supply exactly the fixed batch prefix')
    before = state_digest(model)
    records, sums, all_norms = [], {}, {language: [] for language in LANGUAGES}
    for batch in range(batches):
        vectors, terms = {}, {}
        for language in LANGUAGES:
            rows = data[language][batch * batch_size:(batch + 1) * batch_size]
            vector, term = language_gradient(model, language, rows, seed=seed, step=batch + 1, p=p, precision=precision)
            vectors[language], terms[language] = vector, term
            sums[language] = sums.get(language, torch.zeros_like(vector)) + vector
            all_norms[language].append(term['shared_gradient_norm'])
        similarity = cosine(vectors['english'], vectors['german'])
        records.append({'batch_ordinal': batch, 'languages': terms, 'gradient_cosine': similarity,
                        'negative_cosine': similarity is not None and similarity < 0})
    after = state_digest(model)
    if before != after:
        raise RuntimeError('Frozen model weights/buffers changed during diagnostic')
    defined = [record['gradient_cosine'] for record in records if record['gradient_cosine'] is not None]
    return {'model_config': asdict(model.cfg), 'weights_before_sha256': before, 'weights_after_sha256': after,
            'weights_and_buffers_unchanged': True, 'batches': records,
            'summary': {'negative_cosine_batches': sum(record['negative_cosine'] for record in records),
                        'defined_cosine_batches': len(defined), 'total_batches': batches,
                        'mean_batch_cosine': sum(defined) / len(defined) if defined else None,
                        'cosine_of_mean_gradients': cosine(sums['english'], sums['german']),
                        'per_language': {language: {'mean_batch_gradient_norm': sum(all_norms[language]) / batches,
                                                   'mean_gradient_norm': float((sums[language] / batches).double().norm()),
                                                   'mean_loss': {term: sum(record['languages'][language]['loss'][term] for record in records) / batches
                                                                 for term in ('normal', 'shared', 'MLM', 'total')}}
                                         for language in LANGUAGES}},
            'shared_parameter_names': [name for name, _ in shared_parameters(model)],
            'method': {'batches_per_language': batches, 'batch_size': batch_size, 'seed': seed, 'p': p,
                       'precision': precision, 'dropout_enabled': True, 'model_updated': False,
                       'optimizer_created': False, 'reference_inputs': False, 'shared_weight': training.SHARED_WEIGHT,
                       'MLM_weight': training.MLM_WEIGHT, 'loss': 'normal + SHARED_WEIGHT*shared + MLM_WEIGHT*MLM',
                       'MLM_shared_gradient_note': 'MLM supervises encoder h before shared extractor; it contributes no direct gradient to these selected shared parameters.'},
            'limitations': ['The default four fixed-prefix batches are a local diagnostic, not evidence of semantic alignment or a causal account of interference throughout training.',
                            'Negative cosine describes current batch gradient disagreement only; it is not a new alignment algorithm or training objective.',
                            'Training dropout and masking are active with recorded diagnostic seeds; this does not replay the checkpoint training RNG trajectory.',
                            'Batch ordinal correspondence compares independent language gradients, never paired sentences.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ckpt', 'en-train', 'de-train', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--batches', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--p', type=float, default=.4)
    args = parser.parse_args(argv)
    out, checkpoint = resolve(args.out), resolve(args.ckpt)
    if out.exists():
        raise FileExistsError('Refusing to replace an existing diagnostic')
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Use CPU or CUDA')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload.get('snapshot_kind') is not None or not isinstance(payload.get('model_config'), dict):
        raise ValueError('Require an original V51 checkpoint with explicit configuration')
    with torch.random.fork_rng(devices=[]):
        model = V51(Config(**payload['model_config']))
    model.load_state_dict(payload['model'], strict=True)
    model.to(device)
    active = payload.get('extra', {}).get('training_state', {}).get('contract', {}).get('run_config', {}).get('active_languages')
    if active is not None and set(active) != set(LANGUAGES):
        raise ValueError('This diagnostic requires a joint English/German checkpoint')
    paths = {'english': resolve(args.en_train), 'german': resolve(args.de_train)}
    data, reads = {}, {}
    for language, path in paths.items():
        data[language], reads[language] = read_fixed_rows(path, args.batch_size * args.batches,
                                                       model.cfg.max_len, model.cfg.vocabs[language])
    result = probe(model, data, batches=args.batches, batch_size=args.batch_size, seed=args.seed, p=args.p, precision=args.precision)
    result.update({'created_utc': datetime.now(timezone.utc).isoformat(), 'checkpoint_step': payload.get('step'),
                   'checkpoint': training.fingerprint(checkpoint), 'recorded_active_languages': active,
                   'training_inputs': {language: {**training.fingerprint(path), **reads[language]} for language, path in paths.items()},
                   'implementation': training.fingerprint(__file__),
                   'original_loss_implementation': training.fingerprint(ROOT / 'scripts/train_v51.py'),
                   'device': str(device)})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result['summary'], indent=2))
    return result


if __name__ == '__main__':
    main()
