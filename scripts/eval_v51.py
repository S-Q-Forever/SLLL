"""Frozen V5.1 evaluation with paired IDs, masked pooling and source provenance."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from slll.model_v51 import Config, V51


def resolve_path(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else R / path).resolve()


def file_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding='utf-8-sig') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{number}: invalid JSON') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{number}: expected an object')
            rows.append(row)
    if not rows:
        raise ValueError(f'{path}: dataset is empty')
    return rows


def align_pairs(en, de, allow_positional=False):
    if not en or not de or len(en) != len(de):
        raise ValueError('Paired files must have the same nonzero row count')
    key = next((k for k in ('id', 'sample_id') if any(k in r for r in en + de)), None)
    if key is None:
        if not allow_positional:
            raise ValueError('Pair IDs missing; --allow-positional-pairs is required for known aligned files')
        return en, de, list(range(len(en))), 'explicit_positional'
    if any(key not in row for row in en + de):
        raise ValueError(f'Every paired row must have {key}')
    left, right = [r[key] for r in en], [r[key] for r in de]
    if any(type(x) not in (str, int) or x == '' for x in left + right):
        raise ValueError('Pair IDs must be nonempty strings or integers')
    if len(set(left)) != len(left) or len(set(right)) != len(right) or set(left) != set(right):
        raise ValueError('Pair IDs must be unique and match between both files')
    by_id = {r[key]: r for r in de}
    return en, [by_id[x] for x in left], left, key


def validate_sequence(seq, vocab_size, context='sequence'):
    if not isinstance(seq, list) or len(seq) < 3:
        raise ValueError(f'{context}: expected BOS, at least one content token, and EOS')
    if any(type(token) is not int or not 0 < token < vocab_size for token in seq):
        raise ValueError(f'{context}: invalid token ID (PAD is only added by batching)')
    if seq[0] != 2 or seq[-1] != 3:
        raise ValueError(f'{context}: expected BOS=2 and EOS=3')
    if any(token < 4 for token in seq[1:-1]):
        raise ValueError(f'{context}: PAD/MASK/BOS/EOS cannot occur inside uncorrupted content')
    return seq


def text_ids(text, tokenizer, vocab_size, max_tokens=250):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Expected nonempty text')
    # This evaluator adds one BOS/EOS pair itself, regardless of postprocessor.
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    if not tokens or any(type(x) is not int or not 4 <= x < vocab_size for x in tokens):
        raise ValueError('Tokenizer produced empty, reserved, or out-of-vocabulary content IDs')
    return [2] + tokens[:max_tokens] + [3]


def processed_sequences(rows, vocab_size, max_tokens=250):
    sequences = []
    for index, row in enumerate(rows):
        seq = validate_sequence(row.get('input_ids'), vocab_size, f'row {index}')
        sequences.append([2] + seq[1:-1][:max_tokens] + [3])
    return sequences


def dog_sequences(rows, vocab_size, max_tokens=250):
    sequences = []
    for index, row in enumerate(rows):
        if 'input_ids' in row:
            seq = validate_sequence(row['input_ids'], vocab_size, f'dog row {index}')
            sequences.append([2] + seq[1:-1][:max_tokens] + [3])
            continue
        tokens = row.get('tokens')
        if not isinstance(tokens, list) or not tokens or any(
            type(x) is not int or not 0 <= x < 250 or x + 4 >= vocab_size for x in tokens
        ):
            raise ValueError(f'dog row {index}: expected K250 units in [0, 249]')
        sequences.append([2] + [x + 4 for x in tokens[:max_tokens]] + [3])
    return sequences


def pad(sequences):
    if not sequences or any(not seq for seq in sequences):
        raise ValueError('Cannot pad an empty batch or sequence')
    ids = torch.zeros(len(sequences), max(map(len, sequences)), dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for index, seq in enumerate(sequences):
        ids[index, :len(seq)] = torch.as_tensor(seq, dtype=torch.long)
        valid[index, :len(seq)] = True
    return ids, valid


def masked_mean(states, valid):
    if states.shape[:2] != valid.shape or valid.dtype != torch.bool or not valid.any(1).all():
        raise ValueError('Pooling needs a matching nonempty boolean validity mask')
    return states.masked_fill(~valid.unsqueeze(-1), 0).sum(1) / valid.sum(1, keepdim=True)


@torch.inference_mode()
def encode_pooled(model, modality, sequences, batch_size=32, device='cpu'):
    if not sequences or batch_size < 1:
        raise ValueError('Evaluation needs nonempty data and positive batch size')
    shared, private = [], []
    for start in range(0, len(sequences), batch_size):
        ids, valid = pad(sequences[start:start + batch_size])
        ids, valid = ids.to(device), valid.to(device)
        encoded = model.encode(modality, ids, ~valid)
        shared.append(masked_mean(encoded['s'], valid).cpu())
        private.append(masked_mean(encoded['p'], valid).cpu())
    return torch.cat(shared), torch.cat(private)


def metrics(ranks, n=None):
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or not len(ranks) or (n is not None and n != len(ranks)):
        raise ValueError('Expected nonempty zero-based ranks, one per query')
    return {'R@1': float((ranks < 1).mean()), 'R@5': float((ranks < 5).mean()),
            'R@10': float((ranks < 10).mean()), 'MRR': float((1 / (ranks + 1)).mean()),
            'median_rank': float(np.median(ranks) + 1), 'n': len(ranks)}


@torch.inference_mode()
def retrieval(queries, candidates, pair_ids, batch_size=32):
    if queries.ndim != 2 or candidates.shape != queries.shape or len(pair_ids) != len(queries):
        raise ValueError('Retrieval needs equally sized paired matrices and pair IDs')
    if not len(queries) or batch_size < 1 or not torch.isfinite(queries).all() or not torch.isfinite(candidates).all():
        raise ValueError('Retrieval embeddings must be nonempty and finite')
    queries, candidates = F.normalize(queries.float(), dim=-1), F.normalize(candidates.float(), dim=-1)
    ranks, predictions, total_cosine = [], [], 0.0
    for start in range(0, len(queries), batch_size):
        similarity = queries[start:start + batch_size] @ candidates.T
        order = similarity.argsort(dim=1, descending=True, stable=True)
        target = torch.arange(start, start + len(similarity), device=order.device)
        rank = (order == target[:, None]).long().argmax(1)
        ranks.extend(rank.cpu().tolist())
        total_cosine += similarity.double().sum().item()
        for offset, position in enumerate(rank.cpu().tolist()):
            index, top = start + offset, int(order[offset, 0])
            predictions.append({'pair_id': pair_ids[index], 'rank': position + 1,
                                'top1_pair_id': pair_ids[top],
                                'paired_cosine': float(similarity[offset, index])})
    return {**metrics(ranks), 'per_sample': predictions}, total_cosine / len(queries) ** 2


def bilingual_retrieval(en, de, pair_ids, batch_size=32):
    en_to_de, mean_cosine = retrieval(en, de, pair_ids, batch_size)
    de_to_en, _ = retrieval(de, en, pair_ids, batch_size)
    return {'en_to_de': en_to_de, 'de_to_en': de_to_en, 'mean_cosine': mean_cosine}


def ba(labels, predictions, classes=8):
    if not labels or len(labels) != len(predictions) or classes < 1:
        raise ValueError('Classification labels/predictions need the same nonzero length')
    cm = np.zeros((classes, classes), dtype=int)
    for actual, predicted in zip(labels, predictions):
        if not 0 <= actual < classes or not 0 <= predicted < classes:
            raise ValueError('Classification labels are outside the class range')
        cm[actual, predicted] += 1
    support = cm.sum(1)
    recalls = [float(cm[i, i] / support[i]) if support[i] else None for i in range(classes)]
    f1 = [2 * cm[i, i] / max(1, cm[i].sum() + cm[:, i].sum()) for i in range(classes)]
    return {'BA': float(np.mean([x for x in recalls if x is not None])),
            'macroF1': float(np.mean(np.asarray(f1)[support > 0])), 'recall': recalls,
            'cm': cm.tolist(), 'n': len(labels), 'support': support.tolist(),
            'classes_present': int((support > 0).sum())}


def class_scores(dog, english, query_counts):
    if not query_counts or min(query_counts) < 1 or sum(query_counts) != len(english):
        raise ValueError('Each class needs at least one English query')
    similarity = F.normalize(english, dim=-1) @ F.normalize(dog, dim=-1).T
    scores = torch.stack([part.mean(0) for part in similarity.split(query_counts)])
    return scores.argmax(0).tolist(), scores.tolist()


@contextmanager
def random_shared_query(model, seed=999):
    """Perturb the shared parameter temporarily without touching any global RNG."""
    with torch.no_grad():
        original = model.q_shared.detach().clone()
        generator = torch.Generator(device=original.device).manual_seed(seed)
        replacement = torch.randn(original.shape, dtype=original.dtype,
                                  device=original.device, generator=generator) * .02
        model.q_shared.copy_(replacement)
    try:
        yield
    finally:
        with torch.no_grad():
            model.q_shared.copy_(original)


def same_length_permutation(sequences, seed=42):
    """Cycle donors only within equal lengths; every branch then has the same mask."""
    groups = defaultdict(list)
    for index, seq in enumerate(sequences):
        groups[len(seq)].append(index)
    permutation = list(range(len(sequences)))
    generator = torch.Generator().manual_seed(seed)
    for indices in groups.values():
        if len(indices) > 1:
            order = [indices[i] for i in torch.randperm(len(indices), generator=generator).tolist()]
            for index, donor in zip(order, order[1:] + order[:1]):
                permutation[index] = donor
    return permutation


@torch.inference_mode()
def interventions(model, modality, sequences, batch_size=32, device='cpu', seed=42):
    if not sequences or batch_size < 1:
        raise ValueError('Interventions need nonempty data and positive batch size')
    permutation = same_length_permutation(sequences, seed)
    totals = {key: 0.0 for key in ('normal', 'shared_only', 'private_only', 'no_input',
                                  'shared_swap', 'private_swap', 'both_swap')}
    count = 0
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        donors = [sequences[permutation[i]] for i in range(start, start + len(batch))]
        ids, valid = pad(batch)
        donor_ids, donor_valid = pad(donors)
        if not torch.equal(valid, donor_valid):
            raise AssertionError('Swap donor and target validity masks must match')
        ids, valid, donor_ids = ids.to(device), valid.to(device), donor_ids.to(device)
        encoded = model.encode(modality, ids, ~valid)
        donor_encoded = model.encode(modality, donor_ids, ~valid)
        shared, private = encoded['s'], encoded['p']
        null_s, null_p = model.null_s[modality].expand_as(shared), model.null_p[modality].expand_as(private)
        branches = {'normal': (shared, private), 'shared_only': (shared, null_p),
                    'private_only': (null_s, private), 'no_input': (null_s, null_p),
                    'shared_swap': (donor_encoded['s'], private),
                    'private_swap': (shared, donor_encoded['p']),
                    'both_swap': (donor_encoded['s'], donor_encoded['p'])}
        target = ids[:, 1:]
        count += int(target.ne(0).sum())
        for name, (s, p) in branches.items():
            memory = model.merge[modality](s, p, ~valid)
            logits = model.dec[modality](ids[:, :-1], memory, ~valid)
            totals[name] += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                 target.reshape(-1), ignore_index=0, reduction='sum'))
    swapped = sum(i != p for i, p in enumerate(permutation))
    return {name: value / count for name, value in totals.items()}, {
        'samples': len(sequences), 'target_tokens': count, 'seed': seed,
        'swap_strategy': 'cycle_within_exact_sequence_length',
        'swapped_samples': swapped, 'swap_fraction': swapped / len(sequences),
        'singleton_lengths': 'unchanged; included in all intervention averages',
        'no_input': 'learned null streams; target length and teacher-forced prefix remain available'}


def rank_statistics(embedding):
    centered = embedding.float() - embedding.float().mean(0)
    singular = torch.linalg.svdvals(centered)
    total = singular.sum()
    if float(total) == 0:
        effective, participation = 0.0, 0.0
    else:
        probability = singular / total
        positive = probability[probability > 0]
        effective = float(torch.exp(-(positive * positive.log()).sum()))
        participation = float(total.square() / singular.square().sum())
    return {'variance': float(embedding.float().var(unbiased=False)),
            'effective_rank': effective, 'singular_value_participation_ratio': participation,
            'effective_rank_definition': 'exp(entropy(singular_values / sum(singular_values)))'}


def load_model(checkpoint, task, device='cpu', random_init=False, seed=42):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if not isinstance(payload, dict) or 'model' not in payload:
        raise ValueError('Checkpoint must contain model state')
    expected = {'english', 'german'} if task == 'en_de' else {'english', 'dog'}
    recorded_task = payload.get('extra', {}).get('config', {}).get('task')
    if recorded_task is not None and recorded_task != task:
        raise ValueError(f'Checkpoint task {recorded_task!r} does not match {task!r}')
    config = payload.get('model_config')
    source = 'checkpoint.model_config'
    if config is None:
        vocabs = {'english': 8192, 'german': 8192, 'dog': 256}
        config = {'vocabs': {name: vocabs[name] for name in sorted(expected)}}
        source = 'legacy_defaults_by_task; encoder_position=none'
    if not isinstance(config, dict):
        raise ValueError('Checkpoint model_config must be a dictionary')
    cfg = Config(**config)
    if set(cfg.vocabs) != expected:
        raise ValueError(f'Checkpoint modalities {set(cfg.vocabs)} do not match task {task}')
    # Seed CPU initialization only, restoring the caller's CPU RNG afterwards.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        model = V51(cfg)
    if not random_init:
        model.load_state_dict(payload['model'], strict=True)
    return model.to(device).eval(), {'step': payload.get('step'), 'model_config': asdict(cfg),
                                   'config_source': source, 'initialization_seed': seed}


def write_result(path, result, overwrite=False):
    path = Path(path)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        with path.open('x', encoding='utf-8') as handle:
            handle.write(serialized)
        return
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(serialized)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--task', required=True, choices=['en_de', 'en_dog'])
    ap.add_argument('--random', action='store_true', help='Checkpoint architecture, randomly initialized weights')
    ap.add_argument('--device', default='auto', help='auto, cpu, cuda, or cuda:N')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-tokens', type=int, default=250, help='Content tokens excluding BOS/EOS (1..254)')
    ap.add_argument('--en-data', default=str(R.parent / 'SLLL/eval_data/flores4_devtest_eng_Latn.jsonl'))
    ap.add_argument('--de-data', default=str(R.parent / 'SLLL/eval_data/flores4_devtest_deu_Latn.jsonl'))
    ap.add_argument('--en-tokenizer', default='data/tokenizers/en_bpe8192.json')
    ap.add_argument('--de-tokenizer', default='data/tokenizers/de_bpe8192.json')
    ap.add_argument('--dog-data', default=str(R.parent / 'SLLL_V3/data/barkopedia/valid.jsonl'))
    ap.add_argument('--dog-val', default='data/processed/dog_val.jsonl')
    ap.add_argument('--queries', default='queries.json')
    ap.add_argument('--recon-limit', type=int, default=128)
    ap.add_argument('--allow-positional-pairs', action='store_true')
    ap.add_argument('--overwrite', action='store_true', help='Explicitly replace the output file')
    return ap


def evaluate(args):
    if args.batch_size < 1 or not 1 <= args.max_tokens <= 254 or args.recon_limit < 1:
        raise ValueError('batch-size/recon-limit must be positive; max-tokens must be in [1,254]')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and CUDA evaluation are supported')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    output = resolve_path(args.out)
    inputs = {'checkpoint': resolve_path(args.ckpt), 'en_tokenizer': resolve_path(args.en_tokenizer)}
    if args.task == 'en_de':
        inputs.update(en_data=resolve_path(args.en_data), de_data=resolve_path(args.de_data),
                      de_tokenizer=resolve_path(args.de_tokenizer))
    else:
        inputs.update(dog_data=resolve_path(args.dog_data), dog_val=resolve_path(args.dog_val),
                      queries=resolve_path(args.queries))
    source_files = {'eval': Path(__file__).resolve(), 'model': R / 'slll/model_v51.py'}
    if output in set(inputs.values()) | set(source_files.values()):
        raise ValueError('Output cannot replace an input or source file')
    if output.exists() and not args.overwrite:
        raise FileExistsError(f'{output} already exists; choose a new --out or explicitly use --overwrite')
    provenance = {name: file_identity(path) for name, path in inputs.items()}
    source = {name: file_identity(path) for name, path in source_files.items()}
    model, checkpoint_info = load_model(inputs['checkpoint'], args.task, device, args.random, args.seed)
    if args.max_tokens + 2 > model.cfg.max_len:
        raise ValueError('max-tokens + BOS/EOS exceeds checkpoint max_len')
    tokenizers = {'english': Tokenizer.from_file(str(inputs['en_tokenizer']))}
    if args.task == 'en_de':
        tokenizers['german'] = Tokenizer.from_file(str(inputs['de_tokenizer']))
    for language, tokenizer in tokenizers.items():
        if tokenizer.get_vocab_size() > model.cfg.vocabs[language]:
            raise ValueError(f'{language} tokenizer exceeds checkpoint vocabulary')
    out = {'task': args.task, 'random': args.random, 'evaluation_version': 2,
           'metadata': {'created_at_utc': datetime.now(timezone.utc).isoformat(),
                        'device': str(device), 'torch': torch.__version__, 'batch_size': args.batch_size,
                        'max_content_tokens': args.max_tokens, 'checkpoint': checkpoint_info,
                        'inputs': provenance, 'source': source,
                        'pooling': 'valid-token mean including BOS/EOS; PAD excluded'}}
    if args.task == 'en_de':
        en_rows, de_rows, pair_ids, pairing = align_pairs(
            read_jsonl(inputs['en_data']), read_jsonl(inputs['de_data']), args.allow_positional_pairs)
        en = [text_ids(r.get('text'), tokenizers['english'], model.cfg.vocabs['english'], args.max_tokens) for r in en_rows]
        de = [text_ids(r.get('text'), tokenizers['german'], model.cfg.vocabs['german'], args.max_tokens) for r in de_rows]
        es, ep = encode_pooled(model, 'english', en, args.batch_size, device)
        ds, dp = encode_pooled(model, 'german', de, args.batch_size, device)
        for name, a, b in [('shared', es, ds), ('private', ep, dp),
                           ('both', torch.cat([es, ep], -1), torch.cat([ds, dp], -1))]:
            out[name] = bilingual_retrieval(a, b, pair_ids, args.batch_size)
        out['metadata'].update(pairing=pairing, rank_base=1, tie_policy='stable candidate order after ID alignment',
                               candidate_count=len(pair_ids), candidate_ids=pair_ids,
                               candidate_set='all aligned sentences; fixed for both directions')
    else:
        with inputs['queries'].open(encoding='utf-8-sig') as handle:
            queries = json.load(handle)
        if not isinstance(queries, dict) or not queries or any(not isinstance(v, list) or not v for v in queries.values()):
            raise ValueError('Queries must map class names to nonempty text lists')
        classes, counts = list(queries), [len(v) for v in queries.values()]
        rows = read_jsonl(inputs['dog_data'])
        if any(row.get('activity') not in classes for row in rows):
            raise ValueError('Dog evaluation has missing or unknown activity labels')
        labels = [classes.index(row['activity']) for row in rows]
        dog = dog_sequences(rows, model.cfg.vocabs['dog'], args.max_tokens)
        english = [text_ids(text, tokenizers['english'], model.cfg.vocabs['english'], args.max_tokens)
                   for texts in queries.values() for text in texts]
        ds, dp = encode_pooled(model, 'dog', dog, args.batch_size, device)
        es, ep = encode_pooled(model, 'english', english, args.batch_size, device)
        for name, a, b in [('shared', ds, es), ('private', dp, ep),
                            ('both', torch.cat([ds, dp], -1), torch.cat([es, ep], -1))]:
            predictions, scores = class_scores(a, b, counts)
            out[name] = {**ba(labels, predictions, len(classes)), 'scores': scores, 'pred': predictions}
        with random_shared_query(model):
            random_ds, _ = encode_pooled(model, 'dog', dog, args.batch_size, device)
            random_es, _ = encode_pooled(model, 'english', english, args.batch_size, device)
        predictions, _ = class_scores(random_ds, random_es, counts)
        out['random_shared_query'] = {**ba(labels, predictions, len(classes)), 'seed': 999,
                                      'scope': 'both modalities use the same perturbed shared query'}
        val = processed_sequences(read_jsonl(inputs['dog_val']), model.cfg.vocabs['dog'], args.max_tokens)
        out['recon'], out['recon_protocol'] = interventions(model, 'dog', val[:args.recon_limit], args.batch_size, device, args.seed)
        out['shared_rank'], out['private_rank'] = rank_statistics(ds), rank_statistics(dp)
        out['metadata'].update(classes=classes, query_counts=counts,
                               dog_sample_ids=[r.get('sample_id', i) for i, r in enumerate(rows)])
    write_result(output, out, args.overwrite)
    return out


def main():
    args = parser().parse_args()
    out = evaluate(args)
    if args.task == 'en_de':
        summary = {name: {direction: out[name][direction]['R@1'] for direction in ('en_to_de', 'de_to_en')}
                   for name in ('shared', 'private', 'both')}
    else:
        summary = {name: out[name]['BA'] for name in ('shared', 'private', 'both')}
    print(json.dumps({'output': str(resolve_path(args.out)), 'metrics': summary}, ensure_ascii=False))


if __name__ == '__main__':
    main()
