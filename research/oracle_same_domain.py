"""Independent-bone OBIMD control; frozen SubLabel UID recovery, not semantics.

The preparation stage partitions bones before extraction. Natural repetitions
across bones remain and are measured. Fitting only receives integer JSONL.
The evaluation stage opens UID sidecars only after validating frozen fit files.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.prepare_oracle_pilot import (
    anonymous_ids, corpus_summary, extract_oracle, identity, write_training,
)

BASE = ROOT / 'research' / 'oracle_20261214'
FIXED_FIT = {'source_max_vocab': 256, 'target_max_vocab': 1024,
             'min_count': 20, 'window': 2, 'dimensions': 64, 'seed': 42}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def partition_records(records):
    """Assign an entire named bone by the low bit of SHA256('2026'+name)."""
    if not isinstance(records, list):
        raise ValueError('OBIMD must contain a record list')
    partitions, names, skipped = [[], []], [set(), set()], Counter()
    for record in records:
        if not isinstance(record, dict):
            skipped['nondict_records'] += 1
            continue
        name = record.get('RubbingName')
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            skipped['invalid_rubbing_name'] += 1
            continue
        side = hashlib.sha256(('2026' + name).encode('utf-8')).digest()[-1] & 1
        partitions[side].append(record)
        names[side].add(name)
    assert not names[0].intersection(names[1])
    return partitions, names, dict(skipped)


def prepare(raw, out):
    raw, out = Path(raw).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite prepared data: {out}')
    partitions, names, skipped = partition_records(read_json(raw))
    extracted = [extract_oracle(records) for records in partitions]
    sequences = [entry[0] for entry in extracted]
    if not all(sequences):
        raise ValueError('Both bone partitions must produce fragments')
    maps = [anonymous_ids((uid for row in rows for uid in row), seed)
            for rows, seed in zip(sequences, (1042, 1043))]
    counters = [Counter(tuple(row) for row in rows) for rows in sequences]
    shared = counters[0].keys() & counters[1].keys()
    out.mkdir(parents=True)
    for side, rows, mapping in zip(('source', 'target'), sequences, maps):
        write_training(out / f'{side}_train.jsonl', rows, mapping)
    write_json(out / 'sidecar.json', {
        side: {str(token): {'sub_uid': uid} for uid, token in mapping.items()}
        for side, mapping in zip(('source', 'target'), maps)})
    manifest = {
        'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'condition': 'independent OBIMD bone partitions, same domain, SubLabel identity',
        'source': identity(raw), 'implementation': identity(__file__),
        'extractor': identity(ROOT / 'research' / 'prepare_oracle_pilot.py'),
        'partition': {
            'seed': 2026, 'encoding': "UTF-8 of decimal seed '2026' concatenated directly with RubbingName",
            'assignment': 'SHA256 digest interpreted as unsigned integer modulo 2; 0 source, 1 target',
            'before_extraction': True, 'skipped_invalid_records': skipped,
            'source_records': len(partitions[0]), 'target_records': len(partitions[1]),
            'source_unique_bones': len(names[0]), 'target_unique_bones': len(names[1]),
            'bone_name_intersection': len(names[0] & names[1]),
            'bone_name_lists_sha256': {
                side: hashlib.sha256(json.dumps(sorted(values), ensure_ascii=False).encode('utf-8')).hexdigest()
                for side, values in zip(('source', 'target'), names)}},
        'anonymous_ids': {'source_seed': 1042, 'target_seed': 1043,
                          'content_minimum': 4, 'BOS': 2, 'EOS': 3,
                          'independent_namespaces': True, 'numeric_equalities_are_not_anchors': True},
        'source_summary': corpus_summary(sequences[0], maps[0]),
        'target_summary': corpus_summary(sequences[1], maps[1]),
        'source_cleaning': extracted[0][2], 'target_cleaning': extracted[1][2],
        'natural_overlap_uid_audit_only': {
            'shared_uid_types': len(maps[0].keys() & maps[1].keys()),
            'exact_fragment_types_source': len(counters[0]),
            'exact_fragment_types_target': len(counters[1]),
            'exact_fragment_types_shared': len(shared),
            'source_rows_seen_in_target': sum(counters[0][row] for row in shared),
            'target_rows_seen_in_source': sum(counters[1][row] for row in shared),
            'matched_multiset_row_count': sum(min(counters[0][row], counters[1][row]) for row in shared),
            'cross_occurrence_pairs': sum(counters[0][row] * counters[1][row] for row in shared),
            'interpretation': 'Independent bones can contain identical phrases; no sentence-disjoint claim.'},
        'fit_contract': FIXED_FIT,
        'paired_rows': False, 'modern_reference_read': False,
        'uid_intersection_used_for_vocabulary_selection': False,
        'scoring': 'SubLabel UID equality only, after frozen fitting; not semantic accuracy',
        'outputs': {name: identity(out / name) for name in
                    ('source_train.jsonl', 'target_train.jsonl', 'sidecar.json')},
    }
    write_json(out / 'manifest.json', manifest)
    return manifest


def verify_hash(path, expected):
    actual = identity(path)
    if actual['sha256'] != expected['sha256']:
        raise ValueError(f'Frozen artifact hash mismatch: {path}')
    return actual


def score_direction(scores, query_uids, candidate_uids, seed):
    """Worst tied rank, including unavailable golds as zero in primary metrics."""
    import numpy as np
    order = np.random.default_rng(seed).permutation(len(candidate_uids))
    scores = scores[:, order]
    candidates = [candidate_uids[index] for index in order]
    lookup = {uid: index for index, uid in enumerate(candidates)}
    ranks, records = [], []
    for index, uid in enumerate(query_uids):
        gold = lookup.get(uid)
        rank = int(np.sum(scores[index] >= scores[index, gold])) if gold is not None else None
        ranks.append(rank)
        records.append({'query_sub_uid': uid, 'candidate_available': gold is not None, 'rank': rank})
    values = np.asarray([float('inf') if rank is None else rank for rank in ranks])
    covered = np.isfinite(values)

    def aggregate(selected):
        part = values[selected]
        return {'types': len(part), 'P@1': float(np.mean(part <= 1)) if len(part) else None,
                'P@5': float(np.mean(part <= 5)) if len(part) else None,
                'MRR': float(np.mean(1. / part)) if len(part) else None}

    return {'metric_meaning': 'macro type SubLabel UID identity recovery; not semantic accuracy',
            'candidate_count': len(candidates), 'query_count': len(query_uids),
            'candidate_covered_queries': int(covered.sum()),
            'candidate_coverage': float(covered.mean()),
            'all_query_types': aggregate(np.ones(len(values), dtype=bool)),
            'covered_query_types': aggregate(covered),
            'uniform_random_expected_P@1': float(covered.mean() / len(candidates)),
            'tie_rule': 'worst tied rank', 'candidate_reorder_seed': seed,
            'candidate_order_sha256': hashlib.sha256(order.astype('<i8').tobytes()).hexdigest(),
            'per_type': records}


def evaluate(fit_dir, data_dir):
    import numpy as np
    fit_dir, data_dir = Path(fit_dir).resolve(), Path(data_dir).resolve()
    fit = read_json(fit_dir / 'manifest.json')
    data = read_json(data_dir / 'manifest.json')
    if fit.get('status') != 'complete':
        raise ValueError('Fitting must be complete before UID scoring')
    if any(fit.get('config', {}).get(key) != value for key, value in FIXED_FIT.items()):
        raise ValueError('Fit must use the predeclared same-domain parameters')
    frozen = {'fit_manifest': identity(fit_dir / 'manifest.json'),
              'data_manifest': identity(data_dir / 'manifest.json')}
    spaces, infos, zero_rows = {}, {}, {}
    for side in ('source', 'target'):
        train_name = f'{side}_train.jsonl'
        frozen[train_name] = verify_hash(data_dir / train_name, fit[side])
        verify_hash(data_dir / train_name, data['outputs'][train_name])
        for suffix in ('.npy', '.words.json'):
            name = side + suffix
            frozen[name] = verify_hash(fit_dir / name, fit['outputs'][name])
        info = read_json(fit_dir / f'{side}.words.json')
        tokens, counts = info['tokens'], np.asarray(info['counts'], dtype=float)
        vectors = np.load(fit_dir / f'{side}.npy', allow_pickle=False)
        if (not tokens or any(type(token) is not int or token < 4 for token in tokens)
                or len(set(tokens)) != len(tokens) or counts.shape != (len(tokens),)
                or not np.isfinite(counts).all() or (counts <= 0).any()
                or vectors.ndim != 2 or len(vectors) != len(tokens) or not np.isfinite(vectors).all()):
            raise ValueError('Invalid frozen vocabulary, counts, or embedding shape')
        norm = np.linalg.norm(vectors, axis=1, keepdims=True)
        spaces[side] = vectors / np.maximum(norm, 1e-12)
        infos[side] = info
        zero_rows[side] = int((norm == 0).sum())
    if spaces['source'].shape[1] != spaces['target'].shape[1]:
        raise ValueError('Embedding dimensions differ')
    # No UID gold is opened before all fit artifacts and input hashes are frozen.
    frozen['sidecar.json'] = verify_hash(data_dir / 'sidecar.json', data['outputs']['sidecar.json'])
    sidecar = read_json(data_dir / 'sidecar.json')
    uids = {side: [sidecar[side][str(token)]['sub_uid'] for token in infos[side]['tokens']]
            for side in ('source', 'target')}
    for values in uids.values():
        if len(set(values)) != len(values) or any(not isinstance(uid, str) or not uid for uid in values):
            raise ValueError('Each selected token must map to a unique nonempty SubLabel UID')
    cosine = spaces['source'] @ spaces['target'].T
    source_counts, target_counts = [np.asarray(infos[side]['counts']) for side in ('source', 'target')]

    def count_ranks(counts):
        return (counts[None, :] > counts[:, None]).sum(1) + (counts[None, :] == counts[:, None]).sum(1) / 2. + .5

    frequency = -np.abs(count_ranks(source_counts)[:, None] - count_ranks(target_counts)[None, :])
    k_source, k_target = min(10, cosine.shape[0]), min(10, cosine.shape[1])
    csls = (2 * cosine - np.sort(cosine, axis=1)[:, -k_target:].mean(1)[:, None]
            - np.sort(cosine, axis=0)[-k_source:].mean(0)[None, :])
    results = {}
    for name, scores in (('cosine', cosine), ('csls10', csls), ('frequency_rank_control', frequency)):
        results[name] = {
            'source_to_target': score_direction(scores, uids['source'], uids['target'], 2026),
            'target_to_source': score_direction(scores.T, uids['target'], uids['source'], 2027)}
    return {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
            'condition': data['condition'], 'metric_meaning': 'SubLabel UID identity recovery, not semantic accuracy',
            'frozen_inputs': frozen, 'implementation': identity(__file__), 'fit_contract': FIXED_FIT,
            'gold_opened_after_frozen_fit_validation': True, 'modern_reference_read': False,
            'vocabulary_selected_without_gold_intersection': True, 'zero_vector_rows': zero_rows,
            'bone_partition': data['partition'], 'natural_overlap_uid_audit_only': data['natural_overlap_uid_audit_only'],
            'frequency_control': 'Absolute difference of independent descending training-count ranks; mean rank for frequency ties.',
            'primary_metric': 'cosine.source_to_target.all_query_types', 'results': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--raw', type=Path, default=BASE / 'raw' / 'obimd_data.json')
    prep.add_argument('--out', type=Path, default=BASE / 'same_domain')
    evaluation = commands.add_parser('evaluate')
    evaluation.add_argument('--fit-dir', type=Path, required=True)
    evaluation.add_argument('--data-dir', type=Path, default=BASE / 'same_domain')
    evaluation.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare(args.raw, args.out)
        print(json.dumps({key: result[key] for key in ('partition', 'natural_overlap_uid_audit_only')}, indent=2))
    else:
        if args.out.exists():
            raise FileExistsError(f'Refusing to overwrite evaluation: {args.out}')
        result = evaluate(args.fit_dir, args.data_dir)
        write_json(args.out, result)
        print(json.dumps({name: {direction: score['all_query_types'] for direction, score in directions.items()}
                          for name, directions in result['results'].items()}, indent=2))


if __name__ == '__main__':
    main()
