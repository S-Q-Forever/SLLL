"""Frozen character-reference evaluation, not translation or decipherment accuracy.

Training must finish before this process receives the reference mapping. No
normalization dictionary, character conversion, fitting or vocabulary selection
is performed here. Primary aggregation weights each main UID equally after
averaging its SubLabel variants. Ties use the conservative worst tied rank.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


def identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def single_cjk(value):
    if not isinstance(value, str) or len(value) != 1:
        return False
    n = ord(value)
    return (0x3400 <= n <= 0x4DBF or 0x4E00 <= n <= 0x9FFF or
            0xF900 <= n <= 0xFAFF or 0x20000 <= n <= 0x2EE5F or
            0x2F800 <= n <= 0x2FA1F or 0x30000 <= n <= 0x3347F)


def reference_character(entry):
    """Return one unambiguous platform reference, without character conversion."""
    if isinstance(entry, str):
        return (entry, None) if single_cjk(entry) else (None, 'non_single_cjk_reference')
    if not isinstance(entry, dict):
        return None, 'missing_reference'
    codepoint = entry.get('codepoint', entry.get('reference_character'))
    values = entry.get('transcription', [])
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return None, 'invalid_transcription_type'
    usable = {value for value in values if single_cjk(value)}
    if len(usable) > 1:
        return None, 'ambiguous_transcription'
    if usable:
        value = next(iter(usable))
        if single_cjk(codepoint) and codepoint != value:
            return None, 'codepoint_transcription_conflict'
        return value, None
    if single_cjk(codepoint):
        return codepoint, None
    return None, 'non_single_cjk_reference'


def load_space(directory, name):
    info = read_json(directory / f'{name}.words.json')
    tokens, counts = info['tokens'], np.asarray(info['counts'], dtype=np.float64)
    if (not isinstance(tokens, list) or any(not isinstance(x, (int, str)) or isinstance(x, bool) for x in tokens)
            or len({str(x) for x in tokens}) != len(tokens)):
        raise ValueError('Vocabulary tokens must be unique integer/string identities')
    if (counts.shape != (len(tokens),) or not np.isfinite(counts).all()
            or np.any(counts <= 0) or np.any(counts != np.floor(counts))):
        raise ValueError('Counts must be finite positive training frequencies')
    total = info['total_tokens']
    if not isinstance(total, int) or total < counts.sum():
        raise ValueError('total_tokens must include all selected vocabulary counts')
    vectors = np.load(directory / f'{name}.npy', allow_pickle=False)
    if vectors.ndim != 2 or len(vectors) != len(tokens) or not np.isfinite(vectors).all():
        raise ValueError('Embedding rows must match the frozen vocabulary')
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return tokens, counts, total, vectors / np.maximum(norms, 1e-12), int(np.sum(norms == 0))


def worst_tied_ranks(scores, gold):
    ranks = np.full(len(gold), np.inf)
    covered = gold >= 0
    active = np.flatnonzero(covered)
    if len(active):
        values = scores[active, gold[active]]
        ranks[active] = (scores[active] >= values[:, None]).sum(1)
    return ranks


def metrics(ranks, groups):
    groups = np.asarray(groups)
    names = list(dict.fromkeys(groups.tolist()))
    values = {'P@1': (ranks <= 1).astype(float), 'P@5': (ranks <= 5).astype(float),
              'MRR': np.divide(1., ranks, out=np.zeros(len(ranks)), where=np.isfinite(ranks))}
    return {'source_uid_count': len(ranks), 'main_uid_group_count': len(names),
        'macro_uid': {key: float(value.mean()) if len(value) else None for key, value in values.items()},
        'macro_main_group': {key: float(np.mean([value[groups == group].mean() for group in names]))
                             if names else None for key, value in values.items()}}


def frequency_permutation(scores, gold, groups, counts):
    """One preregistered P@1 test; permute main-group references within 10 bins."""
    names = list(dict.fromkeys(groups))
    if not names:
        return {'status': 'not_testable_no_scorable_groups', 'iterations': 1000, 'bins': 10}
    group_rows = [np.flatnonzero(np.asarray(groups) == group) for group in names]
    group_gold = np.array([gold[rows[0]] for rows in group_rows], dtype=int)
    assert all(np.all(gold[rows] == group_gold[i]) for i, rows in enumerate(group_rows))
    mass = np.array([counts[rows].sum() for rows in group_rows])
    bins = np.array_split(np.argsort(mass, kind='stable'), 10)
    maximum = scores.max(1)
    unique = (scores == maximum[:, None]).sum(1) == 1
    prediction = np.where(unique, scores.argmax(1), -2)
    hits = np.zeros((len(names), scores.shape[1] + 1))
    for i, rows in enumerate(group_rows):
        for column in np.unique(prediction[rows]):
            if column >= 0:
                hits[i, column] = np.mean(prediction[rows] == column)
    columns = np.where(group_gold >= 0, group_gold, scores.shape[1])
    observed = float(hits[np.arange(len(names)), columns].mean())
    rng = np.random.default_rng(314159)
    null = np.empty(1000)
    for iteration in range(1000):
        permuted = columns.copy()
        for indices in bins:
            permuted[indices] = rng.permutation(columns[indices])
        null[iteration] = hits[np.arange(len(names)), permuted].mean()
    return {'status': 'complete', 'metric': 'all_scorable.macro_main_group.P@1',
        'permutation_unit': 'main UID, retaining all SubLabel variants together',
        'frequency': 'sum of selected source training counts per main UID',
        'bins': 10, 'bin_sizes': [len(indices) for indices in bins], 'iterations': 1000, 'seed': 314159,
        'observed': observed, 'null_mean': float(null.mean()),
        'null_95_percentile': float(np.quantile(null, .95)),
        'one_sided_p_plus_one': float((1 + np.sum(null >= observed)) / 1001),
        'interpretation': 'Fixed diagnostic only; no tuning or model selection. Small/singleton bins limit power.'}


def evaluate(fit_dir, sidecar_path, reference_path):
    directory = Path(fit_dir).resolve()
    manifest = read_json(directory / 'manifest.json')
    if manifest.get('status') != 'complete':
        raise ValueError('Fit must be complete before reference evaluation')
    source, scounts, stotal, sv, szero = load_space(directory, 'source')
    target, tcounts, ttotal, tv, tzero = load_space(directory, 'target')
    if sv.shape[1] != tv.shape[1] or not len(source) or not len(target):
        raise ValueError('Need nonempty source/target spaces with equal dimensions')
    sidecar = read_json(sidecar_path)
    target_chars = [sidecar['target'][str(token)]['character'] for token in target]
    if not all(single_cjk(char) for char in target_chars) or len(set(target_chars)) != len(target_chars):
        raise ValueError('Target vocabulary must map uniquely to single Chinese characters')
    # The reference file is first opened after fitted arrays/vocabularies are loaded.
    reference = read_json(reference_path)
    target_lookup = {char: index for index, char in enumerate(target_chars)}
    records, exclusions, rows, groups, gold = [], {}, [], [], []
    for index, token in enumerate(source):
        entry = sidecar['source'][str(token)]
        main = entry.get('main_uid')
        if not isinstance(main, str) or not main:
            char, reason = None, 'ambiguous_or_missing_main_uid'
        else:
            char, reason = reference_character(reference.get(main))
        if reason:
            exclusions[reason] = exclusions.get(reason, 0) + 1
            continue
        rows.append(index); groups.append(main); gold.append(target_lookup.get(char, -1))
        records.append({'source_token': token, 'sub_uid': entry['sub_uid'], 'main_uid': main,
                        'reference_character': char, 'training_count': int(scounts[index]),
                        'reference_in_target_candidates': char in target_lookup})
    rows, gold = np.asarray(rows, dtype=int), np.asarray(gold, dtype=int)
    cosine = sv[rows] @ tv.T
    frequency = -np.abs(np.log(scounts[rows] / stotal)[:, None] - np.log(tcounts / ttotal)[None, :])
    covered = gold >= 0
    scores = {}
    for name, matrix in [('geometry_cosine', cosine), ('normalized_frequency', frequency)]:
        ranks = worst_tied_ranks(matrix, gold)
        scores[name] = {'all_scorable': metrics(ranks, groups),
                       'candidate_covered_only': metrics(ranks[covered], np.asarray(groups)[covered])}
        for index, record in enumerate(records):
            record[name] = {'rank': int(ranks[index]) if np.isfinite(ranks[index]) else None,
                            'top1_character': target_chars[int(matrix[index].argmax())],
                            'top1_tie_count': int(np.sum(matrix[index] == matrix[index].max()))}
    for record in records:
        if record['geometry_cosine']['top1_tie_count'] > 1:
            record['geometry_cosine']['top1_character'] = None
        if record['normalized_frequency']['top1_tie_count'] > 1:
            record['normalized_frequency']['top1_character'] = None
    absent = sorted({r['reference_character'] for r in records if not r['reference_in_target_candidates']})
    inputs = [directory / name for name in ['manifest.json', 'source.npy', 'target.npy', 'source.words.json', 'target.words.json']]
    return {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'task': 'anonymous_oracle_sub_uid_to_platform_reference_character_recovery',
        'primary_metric': 'geometry_cosine.all_scorable.macro_main_group.P@1',
        'not_sentence_retrieval_or_decipherment_accuracy': True,
        'reference_policy': 'One distinct single-CJK transcription; reject multiple usable transcriptions and codepoint conflicts. Otherwise accept a single-CJK codepoint. PUA and multi-character values are not scored.',
        'character_policy': 'Exact Unicode character equality only; no simplified/traditional conversion, dictionary, compatibility normalization or post-hoc alternatives.',
        'tie_policy': 'Conservative worst tied rank; a non-unique maximum is not a P@1 hit.',
        'inputs': [identity(path) for path in inputs + [Path(sidecar_path), Path(reference_path)]],
        'evaluator': identity(__file__), 'selected_source_uid_count': len(source),
        'target_candidate_count': len(target), 'zero_vector_rows': {'source': szero, 'target': tzero},
        'exclusions': exclusions, 'scorable_source_uid_count': len(rows), 'scorable_main_uid_groups': len(set(groups)),
        'reference_candidate_coverage': {'source_uid_count': int(covered.sum()),
            'source_uid_fraction': float(covered.mean()) if len(covered) else None,
            'main_uid_group_count': len(set(np.asarray(groups)[covered].tolist())),
            'absent_exact_reference_characters': absent,
            'script_mismatch_limit': 'Target is simplified Shijing; reference may use traditional forms. Absent exact references may reflect script, vocabulary or corpus mismatch; causes are not inferred using a dictionary.'},
        'scores': scores, 'frequency_stratified_permutation': frequency_permutation(cosine, gold, groups, scounts[rows]),
        'per_source_uid': records, 'training_or_parameter_selection_performed': False,
        'interpretation_limits': ['Platform references are standardized lookup surrogates, not final philological gold.',
            'Expert SubLabel identity and reading order are supplied inputs; no new decipherment is established.',
            'All scorable includes absent-reference candidates as zero; conditional coverage score has a different denominator.',
            'Era, genre, token identity and corpus size differ from English-German sentence retrieval.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-dir', type=Path, required=True)
    parser.add_argument('--sidecar', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Refusing to overwrite evaluation evidence')
    result = evaluate(args.fit_dir, args.sidecar, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'out': str(args.out), 'scores': result['scores'],
                      'coverage': result['reference_candidate_coverage'],
                      'permutation': result['frequency_stratified_permutation']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
