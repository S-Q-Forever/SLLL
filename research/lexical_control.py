"""Fixed shared-character lexical control; no semantic-alignment claim.

Unlike the no-shared-surface candidates, this control intentionally gives both
languages the same character n-gram feature coordinates. Parameters are fixed
before evaluating FLORES devtest. It uses no dictionary, pretrained model, or
paired training sentences, and does not access the reserved FLORES dev set.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '4'

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.word_geometry import fingerprint, select_training_text


FIXED_PARAMETERS = {'analyzer': 'char_wb', 'ngram_range': (3, 5), 'min_df': 5,
                    'max_features': 100000, 'sublinear_tf': True, 'lowercase': True,
                    'norm': 'l2', 'use_idf': True, 'smooth_idf': True}


def fit_vectorizer(source_training, target_training):
    if not source_training or not target_training:
        raise ValueError('Both independent training corpora must be nonempty')
    vectorizer = TfidfVectorizer(**FIXED_PARAMETERS, dtype=np.float32)
    vectorizer.fit(list(source_training) + list(target_training))
    return vectorizer


def vocabulary_digest(vocabulary):
    # Scikit-learn may store feature indices as NumPy scalars after pruning.
    entries = sorted((feature, int(index)) for feature, index in vocabulary.items())
    return hashlib.sha256(json.dumps(entries, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def read_aligned_evaluation(source, target, expected_count=1012):
    def read(path):
        with Path(path).open(encoding='utf-8-sig') as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) != expected_count:
            raise ValueError(f'Expected exactly {expected_count} candidates in {path}')
        if any(not isinstance(row, dict) or type(row.get('id')) not in (str, int)
               or not isinstance(row.get('text'), str) or not row['text'].strip() for row in rows):
            raise ValueError('Evaluation rows must have a scalar id and nonempty text')
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError('Duplicate evaluation IDs')
        return rows
    left, right = read(source), read(target)
    ids = [row['id'] for row in left]
    by_id = {row['id']: row for row in right}
    if set(ids) != set(by_id):
        raise ValueError('Evaluation candidate IDs do not match')
    return [row['text'] for row in left], [by_id[key]['text'] for key in ids], ids


def score_matrix(similarity, ids):
    similarity = np.asarray(similarity)
    n = len(ids)
    if similarity.shape != (n, n) or not n or not np.isfinite(similarity).all():
        raise ValueError('Expected a finite square paired-candidate similarity matrix')
    result = {}
    for direction, matrix in (('en_to_de', similarity), ('de_to_en', similarity.T)):
        order = np.argsort(-matrix, axis=1, kind='stable')
        rank = np.argmax(order == np.arange(n)[:, None], axis=1) + 1
        result[direction] = {'R@1': float(np.mean(rank == 1)), 'R@5': float(np.mean(rank <= 5)),
                             'R@10': float(np.mean(rank <= 10)), 'MRR': float(np.mean(1 / rank)),
                             'median_rank': float(np.median(rank)), 'n': n,
                             'per_sample': [{'pair_id': ids[i], 'rank': int(rank[i]),
                                             'top1_pair_id': ids[int(order[i, 0])],
                                             'paired_cosine': float(matrix[i, i])}
                                            for i in range(n)]}
    return result


def run(source_raw, target_raw, source_manifest, target_manifest, source_eval,
        target_eval, out_prefix, source_exclusions=(), target_exclusions=()):
    start = time.monotonic()
    out_prefix = Path(out_prefix).resolve()
    result_path = Path(str(out_prefix) + '.json')
    model_path = Path(str(out_prefix) + '.vectorizer.joblib')
    if result_path.exists() or model_path.exists():
        raise FileExistsError('Control output already exists; do not overwrite completed evidence')
    source_train, source_audit = select_training_text(source_raw, source_manifest, source_exclusions)
    target_train, target_audit = select_training_text(target_raw, target_manifest, target_exclusions)
    if len(source_train) != 50000 or len(target_train) != 50000:
        raise ValueError('This fixed control requires the same V5.1 50,000 training sentences per language')
    with threadpool_limits(limits=4):
        # Evaluation files are not read until fitting is complete.
        vectorizer = fit_vectorizer(source_train, target_train)
        fit_seconds = time.monotonic() - start
        en_text, de_text, ids = read_aligned_evaluation(source_eval, target_eval)
        en, de = vectorizer.transform(en_text), vectorizer.transform(de_text)
        similarity = (en @ de.T).toarray()
        metrics = score_matrix(similarity, ids)
    vocabulary_hash = vocabulary_digest(vectorizer.vocabulary_)
    metadata = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'parameters_fixed_before_evaluation': FIXED_PARAMETERS,
        'surface_assumption': 'Shared literal character n-grams across English/German are explicitly allowed.',
        'comparison_scope': 'Lexical surface control; not a no-shared-surface candidate or proof of shared semantics.',
        'paired_training': False, 'dictionary': False, 'pretrained_model': False,
        'fit_inputs': 'Only the two independently selected V5.1 training text corpora; pooled for shared IDF.',
        'training': {'english': source_audit, 'german': target_audit},
        'evaluation': {'english': fingerprint(source_eval), 'german': fingerprint(target_eval),
                       'split': 'FLORES devtest', 'candidate_count': len(ids), 'candidate_ids': ids,
                       'candidate_set': 'all 1012 aligned sentences, fixed in both directions',
                       'reserved_flores_dev_accessed': False, 'hyperparameter_search': False,
                       'tie_policy': 'stable candidate order after ID alignment', 'rank_base': 1},
        'features': len(vectorizer.vocabulary_), 'vocabulary_sha256': vocabulary_hash,
        'idf_sha256': hashlib.sha256(vectorizer.idf_.tobytes()).hexdigest(),
        'zero_vectors': {'english': int((en.getnnz(axis=1) == 0).sum()),
                         'german': int((de.getnnz(axis=1) == 0).sum())},
        'source_code': fingerprint(__file__),
        'training_selector_code': fingerprint(ROOT / 'research/word_geometry.py'),
        'cpu_threads': 4, 'fit_seconds': fit_seconds, 'total_seconds': time.monotonic() - start,
    }
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open('xb') as stream:
        joblib.dump(vectorizer, stream, compress=3)
    metadata['fitted_vectorizer'] = fingerprint(model_path)
    result = {'method': 'shared_surface_char_tfidf_v1', **metrics, 'metadata': metadata}
    with result_path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-raw', type=Path, default=ROOT.parent / 'SLLL/data/processed/en_train.txt')
    parser.add_argument('--target-raw', type=Path, default=ROOT.parent / 'SLLL/data/processed/de_train.txt')
    parser.add_argument('--source-manifest', type=Path, default=ROOT / 'data/processed/en_train.jsonl')
    parser.add_argument('--target-manifest', type=Path, default=ROOT / 'data/processed/de_train.jsonl')
    parser.add_argument('--source-eval', type=Path, default=ROOT.parent / 'SLLL/eval_data/flores4_devtest_eng_Latn.jsonl')
    parser.add_argument('--target-eval', type=Path, default=ROOT.parent / 'SLLL/eval_data/flores4_devtest_deu_Latn.jsonl')
    parser.add_argument('--out-prefix', type=Path, default=ROOT / 'research/campaign_20261214/lexical_char_tfidf_v1')
    args = parser.parse_args()
    result = run(args.source_raw, args.target_raw, args.source_manifest, args.target_manifest,
                 args.source_eval, args.target_eval, args.out_prefix,
                 [ROOT / f'data/processed/en_{split}.jsonl' for split in ('valid', 'test')],
                 [ROOT / f'data/processed/de_{split}.jsonl' for split in ('valid', 'test')])
    print(json.dumps({'output': str(args.out_prefix) + '.json',
                      'en_to_de_R1': result['en_to_de']['R@1'],
                      'de_to_en_R1': result['de_to_en']['R@1'],
                      'features': result['metadata']['features'],
                      'seconds': result['metadata']['total_seconds']}))


if __name__ == '__main__':
    main()
