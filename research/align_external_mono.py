"""Align independently pretrained monolingual vectors without shared spelling.

This is a separate external-resource condition, not the same-50k PPMI result.
Only independent monolingual training text is used for sentence-pooling IDF.
No evaluation corpus is accepted or read by this module.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '4'

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.word_geometry import (VENDOR, WORD_PATTERN, fingerprint, read_mapped_embeddings,
    select_training_text, tokenize, write_anonymous_embeddings, write_json)


def read_vectors(path, expected_count=50000, expected_dimensions=300):
    """Validate exact row count, dimensions, unique lexemes and finite values."""
    words = []
    with Path(path).open(encoding='utf-8-sig') as stream:
        header = stream.readline().split()
        if len(header) != 2 or not all(item.isdigit() for item in header):
            raise ValueError('Expected a word2vec text-format count/dimension header')
        count, dimensions = map(int, header)
        if count != expected_count or dimensions != expected_dimensions:
            raise ValueError(f'Expected {expected_count}x{expected_dimensions}, got {count}x{dimensions}')
        vectors = np.empty((count, dimensions), dtype=np.float32)
        for row in range(count):
            line = stream.readline().rstrip('\r\n')
            word, separator, numbers = line.partition(' ')
            if not separator or not word:
                raise ValueError(f'Empty or malformed vector row {row + 1}')
            values = np.fromstring(numbers, sep=' ', dtype=np.float32)
            if len(values) != dimensions or not np.isfinite(values).all():
                raise ValueError(f'Nonfinite or malformed vector row {row + 1}')
            words.append(word); vectors[row] = values
        if stream.read().strip():
            raise ValueError('Unexpected extra vector rows')
    if len(set(words)) != count:
        raise ValueError('Duplicate vector lexemes')
    if np.any(np.linalg.norm(vectors, axis=1) <= 1e-12):
        raise ValueError('Zero-norm pretrained vector')
    return words, vectors


def verify_provenance(vector_path, provenance_path, language):
    provenance = json.loads(Path(provenance_path).read_text(encoding='utf-8'))
    actual = fingerprint(vector_path)
    if provenance.get('status') != 'complete' or provenance.get('language') != language:
        raise ValueError('Missing completed, language-matching source provenance')
    if provenance.get('sha256') != actual['sha256'] or provenance.get('bytes') != actual['bytes']:
        raise ValueError('Downloaded vector bytes differ from source provenance')
    if provenance.get('cross_language_training_or_dictionary_used') is not False:
        raise ValueError('Source must explicitly identify independent monolingual pretraining')
    return {'file': actual, 'provenance_file': fingerprint(provenance_path), 'declared_source': provenance}


def train_idf(words, raw_path, train_path, excluded_paths):
    texts, audit = select_training_text(raw_path, train_path, excluded_paths)
    frequencies, document_frequencies = Counter(), Counter()
    for text in texts:
        tokens = tokenize(text)
        frequencies.update(tokens); document_frequencies.update(set(tokens))
    if not document_frequencies:
        raise ValueError('Empty monolingual training vocabulary for IDF')
    n = len(texts)
    max_idf = float(np.log((n + 1) / (min(document_frequencies.values()) + 1)) + 1)
    dfs = [document_frequencies[word.lower()] for word in words]
    weights = [float(np.log((n + 1) / (df + 1)) + 1) if df else max_idf for df in dfs]
    info = {'words': words, 'idf': weights,
            'frequency': [frequencies[word.lower()] for word in words], 'document_frequency': dfs,
            'tokenizer': {'pattern': WORD_PATTERN, 'lowercase': True},
            'case_policy': 'Original pretrained lexemes are retained; training and sentence tokens are lowercase.',
            'unseen_idf_policy': 'Maximum IDF observed in the full same-50k monolingual training text',
            'unseen_idf': max_idf}
    audit.update({'idf_training_documents': n, 'full_training_word_vocabulary': len(document_frequencies),
                  'full_training_word_tokens': sum(frequencies.values()),
                  'vector_lexemes_observed_in_training': sum(df > 0 for df in dfs),
                  'vector_lexemes_using_max_idf': sum(df == 0 for df in dfs),
                  'fallback_fraction': sum(df == 0 for df in dfs) / len(dfs), 'max_training_idf': max_idf})
    return info, audit


def alignment_command(out, vocabulary_cutoff=5000, init_cutoff=4000, seed=42):
    out = Path(out)
    return [sys.executable, str(VENDOR / 'map_embeddings.py'), '--unsupervised',
        str(out / 'en.anonymous.vec'), str(out / 'de.anonymous.vec'),
        str(out / 'en.mapped.vec'), str(out / 'de.mapped.vec'),
        '--vocabulary_cutoff', str(vocabulary_cutoff), '--unsupervised_vocab', str(init_cutoff),
        '--batch_size', '512', '--csls', '10', '--seed', str(seed),
        '--log', str(out / 'alignment.tsv')]


def prepare_worker(args):
    manifest = {'status': 'preparing', 'resource_condition': 'external_independent_monolingual_pretraining',
        'comparison_scope': 'Not comparable as an equal-data same50k representation experiment',
        'method': 'Official unsupervised VecMap on independently pretrained monolingual word vectors',
        'config': {key: getattr(args, key) for key in ('expected_count', 'dimensions', 'vocabulary_cutoff', 'init_cutoff', 'seed')},
        'information_conditions': {'paired_training': False, 'bilingual_dictionary': False,
            'identical_word_or_numeral_seeds': False, 'evaluation_data_read': False,
            'external_pretraining': True, 'external_pretraining_evaluation_text_exclusion_verified': False,
            'word_identity_visible_to_alignment': False, 'local_idf': 'full same50k training text only'},
        'languages': {}, 'source_code': fingerprint(__file__),
        'helper_code': fingerprint(ROOT / 'research/word_geometry.py'),
        'vecmap_provenance': json.loads((VENDOR / 'PROVENANCE.json').read_text(encoding='utf-8')),
        'vecmap_source_files': [fingerprint(VENDOR / name) for name in ('map_embeddings.py', 'embeddings.py', 'cupy_utils.py')],
        'runtime': {'numpy': np.__version__, 'cpu_threads': 4}}
    for language, vector_path, provenance_path in (
            ('en', args.source_vec, args.source_provenance), ('de', args.target_vec, args.target_provenance)):
        origin = verify_provenance(vector_path, provenance_path, language)
        words, vectors = read_vectors(vector_path, args.expected_count, args.dimensions)
        word_info, audit = train_idf(words, args.raw_dir / f'{language}_train.txt',
            args.data_dir / f'{language}_train.jsonl',
            [args.data_dir / f'{language}_valid.jsonl', args.data_dir / f'{language}_test.jsonl'])
        if audit['selected_sentences'] != 50000:
            raise ValueError('External candidate requires the existing same50k IDF training selection')
        np.save(args.out / f'{language}.mono.npy', vectors, allow_pickle=False)
        write_json(args.out / f'{language}.words.json', word_info)
        write_anonymous_embeddings(args.out / f'{language}.anonymous.vec', vectors, language)
        manifest['languages'][language] = {'source': origin, 'idf': audit,
                                          'vector_rows': len(words), 'dimensions': vectors.shape[1]}
        print(json.dumps({'event': 'prepared', 'language': language, **audit}), flush=True)
    manifest['status'] = 'prepared'
    write_json(args.out / 'manifest.json', manifest)


def run(args):
    started = time.monotonic()
    for key in ('source_vec', 'target_vec', 'raw_dir', 'data_dir', 'out'):
        setattr(args, key, Path(getattr(args, key)).resolve())
    args.source_provenance = (args.source_provenance or args.source_vec.with_suffix('.provenance.json')).resolve()
    args.target_provenance = (args.target_provenance or args.target_vec.with_suffix('.provenance.json')).resolve()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('Refusing to overwrite completed or partial external candidate evidence')
    args.out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
           'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONIOENCODING': 'utf-8', 'CUDA_VISIBLE_DEVICES': ''}
    prepare = [sys.executable, str(Path(__file__).resolve()), '--prepare-worker']
    for key in ('source_vec', 'target_vec', 'source_provenance', 'target_provenance', 'raw_dir', 'data_dir',
                'out', 'expected_count', 'dimensions', 'vocabulary_cutoff', 'init_cutoff', 'seed'):
        prepare.extend(['--' + key.replace('_', '-'), str(getattr(args, key))])
    try:
        with (args.out / 'preparation.log').open('x', encoding='utf-8') as log:
            subprocess.run(prepare, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=args.max_seconds)
        manifest = json.loads((args.out / 'manifest.json').read_text(encoding='utf-8'))
        command = alignment_command(args.out, args.vocabulary_cutoff, args.init_cutoff, args.seed)
        manifest.update(status='aligning', alignment_command=command)
        write_json(args.out / 'manifest.json', manifest)
        remaining = args.max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise subprocess.TimeoutExpired(prepare, args.max_seconds)
        with (args.out / 'alignment.log').open('x', encoding='utf-8') as log:
            subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=remaining)
        for language in ('en', 'de'):
            vectors = read_mapped_embeddings(args.out / f'{language}.mapped.vec', language,
                                             args.expected_count, args.dimensions)
            np.save(args.out / f'{language}.npy', vectors, allow_pickle=False)
        manifest.update(status='complete', elapsed_seconds=time.monotonic() - started)
        manifest['outputs'] = {name: fingerprint(args.out / name) for name in (
            'en.npy', 'de.npy', 'en.words.json', 'de.words.json', 'en.mono.npy', 'de.mono.npy')}
        write_json(args.out / 'manifest.json', manifest)
        return manifest
    except Exception as exc:
        write_json(args.out / 'failure.json', {'type': type(exc).__name__, 'message': str(exc),
                   'elapsed_seconds': time.monotonic() - started, 'evaluation_data_read': False})
        raise


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-vec', type=Path, required=True)
    ap.add_argument('--target-vec', type=Path, required=True)
    ap.add_argument('--source-provenance', type=Path)
    ap.add_argument('--target-provenance', type=Path)
    ap.add_argument('--raw-dir', type=Path, default=ROOT.parent / 'SLLL/data/processed')
    ap.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--expected-count', type=int, default=50000)
    ap.add_argument('--dimensions', type=int, default=300)
    ap.add_argument('--vocabulary-cutoff', type=int, default=5000)
    ap.add_argument('--init-cutoff', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-seconds', type=int, default=1200)
    ap.add_argument('--prepare-worker', action='store_true', help=argparse.SUPPRESS)
    return ap


def main():
    args = parser().parse_args()
    if not 10 <= args.init_cutoff <= args.vocabulary_cutoff <= args.expected_count:
        raise ValueError('Require 10 <= init-cutoff <= vocabulary-cutoff <= expected-count')
    if not 1 <= args.dimensions < args.init_cutoff or not 1 <= args.max_seconds <= 1200 or not 0 <= args.seed < 2**32:
        raise ValueError('Invalid dimension, seed or wall-time budget')
    if args.prepare_worker:
        prepare_worker(args)
    else:
        result = run(args)
        print(json.dumps({'status': result['status'], 'elapsed_seconds': result['elapsed_seconds'], 'out': str(args.out)}))


if __name__ == '__main__':
    main()
