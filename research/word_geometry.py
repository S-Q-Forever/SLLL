"""Same-corpus word PPMI/SVD plus official unsupervised VecMap, CPU only.

No parallel corpus, dictionary, identical-word anchors or pretrained vectors.
The training interface has no FLORES/evaluation input. Held-out local split
hashes are read only to exclude leakage. Published VecMap benchmark scores
do not describe this small-corpus PPMI representation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '4'

import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
VENDOR = Path(__file__).resolve().parent / 'vendor' / 'vecmap'
WORD_PATTERN = r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*|\d+(?:[.,]\d+)*"


def tokenize(text):
    return re.findall(WORD_PATTERN, text.lower())


def fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def select_training_text(raw_path, train_path, heldout_paths):
    """Select raw monolingual rows by existing train hashes, in train order."""
    def read_hashes(path):
        with Path(path).open(encoding='utf-8-sig') as stream:
            hashes = [json.loads(line)['text_sha256'] for line in stream]
        if any(not isinstance(item, str) or not re.fullmatch('[a-f0-9]{64}', item) for item in hashes):
            raise ValueError(f'Invalid text SHA-256 in {path}')
        return hashes

    train_hashes = read_hashes(train_path)
    if not train_hashes or len(set(train_hashes)) != len(train_hashes):
        raise ValueError('Training hashes must be nonempty and unique')
    blocked = set()
    for path in heldout_paths:
        blocked.update(read_hashes(path))
    wanted = set(train_hashes)
    if wanted & blocked:
        raise ValueError('Train/held-out text hash overlap; refusing to train')
    selected = {}
    with Path(raw_path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            text = line.strip()
            sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
            if sha in wanted:
                if sha in selected:
                    raise ValueError('Duplicate requested training sentence in raw pool')
                selected[sha] = text
    missing = wanted - set(selected)
    if missing:
        raise ValueError(f'{len(missing)} training hashes are absent from raw corpus')
    return [selected[sha] for sha in train_hashes], {
        'selected_sentences': len(train_hashes), 'heldout_hashes': len(blocked),
        'train_heldout_overlap': 0,
        'selected_order_sha256': hashlib.sha256('\n'.join(train_hashes).encode()).hexdigest(),
        'raw': fingerprint(raw_path), 'train': fingerprint(train_path),
        'exclusion_only': [fingerprint(path) for path in heldout_paths]}


def cooccurrence(documents, vocabulary, window=5):
    """Symmetric 1/distance window counts, preserving OOV positions and sentence boundaries."""
    if window < 1:
        raise ValueError('window must be positive')
    size = len(vocabulary)
    index = {word: i for i, word in enumerate(vocabulary)}
    result = sparse.csr_matrix((size, size), dtype=np.float64)
    row_parts, column_parts, value_parts = [], [], []

    def flush():
        nonlocal result
        if row_parts:
            block = sparse.coo_matrix((np.concatenate(value_parts),
                (np.concatenate(row_parts), np.concatenate(column_parts))), shape=(size, size)).tocsr()
            result = result + block
            row_parts.clear(); column_parts.clear(); value_parts.clear()

    for doc_number, words in enumerate(documents):
        ids = np.asarray([index.get(word, -1) for word in words], dtype=np.int32)
        for distance in range(1, min(window + 1, len(ids))):
            left, right = ids[:-distance], ids[distance:]
            keep = (left >= 0) & (right >= 0)
            if keep.any():
                a, b = left[keep], right[keep]
                row_parts.extend((a, b)); column_parts.extend((b, a))
                weight = np.full(len(a), 1.0 / distance, dtype=np.float64)
                value_parts.extend((weight, weight))
        if (doc_number + 1) % 1000 == 0:
            flush()
    flush()
    return result


def ppmi_embeddings(counts, dimensions=128, seed=42):
    if dimensions < 1 or dimensions >= min(counts.shape):
        raise ValueError('dimensions must be positive and smaller than the vocabulary')
    counts = counts.tocoo()
    total = float(counts.sum())
    if not total:
        raise ValueError('Corpus has no within-sentence co-occurrences')
    row_mass = np.asarray(counts.tocsr().sum(axis=1)).ravel()
    col_mass = np.asarray(counts.tocsc().sum(axis=0)).ravel()
    values = np.maximum(0, np.log(counts.data * total / (row_mass[counts.row] * col_mass[counts.col])))
    ppmi = sparse.coo_matrix((values, (counts.row, counts.col)), shape=counts.shape).tocsr()
    ppmi.eliminate_zeros()
    if ppmi.nnz == 0:
        raise ValueError('PPMI is entirely zero')
    with threadpool_limits(limits=4):
        u, singular_values, _ = randomized_svd(ppmi, n_components=dimensions, n_iter=7, random_state=seed)
    vectors = (u * np.sqrt(singular_values)).astype(np.float32)
    if not np.isfinite(vectors).all() or singular_values[-1] <= 1e-8:
        raise ValueError('Degenerate/nonfinite PPMI factorization; choose lower dimension')
    return vectors, {'ppmi_nonzeros': int(ppmi.nnz), 'singular_min': float(singular_values[-1]),
                     'singular_max': float(singular_values[0]), 'svd_power': 0.5}


def build_monolingual(raw_path, train_path, heldout_paths, top_k=4000, dimensions=128, window=5, seed=42):
    texts, audit = select_training_text(raw_path, train_path, heldout_paths)
    documents = [tokenize(text) for text in texts]
    frequencies = Counter(word for words in documents for word in words)
    vocabulary = [word for word, _ in frequencies.most_common(top_k)]
    if len(vocabulary) <= dimensions:
        raise ValueError('Insufficient vocabulary for requested SVD dimension')
    df = Counter(word for words in documents for word in set(words))
    count_matrix = cooccurrence(documents, vocabulary, window)
    vectors, factorization = ppmi_embeddings(count_matrix, dimensions, seed)
    totals = sum(frequencies.values())
    word_info = {'words': vocabulary, 'frequency': [frequencies[word] for word in vocabulary],
                 'document_frequency': [df[word] for word in vocabulary],
                 'idf': [float(np.log((len(documents) + 1) / (df[word] + 1)) + 1) for word in vocabulary],
                 'tokenizer': {'pattern': WORD_PATTERN, 'lowercase': True}}
    audit.update(factorization)
    audit.update({'all_word_tokens': totals, 'full_vocabulary': len(frequencies), 'retained_vocabulary': len(vocabulary),
                  'retained_token_coverage': sum(frequencies[w] for w in vocabulary) / max(totals, 1),
                  'retained_min_frequency': min(frequencies[w] for w in vocabulary),
                  'cooccurrence_nonzeros': int(count_matrix.nnz)})
    return vectors, word_info, audit


def write_anonymous_embeddings(path, vectors, language):
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(f'{len(vectors)} {vectors.shape[1]}\n')
        for index, vector in enumerate(vectors):
            stream.write(f'{language}_{index:06d} ' + ' '.join(format(float(x), '.9g') for x in vector) + '\n')


def read_mapped_embeddings(path, language, count, dimensions):
    with Path(path).open(encoding='utf-8') as stream:
        if list(map(int, stream.readline().split())) != [count, dimensions]:
            raise ValueError('Unexpected mapped embedding dimensions')
        matrix = np.empty((count, dimensions), dtype=np.float32)
        for i in range(count):
            fields = stream.readline().split()
            if len(fields) != dimensions + 1 or fields[0] != f'{language}_{i:06d}':
                raise ValueError('VecMap changed word order or emitted malformed output')
            matrix[i] = fields[1:]
        if stream.read().strip() or not np.isfinite(matrix).all():
            raise ValueError('Nonfinite or unexpected VecMap output')
    return matrix


def encode_sentences(texts, word_info, vectors):
    """Frozen, monolingual-IDF sentence pooling; no fitting on evaluation sentences."""
    vectors = np.asarray(vectors, dtype=np.float32)
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    index = {word: i for i, word in enumerate(word_info['words'])}
    idf = np.asarray(word_info['idf'], dtype=np.float32)
    output = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
    known = total = empty = 0
    for i, text in enumerate(texts):
        tokens = tokenize(text); total += len(tokens)
        ids = [index[word] for word in tokens if word in index]; known += len(ids)
        if ids:
            output[i] = (unit[ids] * idf[ids, None]).sum(axis=0) / idf[ids].sum()
        else:
            empty += 1
    output /= np.maximum(np.linalg.norm(output, axis=1, keepdims=True), 1e-12)
    return output, {'known_tokens': known, 'total_tokens': total, 'token_coverage': known / max(total, 1),
                    'all_oov_sentences': empty}


def prepare_worker(args):
    manifest = {'status': 'preparing', 'method': 'word PPMI-SVD + official unsupervised VecMap',
                'config': {name: getattr(args, name) for name in ('top_k', 'dimensions', 'window', 'seed')},
                'information_conditions': {'parallel_data': False, 'bilingual_dictionary': False,
                    'identical_or_numeral_anchors': False, 'pretrained_vectors': False,
                    'local_heldout_use': 'hash exclusion only', 'evaluation_data_read': False},
                'languages': {}, 'runtime': {'numpy': np.__version__},
                'implementation': fingerprint(Path(__file__)),
                'vecmap': {'provenance': json.loads((VENDOR / 'PROVENANCE.json').read_text(encoding='utf-8')),
                           'files': [fingerprint(VENDOR / name) for name in
                                     ('map_embeddings.py', 'embeddings.py', 'cupy_utils.py')]}}
    for index, language in enumerate(('en', 'de')):
        vectors, word_info, audit = build_monolingual(args.raw_dir / f'{language}_train.txt',
            args.data_dir / f'{language}_train.jsonl',
            [args.data_dir / f'{language}_valid.jsonl', args.data_dir / f'{language}_test.jsonl'],
            args.top_k, args.dimensions, args.window, args.seed + index)
        np.save(args.out / f'{language}.mono.npy', vectors, allow_pickle=False)
        write_json(args.out / f'{language}.words.json', word_info)
        write_anonymous_embeddings(args.out / f'{language}.input.vec', vectors, language)
        manifest['languages'][language] = audit
        print(json.dumps({'event': 'prepared', 'language': language, **audit}), flush=True)
    manifest['status'] = 'prepared'
    write_json(args.out / 'manifest.json', manifest)


def build_candidate(args):
    started = time.monotonic()
    args.out = args.out.resolve(); args.raw_dir = args.raw_dir.resolve(); args.data_dir = args.data_dir.resolve()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Refusing to overwrite a nonempty candidate directory')
    args.out.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                   'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': ''}
    prepare_command = [sys.executable, str(Path(__file__).resolve()), '--prepare-worker',
        '--out', str(args.out), '--raw-dir', str(args.raw_dir), '--data-dir', str(args.data_dir),
        '--top-k', str(args.top_k), '--dimensions', str(args.dimensions), '--window', str(args.window),
        '--seed', str(args.seed)]
    try:
        with (args.out / 'preparation.log').open('x', encoding='utf-8') as log:
            subprocess.run(prepare_command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=args.max_seconds)
        manifest = json.loads((args.out / 'manifest.json').read_text(encoding='utf-8'))
        available = min(info['retained_vocabulary'] for info in manifest['languages'].values())
        command = [sys.executable, str(VENDOR / 'map_embeddings.py'), '--unsupervised',
            str(args.out / 'en.input.vec'), str(args.out / 'de.input.vec'),
            str(args.out / 'en.mapped.vec'), str(args.out / 'de.mapped.vec'),
            '--unsupervised_vocab', str(min(4000, available)), '--vocabulary_cutoff', str(args.top_k),
            '--batch_size', '512', '--csls', str(min(10, available)), '--seed', str(args.seed),
            '--log', str(args.out / 'alignment.tsv')]
        manifest['alignment_command'] = command
        manifest['status'] = 'aligning'
        write_json(args.out / 'manifest.json', manifest)
        remaining = args.max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise subprocess.TimeoutExpired(prepare_command, args.max_seconds)
        with (args.out / 'alignment.log').open('x', encoding='utf-8') as log:
            subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=remaining)
        for language in ('en', 'de'):
            count = manifest['languages'][language]['retained_vocabulary']
            mapped = read_mapped_embeddings(args.out / f'{language}.mapped.vec', language, count, args.dimensions)
            np.save(args.out / f'{language}.npy', mapped, allow_pickle=False)
        manifest['status'] = 'complete'
        manifest['elapsed_seconds'] = time.monotonic() - started
        manifest['outputs'] = {name: fingerprint(args.out / name) for name in
            ('en.npy', 'de.npy', 'en.words.json', 'de.words.json', 'en.mono.npy', 'de.mono.npy')}
        write_json(args.out / 'manifest.json', manifest)
        return manifest
    except Exception as exc:
        write_json(args.out / 'failure.json', {'type': type(exc).__name__, 'message': str(exc),
                   'elapsed_seconds': time.monotonic() - started, 'evaluation_data_read': False})
        raise


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-dir', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'processed')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--top-k', type=int, default=4000)
    ap.add_argument('--dimensions', type=int, default=128)
    ap.add_argument('--window', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-seconds', type=int, default=900)
    ap.add_argument('--prepare-worker', action='store_true', help=argparse.SUPPRESS)
    return ap


def main():
    args = parser().parse_args()
    if not 2 <= args.top_k <= 20000 or not 1 <= args.dimensions < args.top_k or not 1 <= args.window <= 20:
        raise ValueError('Require top-k 2..20000, dimensions < top-k, window 1..20')
    if not 1 <= args.max_seconds <= 900 or not 0 <= args.seed < 2**32 - 1:
        raise ValueError('Budget must be 1..900 seconds and seed 0..2**32-2')
    if args.prepare_worker:
        prepare_worker(args)
    else:
        result = build_candidate(args)
        print(json.dumps({'status': result['status'], 'elapsed_seconds': result['elapsed_seconds'], 'out': str(args.out)}))


if __name__ == '__main__':
    main()
