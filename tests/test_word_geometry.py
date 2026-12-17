"""Word geometry integrity and official VecMap interface checks; no real evaluation pairs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import word_geometry as word


def make_hashes(path, texts):
    path.write_text(''.join(json.dumps({'text_sha256': hashlib.sha256(t.encode()).hexdigest()}) + '\n'
                            for t in texts), encoding='utf-8')


def test_select_exact_training_hashes_and_reject_leakage(tmp_path):
    raw, train, valid, test = [tmp_path / name for name in ('raw.txt', 'train.jsonl', 'valid.jsonl', 'test.jsonl')]
    raw.write_text('unselected sentence\nsecond training line\nfirst training line\n', encoding='utf-8')
    make_hashes(train, ['first training line', 'second training line'])
    make_hashes(valid, ['validation only']); make_hashes(test, ['test only'])
    texts, audit = word.select_training_text(raw, train, [valid, test])
    assert texts == ['first training line', 'second training line']
    assert audit['train_heldout_overlap'] == 0
    make_hashes(valid, ['first training line'])
    with pytest.raises(ValueError, match='overlap'):
        word.select_training_text(raw, train, [valid, test])


def test_missing_training_text_is_not_silently_dropped(tmp_path):
    raw, train = tmp_path / 'raw.txt', tmp_path / 'train.jsonl'
    raw.write_text('one\n', encoding='utf-8'); make_hashes(train, ['one', 'absent'])
    with pytest.raises(ValueError, match='absent'):
        word.select_training_text(raw, train, [])


def test_context_preserves_sentence_boundaries_and_oov_distances():
    counts = word.cooccurrence([['a', 'unknown', 'b'], ['c', 'a']], ['a', 'b', 'c'], window=1).toarray()
    assert counts[0, 1] == counts[1, 0] == 0
    assert counts[1, 2] == counts[2, 1] == 0
    assert counts[0, 2] == counts[2, 0] == 1
    widened = word.cooccurrence([['a', 'unknown', 'b']], ['a', 'b'], window=2).toarray()
    assert widened[0, 1] == widened[1, 0] == 0.5


def test_monolingual_pipeline_uses_only_selected_data(tmp_path):
    docs = [f'w{i} w{(i + 1) % 16} w{(i + 3) % 16} word' for i in range(16)]
    # Tokenizer intentionally splits letter/number boundaries, so use alphabetic terms.
    terms = [chr(97+i) for i in range(16)]
    docs = [' '.join([terms[i], terms[(i+1) % 16], terms[(i+3) % 16], 'word']) for i in range(16)]
    raw, train, heldout = [tmp_path / name for name in ('raw.txt', 'train.jsonl', 'heldout.jsonl')]
    raw.write_text('\n'.join(docs + ['secret heldout unseen']) + '\n', encoding='utf-8')
    make_hashes(train, docs); make_hashes(heldout, ['secret heldout unseen'])
    vectors, info, audit = word.build_monolingual(raw, train, [heldout], top_k=12, dimensions=4, window=2)
    assert vectors.shape == (12, 4) and np.isfinite(vectors).all()
    assert 'secret' not in info['words'] and audit['selected_sentences'] == 16
    assert all(value > 0 for value in info['idf'])


def test_frozen_sentence_pooling_is_batch_invariant_and_handles_oov():
    info = {'words': ['cat', 'dog'], 'idf': [2.0, 1.0]}
    vectors = np.eye(2, dtype=np.float32)
    batch, stats = word.encode_sentences(['cat dog', 'unknown'], info, vectors)
    single, _ = word.encode_sentences(['cat dog'], info, vectors)
    np.testing.assert_allclose(batch[0], single[0])
    np.testing.assert_allclose(batch[0], [2 / np.sqrt(5), 1 / np.sqrt(5)])
    assert np.array_equal(batch[1], [0, 0]) and stats['all_oov_sentences'] == 1


def test_official_vecmap_cpu_interface_with_anonymous_isometry(tmp_path):
    rng = np.random.default_rng(42)
    source = rng.normal(size=(40, 6)).astype(np.float32)
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    permutation = rng.permutation(40)
    target = (source[permutation] @ rotation).astype(np.float32)
    en, de, eo, do = [tmp_path / name for name in ('en.vec', 'de.vec', 'en.out', 'de.out')]
    word.write_anonymous_embeddings(en, source, 'en'); word.write_anonymous_embeddings(de, target, 'de')
    command = [sys.executable, str(word.VENDOR / 'map_embeddings.py'), '--unsupervised',
               str(en), str(de), str(eo), str(do), '--unsupervised_vocab', '40',
               '--vocabulary_cutoff', '40', '--csls', '10', '--stochastic_interval', '2', '--seed', '42']
    environment = {**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                   'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
    completed = subprocess.run(command, env=environment, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    mapped_en = word.read_mapped_embeddings(eo, 'en', 40, 6)
    mapped_de = word.read_mapped_embeddings(do, 'de', 40, 6)
    # This is an API/geometry regression, not a natural-language benchmark.
    normalized_en = mapped_en / np.linalg.norm(mapped_en, axis=1, keepdims=True)
    normalized_de = mapped_de / np.linalg.norm(mapped_de, axis=1, keepdims=True)
    predicted = (normalized_en @ normalized_de.T).argmax(axis=1)
    assert np.array_equal(predicted, np.argsort(permutation))
