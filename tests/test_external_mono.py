"""No benchmark data: external vector integrity and full-training IDF checks."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import align_external_mono as external


def hashes(path, texts):
    path.write_text(''.join(json.dumps({'text_sha256': hashlib.sha256(t.encode()).hexdigest()}) + '\n'
                            for t in texts), encoding='utf-8')


def test_external_vectors_validate_header_rows_and_finiteness(tmp_path):
    path = tmp_path / 'vectors.vec'
    path.write_text('2 2\nalpha 1 0\nbeta 0 1\n', encoding='utf-8')
    words, vectors = external.read_vectors(path, 2, 2)
    assert words == ['alpha', 'beta']
    np.testing.assert_array_equal(vectors, np.eye(2))
    for contents in ['3 2\nalpha 1 0\nbeta 0 1\n', '2 2\nalpha 1 0\nalpha 0 1\n',
                     '2 2\nalpha 1 0\nbeta nan 1\n', '2 2\nalpha 1 0\nbeta 0 0\n',
                     '2 2\nalpha 1 0\nbeta 0 1\nextra 1 1\n']:
        path.write_text(contents, encoding='utf-8')
        with pytest.raises(ValueError):
            external.read_vectors(path, 2, 2)


def test_idf_comes_from_full_selected_training_vocabulary(tmp_path):
    texts = ['common rareone', 'common raretwo', 'common rareone rarethree']
    raw, train, heldout = [tmp_path / name for name in ['raw.txt', 'train.jsonl', 'heldout.jsonl']]
    raw.write_text('\n'.join(texts + ['heldouttoken']) + '\n', encoding='utf-8')
    hashes(train, texts); hashes(heldout, ['heldouttoken'])
    info, audit = external.train_idf(['common', 'rareone', 'raretwo', 'unknown', 'heldouttoken'], raw, train, [heldout])
    np.testing.assert_allclose(info['idf'][:3], [1, np.log(4/3)+1, np.log(2)+1])
    assert info['idf'][3] == info['idf'][4] == info['unseen_idf']
    assert audit['full_training_word_vocabulary'] == 4
    assert audit['vector_lexemes_observed_in_training'] == 3


def test_source_provenance_rejects_modified_or_cross_aligned_input(tmp_path):
    vector = tmp_path / 'data.vec'; vector.write_text('2 2\na 1 0\nb 0 1\n', encoding='utf-8')
    record = {'status': 'complete', 'language': 'en', 'cross_language_training_or_dictionary_used': False,
              'sha256': hashlib.sha256(vector.read_bytes()).hexdigest(), 'bytes': vector.stat().st_size}
    provenance = tmp_path / 'provenance.json'; provenance.write_text(json.dumps(record), encoding='utf-8')
    assert external.verify_provenance(vector, provenance, 'en')['file']['sha256'] == record['sha256']
    record['cross_language_training_or_dictionary_used'] = True
    provenance.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(ValueError, match='independent'):
        external.verify_provenance(vector, provenance, 'en')
    record['cross_language_training_or_dictionary_used'] = False
    record['sha256'] = '0' * 64; provenance.write_text(json.dumps(record), encoding='utf-8')
    with pytest.raises(ValueError, match='bytes differ'):
        external.verify_provenance(vector, provenance, 'en')


def test_alignment_has_only_anonymous_unsupervised_inputs(tmp_path):
    command = external.alignment_command(tmp_path)
    assert '--unsupervised' in command
    assert str(tmp_path / 'en.anonymous.vec') in command
    assert str(tmp_path / 'de.anonymous.vec') in command
    for forbidden in ['--identical', '--init_identical', '--init_numerals', '--validation', '--supervised', '--cuda', '-d']:
        assert forbidden not in command
    assert command[command.index('--vocabulary_cutoff') + 1] == '5000'
    assert command[command.index('--unsupervised_vocab') + 1] == '4000'


def test_external_pooling_lowercase_uses_first_frequency_ranked_row():
    from research.external_pooling import case_lookup, encode_sentences
    info = {'words': ['Apple', 'apple', 'DOG'], 'idf': [2.0, 2.0, 1.0]}
    vectors = np.asarray([[1, 0], [-1, 0], [0, 1]], dtype=np.float32)
    assert case_lookup(info) == {'apple': 0, 'dog': 2}
    pooled, stats = encode_sentences(['APPLE dog', 'unknown'], info, vectors)
    np.testing.assert_allclose(pooled[0], [2 / np.sqrt(5), 1 / np.sqrt(5)])
    assert stats['case_collapsed_rows'] == 1 and stats['nonlowercase_word_rows'] == 2
    assert stats['known_tokens'] == 2 and stats['all_oov_sentences'] == 1
