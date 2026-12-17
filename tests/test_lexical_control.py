import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.lexical_control import FIXED_PARAMETERS, fit_vectorizer, read_aligned_evaluation, score_matrix, vocabulary_digest


def test_char_vocabulary_is_fit_only_on_training_text():
    vectorizer = fit_vectorizer(['alpha beta'] * 6, ['gamma delta'] * 6)
    before = dict(vectorizer.vocabulary_)
    vectorizer.transform(['zzzzzzunknown'])
    assert vectorizer.vocabulary_ == before
    assert not any('zzz' in feature for feature in before)
    assert vectorizer.get_params()['analyzer'] == 'char_wb'
    assert FIXED_PARAMETERS['ngram_range'] == (3,5)
    assert FIXED_PARAMETERS['min_df'] == 5
    assert vocabulary_digest(vectorizer.vocabulary_)
    assert vocabulary_digest({'abc':np.int64(0)}) == vocabulary_digest({'abc':0})


def test_directional_scores_use_fixed_candidate_ids():
    matrix = np.array([[.8,.72,.72],[.6,.7,.1],[0,.1,.7]])
    score = score_matrix(matrix, ['a','b','c'])
    assert score['en_to_de']['R@1'] == 1
    assert score['de_to_en']['R@1'] == pytest.approx(1/3)
    assert score['de_to_en']['per_sample'][1]['top1_pair_id'] == 'a'


def test_evaluation_ids_are_joined_and_duplicates_rejected(tmp_path):
    en, de = tmp_path/'en.jsonl', tmp_path/'de.jsonl'
    en.write_text('\n'.join(json.dumps(x) for x in [{'id':1,'text':'one'},{'id':2,'text':'two'}]),encoding='utf-8')
    de.write_text('\n'.join(json.dumps(x) for x in [{'id':2,'text':'zwei'},{'id':1,'text':'eins'}]),encoding='utf-8')
    left, right, ids = read_aligned_evaluation(en,de,expected_count=2)
    assert left == ['one','two'] and right == ['eins','zwei'] and ids == [1,2]
    de.write_text('\n'.join(json.dumps({'id':1,'text':'eins'}) for _ in range(2)),encoding='utf-8')
    with pytest.raises(ValueError, match='Duplicate'):
        read_aligned_evaluation(en,de,expected_count=2)
