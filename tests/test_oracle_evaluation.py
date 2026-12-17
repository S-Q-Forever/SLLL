import json
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.evaluate_oracle_pilot import evaluate, reference_character, worst_tied_ranks, frequency_permutation


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')


def test_reference_ambiguity_pua_and_exact_script_policy():
    assert reference_character({'codepoint': '日', 'transcription': ['日', '日']}) == ('日', None)
    assert reference_character({'codepoint': '\ue000', 'transcription': ['馬']}) == ('馬', None)
    assert reference_character({'codepoint': '日', 'transcription': ['日', '月']})[1] == 'ambiguous_transcription'
    assert reference_character({'codepoint': '马', 'transcription': ['馬']})[1] == 'codepoint_transcription_conflict'
    assert reference_character({'codepoint': '\ue000', 'transcription': []})[0] is None


def test_ties_and_out_of_candidate_ranks_are_not_successes():
    scores = np.array([[1., 1., 0.], [0., 1., 0.]])
    assert worst_tied_ranks(scores, np.array([0, -1])).tolist() == [2., float('inf')]


def test_frozen_evaluation_macro_groups_coverage_and_frequency(tmp_path):
    dump(tmp_path / 'manifest.json', {'status': 'complete'})
    dump(tmp_path / 'source.words.json', {'tokens': [1, 2, 3, 4], 'counts': [30, 20, 25, 20], 'total_tokens': 100})
    dump(tmp_path / 'target.words.json', {'tokens': [10, 11], 'counts': [50, 30], 'total_tokens': 100})
    np.save(tmp_path / 'source.npy', np.array([[1., 0.], [1., 0.], [0., 1.], [1., 0.]], dtype=np.float32))
    np.save(tmp_path / 'target.npy', np.eye(2, dtype=np.float32))
    dump(tmp_path / 'sidecar.json', {'source': {'1': {'sub_uid': 's1', 'main_uid': 'm1'},
        '2': {'sub_uid': 's2', 'main_uid': 'm1'}, '3': {'sub_uid': 's3', 'main_uid': 'm2'},
        '4': {'sub_uid': 's4', 'main_uid': None, 'main_uids': ['x', 'y']}},
        'target': {'10': {'character': '日'}, '11': {'character': '马'}}})
    dump(tmp_path / 'reference.json', {'m1': {'codepoint': '日', 'transcription': ['日']},
                                     'm2': {'codepoint': '馬', 'transcription': ['馬']}})
    result = evaluate(tmp_path, tmp_path / 'sidecar.json', tmp_path / 'reference.json')
    primary = result['scores']['geometry_cosine']
    assert primary['all_scorable']['macro_uid']['P@1'] == pytest.approx(2/3)
    assert primary['all_scorable']['macro_main_group']['P@1'] == .5
    assert primary['candidate_covered_only']['macro_main_group']['P@1'] == 1.
    assert result['reference_candidate_coverage']['absent_exact_reference_characters'] == ['馬']
    assert result['exclusions']['ambiguous_or_missing_main_uid'] == 1
    assert result['frequency_stratified_permutation']['iterations'] == 1000
    assert result['frequency_stratified_permutation']['observed'] == .5
    assert result['frequency_stratified_permutation']['one_sided_p_plus_one'] == 1.
    assert result['training_or_parameter_selection_performed'] is False


def test_no_gold_groups_is_explicitly_not_testable():
    result = frequency_permutation(np.zeros((0, 2)), np.array([], dtype=int), [], np.array([]))
    assert result['status'] == 'not_testable_no_scorable_groups'


def test_permutation_moves_main_group_labels_within_frequency_bins():
    result = frequency_permutation(np.eye(20), np.arange(20),
                                   [f'g{i}' for i in range(20)], np.full(20, 20.))
    assert result['bin_sizes'] == [2] * 10
    assert result['observed'] == 1.
    assert .45 < result['null_mean'] < .55
    assert result['one_sided_p_plus_one'] < .02
