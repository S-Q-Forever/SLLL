"""CPU regressions for independent-bone partitions and UID-only scoring."""
import json

import numpy as np

from research.oracle_same_domain import (
    FIXED_FIT, evaluate, identity, partition_records, score_direction,
)


def test_bone_partition_is_deterministic_and_keeps_duplicate_names_together():
    records = [{'RubbingName': str(i)} for i in range(30)] + [{'RubbingName': '4'}]
    partitions, names, skipped = partition_records(records)
    reversed_partitions, reversed_names, _ = partition_records(records[::-1])
    assert names == reversed_names
    assert not names[0] & names[1]
    assert sum(map(len, partitions)) == 31
    assert skipped == {}
    containing = [part for part in partitions if any(record['RubbingName'] == '4' for record in part)]
    assert len(containing) == 1
    assert sum(record['RubbingName'] == '4' for record in containing[0]) == 2
    assert [len(part) for part in partitions] == [len(part) for part in reversed_partitions]


def test_uid_scoring_ignores_row_identity_counts_missing_golds_and_penalizes_ties():
    scores = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.], [1., 1., 1.]])
    query = ['a', 'b', 'missing', 'c']
    candidate = ['b', 'a', 'c']
    first = score_direction(scores, query, candidate, 2026)
    second = score_direction(scores, query, candidate, 2027)
    assert first['candidate_coverage'] == .75
    assert first['all_query_types']['P@1'] == .5
    assert first['all_query_types']['P@5'] == .75
    assert np.isclose(first['all_query_types']['MRR'], (1 + 1 + 0 + 1 / 3) / 4)
    assert first['per_type'] == second['per_type']
    assert first['per_type'][2]['rank'] is None
    assert first['per_type'][3]['rank'] == 3


def test_frozen_fake_fit_evaluation_and_hash_validation(tmp_path):
    data, fit = tmp_path / 'data', tmp_path / 'fit'
    data.mkdir()
    fit.mkdir()

    def dump(path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    # Equal integer IDs deliberately represent different UIDs across sides.
    dump(data / 'sidecar.json', {'source': {'4': {'sub_uid': 'a'}, '5': {'sub_uid': 'b'}},
                                'target': {'4': {'sub_uid': 'b'}, '5': {'sub_uid': 'a'}}})
    for side in ('source', 'target'):
        dump(data / f'{side}_train.jsonl', {'input_ids': [2, 4, 5, 3]})
        dump(fit / f'{side}.words.json', {'tokens': [4, 5], 'counts': [25, 20], 'total_tokens': 45})
    vectors = np.eye(2, 64, dtype=np.float32)
    np.save(fit / 'source.npy', vectors)
    np.save(fit / 'target.npy', vectors[::-1])
    outputs = {name: identity(data / name) for name in ('source_train.jsonl', 'target_train.jsonl', 'sidecar.json')}
    dump(data / 'manifest.json', {'condition': 'fake', 'outputs': outputs, 'partition': {},
                                 'natural_overlap_uid_audit_only': {}})
    dump(fit / 'manifest.json', {'status': 'complete', 'config': FIXED_FIT,
                                 'source': outputs['source_train.jsonl'], 'target': outputs['target_train.jsonl'],
                                 'outputs': {name: identity(fit / name) for name in
                                             ('source.npy', 'target.npy', 'source.words.json', 'target.words.json')}})
    result = evaluate(fit, data)
    assert result['results']['cosine']['source_to_target']['all_query_types']['P@1'] == 1.
    assert result['results']['frequency_rank_control']['source_to_target']['all_query_types']['P@1'] == 0.
    (data / 'source_train.jsonl').write_text('changed', encoding='utf-8')
    import pytest
    with pytest.raises(ValueError, match='hash mismatch'):
        evaluate(fit, data)
