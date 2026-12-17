"""Boundary, order, provenance and opaque-label contract regressions."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import opaque_glyph_sequences as adapter

THRESHOLDS = {key: .8 for key in adapter.CONFIDENCES}


def unit(order, glyph=None, **updates):
    result = {'order': order, 'glyph_id': glyph or f'opaque-{order}', 'box_xywh': [order, 0, 5, 8],
              'confidence': .95, 'order_confidence': .95, 'detection_confidence': .95}
    result.update(updates)
    return result


def record(units):
    return {'source_id': 'bone-1', 'groups': [{'group_id': 'g-1', 'units': units}]}


def test_gaps_confidences_missing_unknown_and_order_never_create_false_neighbors():
    units = [unit(i) for i in range(18) if i != 2]
    units[4]['confidence'] = .1  # order 5
    units[7]['order_confidence'] = .1  # order 8
    units[10]['detection_confidence'] = .1  # order 11
    units[13]['unknown'] = True  # order 14
    units[16]['missing'] = True  # order 17
    fragments, counts = adapter.convert_records([record(units[::-1])], 'ocr_prediction', THRESHOLDS)
    orders = [[u['OrderNumber'] for u in f['units']] for f in fragments]
    assert orders == [[0, 1], [3, 4], [6, 7], [9, 10], [12, 13], [15, 16]]
    assert counts['low_confidence_boundary_positions'] == 3
    with pytest.raises(ValueError, match='No eligible'):
        adapter.convert_records([record([unit(0), unit(0), unit(1)])], 'ocr_prediction', THRESHOLDS)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), True, -.1, 1.1, None])
def test_confidences_are_explicit_finite_probabilities(bad):
    with pytest.raises(ValueError, match='finite'):
        adapter.convert_records([record([unit(0, confidence=bad), unit(1)])], 'ocr_prediction', THRESHOLDS)
    with pytest.raises(ValueError, match='explicit'):
        adapter.convert_records([record([unit(0), unit(1)])], 'ocr_prediction')


def test_output_contract_has_only_ids_and_spatial_provenance_no_readings(tmp_path):
    source, out = tmp_path / 'predictions.jsonl', tmp_path / 'out'
    item = record([unit(1), unit(0)])
    item['modern_reading'] = 'MUST_NOT_LEAK'
    item['groups'][0]['units'][0]['Label'] = 'MUST_NOT_LEAK'
    source.write_text(json.dumps(item), encoding='utf-8')
    manifest = adapter.run('ocr_prediction', out, source, seed=42, thresholds=THRESHOLDS)
    row = json.loads((out / 'train.jsonl').read_text())
    assert set(row) == {'input_ids'} and row['input_ids'][0] == 2 and row['input_ids'][-1] == 3
    assert all(token >= 4 for token in row['input_ids'][1:-1])
    provenance = json.loads((out / 'provenance.jsonl').read_text())
    assert [u['order'] for u in provenance['units']] == [0, 1]
    assert provenance['source_id'] == 'bone-1' and provenance['input_kind'] == 'ocr_prediction'
    assert manifest['rows'] == 1 and manifest['modern_reference_read'] is False
    assert all('MUST_NOT_LEAK' not in path.read_text(encoding='utf-8') for path in out.iterdir())
    with pytest.raises(FileExistsError):
        adapter.run('ocr_prediction', out, source, thresholds=THRESHOLDS)


def test_expert_projection_ignores_label_and_breaks_invalid_boxes():
    from collections import Counter
    chars = [{'OrderNumber': i, 'SubLabel': f'uid-{i}', 'Label': 'MUST_NOT_LEAK',
              'Position': '0,0,5,8' if i != 2 else 'bad', 'SeatFont': 0} for i in range(5)]
    raw = [{'RubbingName': 'bone', 'RecordUtilSentenceGroupVoList': [
        {'GroupCategory': 'InscriptionSentence1', 'RecordUtilOracleCharVoList': chars}]}]
    projected = list(adapter.expert_records(raw, Counter()))
    assert 'MUST_NOT_LEAK' not in json.dumps(projected)
    fragments, counts = adapter.convert_records(projected, 'expert_annotation')
    assert [[u['OrderNumber'] for u in f['units']] for f in fragments] == [[0, 1], [3, 4]]
    assert counts['invalid_box_boundary_positions'] == 1
    assert all(f['input_kind'] == 'expert_annotation' for f in fragments)


def frozen_mapping(path, tokens=None):
    payload = {'namespace': 'fixed-training-source', 'seed': 1042,
               'token_to_opaque_glyph': tokens or {'14': 'a', '27': 'b', '39': 'unused-training-glyph'},
               'contains_modern_readings': False}
    path.write_text(json.dumps(payload), encoding='utf-8')
    return payload


def test_frozen_mapping_preserves_ids_and_full_vocabulary_when_new_glyph_appears(tmp_path):
    mapping_path, source, out = tmp_path / 'mapping.json', tmp_path / 'input.jsonl', tmp_path / 'out'
    payload = frozen_mapping(mapping_path)
    source.write_text(json.dumps(record([unit(0, 'a'), unit(1, 'b'), unit(2, 'new-glyph'),
                                        unit(3, 'b'), unit(4, 'a')])), encoding='utf-8')
    manifest = adapter.run('ocr_prediction', out, source, seed=999, thresholds=THRESHOLDS, mapping_path=mapping_path)
    rows = [json.loads(line)['input_ids'] for line in (out / 'train.jsonl').read_text().splitlines()]
    assert rows == [[2, 14, 27, 3], [2, 27, 14, 3]]
    assert json.loads((out / 'opaque_mapping.json').read_text()) == payload
    assert manifest['anonymous_seed'] == 1042 and manifest['vocabulary_size'] == 3
    assert manifest['observed_vocabulary_size'] == 2 and manifest['vocabulary_fitted_on_this_input'] is False
    assert manifest['mapping_namespace'] == 'fixed-training-source'
    assert manifest['mapping_source']['sha256'] == adapter.identity(mapping_path)['sha256']
    assert manifest['cleaning']['frozen_vocabulary_oov_boundary_positions'] == 1


def test_frozen_oov_does_not_join_singletons_or_create_unknown_class():
    with pytest.raises(ValueError, match='No eligible'):
        adapter.convert_records([record([unit(0, 'a'), unit(1, 'oov'), unit(2, 'b')])],
                                'ocr_prediction', THRESHOLDS, {'a': 14, 'b': 27})


def test_mapping_rejects_special_duplicate_alias_and_duplicate_json_ids(tmp_path):
    path = tmp_path / 'mapping.json'
    for tokens in ({'3': 'a'}, {'04': 'a'}, {'4': 'a', '5': 'a'}, {'4': '<unk>'}, {'-4': 'a'}):
        frozen_mapping(path, tokens)
        with pytest.raises(ValueError):
            adapter.load_mapping(path)
    path.write_text('{"namespace":"n","seed":42,"contains_modern_readings":false,"token_to_opaque_glyph":{"4":"a","4":"b"}}')
    with pytest.raises(ValueError, match='Duplicate'):
        adapter.load_mapping(path)
    with pytest.raises(ValueError, match='only for OCR'):
        adapter.run('expert_annotation', tmp_path / 'expert', mapping_path=path)
