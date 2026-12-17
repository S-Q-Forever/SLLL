"""Convert expert annotations or OCR predictions into opaque integer sequences.

OCR JSONL: one {source_id, groups:[{group_id, units:[{order, glyph_id,
box_xywh, confidence, order_confidence, detection_confidence, missing?,
unknown?, break_before?}]}]} per bone. All three confidence thresholds are
required explicitly. Unknown IDs are null or marked unknown, never one shared
unknown content token. Expert mode reads only the fixed OBIMD annotation file.
Held-out/test/inference predictions must use --mapping from training: fitting a
new vocabulary on test inputs is not a valid evaluation protocol. Without a
mapping, this command builds a training vocabulary only.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.prepare_oracle_pilot import anonymous_ids, identity, split_inscription_group

EXPERT_PATH = ROOT / 'research/oracle_20261214/raw/obimd_data.json'
CONFIDENCES = ('confidence', 'order_confidence', 'detection_confidence')
RESERVED_UNKNOWN = {'unk', 'unknown', '<unk>', '[unk]', '?'}


def valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(value) in (int, float) and math.isfinite(value) for value in box)
            and box[0] >= 0 and box[1] >= 0 and box[2] > 0 and box[3] > 0)


def confidence(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be a finite number in [0,1]')
    return float(value)


def nonempty(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f'{name} must be a nonempty, whitespace-clean string')
    return value


def expert_records(records, counts):
    """Project only opaque IDs and spatial metadata; never access Label/reference."""
    if not isinstance(records, list):
        raise ValueError('Expert annotation root must be a list')
    for record in records:
        if not isinstance(record, dict):
            counts['invalid_expert_records'] += 1
            continue
        source = record.get('RubbingName')
        groups = record.get('RecordUtilSentenceGroupVoList')
        if not isinstance(source, str) or not source or source != source.strip() or not isinstance(groups, list):
            counts['invalid_expert_records'] += 1
            continue
        converted = []
        for group_index, group in enumerate(groups):
            if not isinstance(group, dict):
                counts['invalid_expert_groups'] += 1
                continue
            category = group.get('GroupCategory')
            if not isinstance(category, str) or not category.startswith('InscriptionSentence'):
                counts['excluded_non_inscription_groups'] += 1
                continue
            characters = group.get('RecordUtilOracleCharVoList')
            if not isinstance(characters, list):
                counts['invalid_expert_groups'] += 1
                continue
            units = []
            for char in characters:
                if not isinstance(char, dict):
                    units.append({'order': None, 'glyph_id': None, 'box_xywh': None})
                    continue
                try:
                    box = [int(value) for value in char.get('Position', '').split(',')]
                except (ValueError, AttributeError):
                    box = None
                seat = char.get('SeatFont')
                units.append({'order': char.get('OrderNumber'), 'glyph_id': char.get('SubLabel'),
                              'box_xywh': box, 'missing': type(seat) is not int or seat != 0})
            converted.append({'group_id': f'{group_index}:{category}', 'units': units})
        yield {'source_id': source, 'groups': converted}


def load_mapping(path):
    """Read a frozen opaque-only codebook, rejecting aliases and special IDs."""
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate mapping JSON key: {key}')
            result[key] = value
        return result

    payload = json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique_object)
    fields = {'namespace', 'seed', 'token_to_opaque_glyph', 'contains_modern_readings'}
    if not isinstance(payload, dict) or set(payload) != fields or payload['contains_modern_readings'] is not False:
        raise ValueError('Mapping must use the opaque-only codebook contract')
    nonempty(payload['namespace'], 'mapping namespace')
    if type(payload['seed']) is not int or payload['seed'] < 0:
        raise ValueError('Mapping seed must be a nonnegative integer')
    tokens = payload['token_to_opaque_glyph']
    if not isinstance(tokens, dict) or not tokens:
        raise ValueError('Mapping must contain a nonempty integer codebook')
    reverse = {}
    for token, glyph in tokens.items():
        if not isinstance(token, str) or not token.isascii() or not token.isdecimal():
            raise ValueError('Mapping IDs must be canonical integer strings')
        number = int(token)
        if str(number) != token or number < 4 or number >= 2 ** 63:
            raise ValueError('Mapping content IDs must be >=4, below 2**63, and canonical')
        nonempty(glyph, 'opaque glyph ID')
        if glyph.casefold() in RESERVED_UNKNOWN or glyph in reverse:
            raise ValueError('Mapping cannot contain shared unknown IDs or duplicate glyph aliases')
        reverse[glyph] = number
    return payload, reverse


def convert_records(records, input_kind, thresholds=None, allowed_glyphs=None):
    if input_kind not in ('expert_annotation', 'ocr_prediction'):
        raise ValueError('Unknown input_kind')
    if input_kind == 'ocr_prediction':
        if thresholds is None or set(thresholds) != set(CONFIDENCES):
            raise ValueError('OCR predictions require all three explicit thresholds')
        thresholds = {key: confidence(value, key + ' threshold') for key, value in thresholds.items()}
    elif thresholds is not None:
        raise ValueError('Expert annotations have no model confidence thresholds')
    counts, seen, fragments = Counter(), set(), []
    for record in records:
        counts['records_seen'] += 1
        if not isinstance(record, dict):
            raise ValueError('Each input record must be an object')
        source = nonempty(record.get('source_id'), 'source_id')
        if source in seen:
            counts['duplicate_source_records_skipped'] += 1
            continue
        seen.add(source)
        groups = record.get('groups')
        if not isinstance(groups, list):
            raise ValueError('groups must be a list')
        group_seen = set()
        for group in groups:
            if not isinstance(group, dict):
                raise ValueError('Each group must be an object')
            group_id = nonempty(group.get('group_id'), 'group_id')
            if group_id in group_seen:
                raise ValueError('Duplicate group_id within one source')
            group_seen.add(group_id)
            units = group.get('units')
            if not isinstance(units, list):
                raise ValueError('units must be a list')
            counts['groups_seen'] += 1
            normalized = []
            for unit in units:
                if not isinstance(unit, dict):
                    raise ValueError('Each unit must be an object')
                counts['units_seen'] += 1
                for flag in ('missing', 'unknown', 'break_before'):
                    if flag in unit and type(unit[flag]) is not bool:
                        raise ValueError(f'{flag} must be boolean')
                glyph, box = unit.get('glyph_id'), unit.get('box_xywh')
                unavailable = unit.get('missing', False) or unit.get('unknown', False)
                if allowed_glyphs is not None and (not isinstance(glyph, str) or glyph not in allowed_glyphs):
                    unavailable = True
                    counts['frozen_vocabulary_oov_boundary_positions'] += 1
                if unavailable:
                    counts['explicit_unknown_or_missing_positions'] += 1
                if isinstance(glyph, str) and glyph.casefold() in RESERVED_UNKNOWN:
                    unavailable = True
                    counts['reserved_unknown_positions'] += 1
                if not valid_box(box):
                    unavailable = True
                    counts['invalid_box_boundary_positions'] += 1
                provenance = {'order': unit.get('order'), 'box_xywh': box,
                              'break_before': unit.get('break_before', False)}
                if input_kind == 'ocr_prediction':
                    values = {key: confidence(unit.get(key), key) for key in CONFIDENCES}
                    provenance.update(values)
                    if any(values[key] < thresholds[key] for key in CONFIDENCES):
                        unavailable = True
                        counts['low_confidence_boundary_positions'] += 1
                normalized.append({'OrderNumber': unit.get('order'), 'SubLabel': None if unavailable else glyph,
                                   'SeatFont': int(unavailable), '_provenance': provenance})
            # Validate the complete group before honoring explicit segment breaks.
            orders = [unit['OrderNumber'] for unit in normalized]
            if any(type(order) is not int or order < 0 for order in orders) or len(set(orders)) != len(orders):
                counts['invalid_or_duplicate_order_groups_skipped'] += 1
                continue
            normalized.sort(key=lambda unit: unit['OrderNumber'])
            chunks, current = [], []
            for unit in normalized:
                if unit['_provenance']['break_before'] and current:
                    chunks.append(current)
                    current = []
                    counts['explicit_break_boundaries'] += 1
                current.append(unit)
            if current:
                chunks.append(current)
            for chunk in chunks:
                retained, cleaning = split_inscription_group(chunk)
                counts.update(cleaning)
                for fragment in retained:
                    fragments.append({'source_id': source, 'group_id': group_id, 'input_kind': input_kind,
                                      'units': fragment})
    counts['unique_sources_seen'] = len(seen)
    if not fragments:
        raise ValueError('No eligible sequences of at least two units remain')
    return fragments, counts


def run(input_kind, out, input_path=None, seed=42, thresholds=None, mapping_path=None):
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite: {out}')
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    fixed_payload, fixed_mapping, mapping_source = None, None, None
    if mapping_path is not None:
        if input_kind != 'ocr_prediction':
            raise ValueError('--mapping is accepted only for OCR predictions')
        fixed_payload, fixed_mapping = load_mapping(mapping_path)
        mapping_source = identity(mapping_path)
    expert_counts = Counter()
    if input_kind == 'expert_annotation':
        if input_path is not None:
            raise ValueError('Expert mode uses the fixed OBIMD annotation path only')
        source = EXPERT_PATH
        records = expert_records(json.loads(source.read_text(encoding='utf-8-sig')), expert_counts)
    else:
        if input_path is None:
            raise ValueError('OCR prediction mode requires --input')
        source = Path(input_path).resolve()
        with source.open(encoding='utf-8-sig') as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    fragments, counts = convert_records(records, input_kind, thresholds, fixed_mapping)
    counts.update(expert_counts)
    mapping = fixed_mapping if fixed_mapping is not None else anonymous_ids(
        (unit['SubLabel'] for fragment in fragments for unit in fragment['units']), seed)
    out.mkdir(parents=True)
    frequencies, lengths = Counter(), Counter()
    with (out / 'train.jsonl').open('x', encoding='utf-8') as training, (out / 'provenance.jsonl').open('x', encoding='utf-8') as provenance:
        for row, fragment in enumerate(fragments):
            ids = [mapping[unit['SubLabel']] for unit in fragment['units']]
            frequencies.update(ids)
            lengths[len(ids)] += 1
            training.write(json.dumps({'input_ids': [2] + ids + [3]}) + '\n')
            meta = {key: fragment[key] for key in ('source_id', 'group_id', 'input_kind')}
            meta.update({'row': row, 'content_token_ids': ids,
                         'units': [unit['_provenance'] for unit in fragment['units']]})
            provenance.write(json.dumps(meta, ensure_ascii=False, allow_nan=False) + '\n')
    def save(name, value):
        with (out / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    mapping_payload = fixed_payload if fixed_payload is not None else {
        'namespace': identity(source)['sha256'], 'seed': seed,
        'token_to_opaque_glyph': {str(token): glyph for glyph, token in mapping.items()},
        'contains_modern_readings': False}
    save('opaque_mapping.json', mapping_payload)
    manifest = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'input_kind': input_kind, 'source': identity(source), 'implementation': identity(__file__),
                'split_helper': identity(ROOT / 'research/prepare_oracle_pilot.py'),
                'confidence_thresholds': thresholds, 'anonymous_seed': seed, 'special_ids': {'PAD': 0, 'MASK': 1, 'BOS': 2, 'EOS': 3},
                'rows': len(fragments), 'content_tokens': sum(frequencies.values()), 'vocabulary_size': len(mapping),
                'length_histogram': dict(sorted(lengths.items())), 'frequencies': dict(sorted(frequencies.items())),
                'cleaning': dict(counts), 'modern_reference_read': False, 'main_Label_used': False,
                'sequence_rules': 'Only >=2 contiguous valid units; gaps, missing/unknown, invalid boxes, explicit breaks and low confidence split context; duplicate/invalid orders reject whole group.',
                'expert_input_disclosure': 'Supplied expert glyph classes, groups and reading orders; no OCR inference.' if input_kind == 'expert_annotation' else None,
                'outputs': {name: identity(out / name) for name in ('train.jsonl', 'provenance.jsonl', 'opaque_mapping.json')}}
    if input_kind == 'ocr_prediction':
        manifest.update({'mapping_source': mapping_source, 'mapping_namespace': mapping_payload['namespace'],
                         'anonymous_seed': mapping_payload['seed'], 'observed_vocabulary_size': len(frequencies),
                         'vocabulary_fitted_on_this_input': fixed_mapping is None,
                         'vocabulary_usage': 'training-vocabulary construction only' if fixed_mapping is None else 'frozen codebook; no new IDs; OOV cuts context',
                         'evaluation_contract': 'Held-out/test/inference inputs must supply a previously frozen training --mapping; never fit vocabulary on test.'})
    save('manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-kind', choices=['expert_annotation', 'ocr_prediction'], required=True)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--mapping', type=Path, help='Frozen training opaque_mapping.json; required for held-out/test/inference OCR predictions. --seed does not alter a frozen mapping.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    for name in CONFIDENCES:
        parser.add_argument('--min-' + name.replace('_', '-'), type=float)
    args = parser.parse_args()
    values = {key: getattr(args, 'min_' + key) for key in CONFIDENCES}
    thresholds = values if any(value is not None for value in values.values()) else None
    result = run(args.input_kind, args.out, args.input, args.seed, thresholds, args.mapping)
    print(json.dumps({key: result[key] for key in ('input_kind', 'rows', 'content_tokens', 'vocabulary_size', 'cleaning')}, indent=2))


if __name__ == '__main__':
    main()
