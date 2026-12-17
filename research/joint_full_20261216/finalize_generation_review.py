"""Bind explicit per-output qualitative judgments to the observed generation artifact."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('D:/SLLL_V51/research/scale_monolingual_20261214')
parser = argparse.ArgumentParser()
parser.add_argument('--directory', type=Path, required=True)
parser.add_argument('--ratings', type=Path, required=True)
args = parser.parse_args()
source = args.directory/'denoising.json'
source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
generated = json.loads(source.read_text(encoding='utf-8'))
ratings = json.loads(args.ratings.read_text(encoding='utf-8'))
assert generated['status'] == 'complete'
assert ratings['observed_generation_sha256'] == source_sha
assert ratings['reviewer'] == 'assistant/model-assisted qualitative inspection; not human annotation'
count = generated['protocol']['requested_rows']
assert count == (32 if generated['protocol']['split'] == 'valid' else 100)
expected = {(i, mode) for i in range(count) for mode in ('normal', 'shared')}
assert {(r['index'], r['mode']) for r in generated['records']} == expected
assert len(generated['records']) == 2*count
assert set(ratings['judgments']) == {f'{i}:{mode}' for i, mode in expected}
rows = []
for row in generated['records']:
    key = f'{row["index"]}:{row["mode"]}'
    coherent, preserved, loop, reason = ratings['judgments'][key]
    assert all(type(value) is bool for value in (coherent, preserved, loop))
    assert isinstance(reason, str) and len(reason.strip()) >= 8
    if row['diagnostics']['non_EOS_at_limit']:
        assert loop, 'A decoder length-limit failure cannot be marked finished.'
    rows.append({'index': row['index'], 'mode': row['mode'],
                 'coherent_grammatical': coherent, 'visible_facts_preserved': preserved,
                 'loop_or_unfinished': loop, 'reason': reason,
                 'source_text_sha256': hashlib.sha256(row['text'].encode('utf-8')).hexdigest(),
                 'generated_text_sha256': hashlib.sha256(row['generated_text'].encode('utf-8')).hexdigest()})
protocol_path = BASE/'capability_protocol_v1.json'
assert hashlib.sha256(protocol_path.read_bytes()).hexdigest() == 'e506d0e2810f031135c69ee766948c40d29370f396549679935ab00cc5b390da'
gate = json.loads(protocol_path.read_text(encoding='utf-8'))['generation_gate']
summary = {}
for mode in ('normal', 'shared'):
    selected = [r for r in rows if r['mode'] == mode]
    item = {'rows': len(selected)}
    for name in ('coherent_grammatical', 'visible_facts_preserved', 'loop_or_unfinished'):
        item[name+'_count'] = sum(r[name] for r in selected)
        item[name+'_fraction'] = item[name+'_count']/len(selected)
    item['checks'] = {
        'coherence': item['coherent_grammatical_fraction'] >= gate['minimum_coherent_grammatical_fraction_each_route'],
        'visible_fidelity': item['visible_facts_preserved_fraction'] >= gate['minimum_visible_fact_preservation_fraction_each_route'],
        'termination': item['loop_or_unfinished_fraction'] <= gate['maximum_loop_or_unfinished_fraction_each_route']}
    item['pass'] = all(item['checks'].values())
    summary[mode] = item
record = {'status': 'complete', 'recorded_utc': datetime.now(timezone.utc).isoformat(),
          'reviewer': ratings['reviewer'], 'generation_file': str(source), 'generation_sha256': source_sha,
          'ratings_file': str(args.ratings), 'ratings_sha256': hashlib.sha256(args.ratings.read_bytes()).hexdigest(),
          'checkpoint_sha256': generated['verified_assets']['checkpoint']['sha256'],
          'language': generated['language'], 'split': generated['protocol']['split'],
          'summary_by_mode': summary, 'generation_gate_pass': all(s['pass'] for s in summary.values()),
          'rows': rows, 'literal_overlap_used_as_semantic_score': False,
          'limitations': 'Fixed small model-assisted sample, not human annotation or a universal language-competence certificate.'}
out = args.directory/'generation_review.json'
with out.open('x', encoding='utf-8') as stream:
    json.dump(record, stream, ensure_ascii=False, indent=2)
    stream.write('\n')
print(json.dumps({'summary_by_mode': summary, 'generation_gate_pass': record['generation_gate_pass'], 'out': str(out)}))
