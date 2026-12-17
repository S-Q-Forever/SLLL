"""Read-only numerical capability checks; qualitative generation remains separate."""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path('D:/SLLL_V51/research/scale_monolingual_20261214')
parser = argparse.ArgumentParser()
parser.add_argument('--directory', type=Path, required=True)
parser.add_argument('--out', type=Path)
args = parser.parse_args()

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

protocol_path = BASE/'capability_protocol_v1.json'
assert hashlib.sha256(protocol_path.read_bytes()).hexdigest() == 'e506d0e2810f031135c69ee766948c40d29370f396549679935ab00cc5b390da'
protocol = read(protocol_path)
mlm, grammar = read(args.directory/'mlm.json'), read(args.directory/'grammar.json')
assert mlm['verified_assets']['checkpoint']['sha256'] == grammar['asset_verification']['checkpoint']['sha256']
assert mlm['language'] == grammar['language']
assert (mlm['split'], grammar['split']) in (('valid', 'dev'), ('test', 'final'))
assert mlm['masking']['rows'] == mlm['masking']['requested_rows'] == 5000
assert grammar['baseline_status'] == 'complete'

normal = mlm['conditions']['normal']['summary']
shuffle = mlm['conditions']['visible_content_shuffle']['summary']
unigram = mlm['baselines']['unigram']['summary']
mg = protocol['mlm_gate']
mc = {
    'relative_CE': mlm['relative_CE_to_unigram'] <= mg['maximum_trained_CE_divided_by_unigram_CE'],
    'order_sensitivity': shuffle['token_CE']-normal['token_CE'] >= mg['minimum_shuffled_CE_minus_normal_CE_nats_per_target'],
    'unigram_CI_positive': mlm['paired_comparisons']['unigram_minus_normal']['ci95_percentile'][0] > 0,
    'shuffle_CI_positive': mlm['paired_comparisons']['shuffle_minus_normal']['ci95_percentile'][0] > 0,
}
overall = grammar['metrics']['all']
matched = grammar['metrics']['equal_bpe_length']
coverage = grammar['coverage']['scored_pairs']/grammar['coverage']['requested_pairs']
phenomena = len(grammar['coverage']['requested_per_phenomenon'])
above = sum(p['accuracy'] > .5 for p in overall['per_phenomenon'].values())
gg = protocol['grammar_gate']
gc = {
    'coverage': coverage >= gg['minimum_requested_pair_coverage'],
    'macro_accuracy': overall['macro_phenomenon_accuracy'] >= gg['minimum_phenomenon_macro_accuracy'],
    'phenomena_above_chance': above/phenomena >= gg['minimum_fraction_of_phenomena_above_0_5'],
    'macro_CI_above_chance': overall['macro_ci95'][0] > .5,
    'paired_macro_CI_positive': grammar['paired_model_minus_unigram']['all']['macro_ci95'][0] > 0,
    'equal_length_macro_CI_above_chance_when_n_ge_100': matched['pairs'] < 100 or matched['macro_ci95'][0] > .5,
}
result = {
    'language': mlm['language'], 'split': mlm['split'], 'step': mlm['verified_assets']['checkpoint_step'],
    'MLM': {'normal': normal, 'unigram': unigram, 'shuffle': shuffle,
            'relative_CE_to_unigram': mlm['relative_CE_to_unigram'],
            'paired_comparisons': mlm['paired_comparisons'], 'checks': mc, 'pass': all(mc.values())},
    'grammar': {'coverage': coverage, 'pairs': overall['pairs'],
                'macro_accuracy': overall['macro_phenomenon_accuracy'], 'macro_ci95': overall['macro_ci95'],
                'phenomena_above_chance': above, 'requested_phenomena': phenomena,
                'unigram_macro': grammar['unigram_metrics']['all']['macro_phenomenon_accuracy'],
                'paired_macro_gain': grammar['paired_model_minus_unigram']['all']['macro_model_minus_unigram'],
                'paired_macro_ci95': grammar['paired_model_minus_unigram']['all']['macro_ci95'],
                'equal_bpe_pairs': matched['pairs'], 'equal_bpe_accuracy': matched['accuracy'],
                'equal_bpe_micro_ci95': matched['ci95'], 'equal_bpe_macro_ci95': matched.get('macro_ci95'),
                'checks': gc, 'pass': all(gc.values())},
    'generation_review_required': True, 'automatic_promotion': False,
    'equal_length_interval_interpretation': 'Use phenomenon macro CI consistently with overall grammar gate; micro CI is also reported.'
}
result['source_artifacts'] = {name: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    for name, path in [('protocol', protocol_path), ('mlm', args.directory/'mlm.json'),
                       ('grammar', args.directory/'grammar.json'), ('summarizer', Path(__file__))]}
if args.out:
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
print(json.dumps(result, ensure_ascii=False))
