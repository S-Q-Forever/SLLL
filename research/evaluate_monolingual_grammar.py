"""Eval-only BLiMP/CLAMS with native V51 MLM PLL-word-l2r, never decoder scores."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.evaluate_original_generation import identity, load_tokenizer, tokenizer_special_ids
from research.evaluate_original_mlm import load_model, mlm_logits
from research.evaluate_scale_mlm import verify_assets
from scripts.train_v51 import pad

SEED = 20261214
TIE_TOLERANCE = 1e-8
WORD_POLICY = ('Original Unicode character offsets; maximal letters/numbers/marks/underscore runs, '
               'internal apostrophe or hyphen only between word characters; each other non-space '
               'character is its own punctuation unit. Whitespace-only BPE belongs to next unit '
               '(previous at sentence end). A token overlapping multiple units is excluded.')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def canonical(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def save_new(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def read_benchmarks(base):
    """Read only pinned local source files; never auto-download or train anything."""
    base = Path(base)
    manifest = json.loads((base / 'source_manifest.json').read_text(encoding='utf-8'))
    rows = []
    for source in sorted(manifest['sources'], key=lambda r: (r['benchmark'], r['relative_path'])):
        path = base / 'raw' / source['benchmark'] / source['relative_path']
        if identity(path)['sha256'] != source['sha256']:
            raise ValueError('Raw benchmark hash mismatch: ' + str(path))
        lines = [line for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        phenomenon = path.stem
        if source['benchmark'] == 'blimp':
            for line in lines:
                row = json.loads(line)
                if row['UID'] != phenomenon:
                    raise ValueError('BLiMP UID/file disagreement')
                rows.append({'id': 'blimp/' + phenomenon + '/' + str(row['pairID']),
                             'language': 'english', 'benchmark': 'blimp', 'phenomenon': phenomenon,
                             'category': row['linguistics_term'], 'good': row['sentence_good'],
                             'bad': row['sentence_bad']})
        elif source['benchmark'] == 'clams':
            if len(lines) % 2:
                raise ValueError('CLAMS must contain adjacent True/False pairs')
            for i in range(0, len(lines), 2):
                a, good = lines[i].split('\t', 1)
                b, bad = lines[i + 1].split('\t', 1)
                if (a, b) != ('True', 'False'):
                    raise ValueError('CLAMS pair order/labels changed')
                rows.append({'id': 'clams/' + phenomenon + '/' + str(i // 2),
                             'language': 'german', 'benchmark': 'clams', 'phenomenon': phenomenon,
                             'category': phenomenon, 'good': good, 'bad': bad})
        else:
            raise ValueError('Unknown benchmark')
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate benchmark IDs')
    return rows


def partition_rows(rows, seed=SEED, dev_count=20, final_count=50):
    """Rank by hash, select dev then final; exact sentences cannot cross splits."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['language'], row['phenomenon'])].append(row)
    ordered = {key: sorted(value, key=lambda r: digest([seed, r['id']])) for key, value in groups.items()}
    selections = {lang: {'dev': [], 'final': []} for lang in ('english', 'german')}
    seen = {lang: {'dev': set(), 'final': set()} for lang in selections}
    ids = set()
    coverage = []
    for split, wanted in [('dev', dev_count), ('final', final_count)]:
        for (lang, phenomenon), candidates in sorted(ordered.items()):
            chosen = 0
            for row in candidates:
                textkeys = {canonical(row['good']), canonical(row['bad'])}
                if row['id'] in ids or textkeys & (seen[lang]['dev'] | seen[lang]['final']):
                    continue
                selections[lang][split].append(row['id'])
                seen[lang][split].update(textkeys)
                ids.add(row['id'])
                chosen += 1
                if chosen == wanted:
                    break
            coverage.append({'language': lang, 'phenomenon': phenomenon, 'split': split,
                             'requested': wanted, 'selected': chosen, 'available_rows': len(candidates)})
    return {'seed': seed, 'algorithm': 'SHA256(seed,id) order; dev first; no canonical sentence reuse anywhere in selected dev/final of one language',
            'dev_per_phenomenon': dev_count, 'final_per_phenomenon': final_count,
            'ids': selections, 'selection_sha256': digest(selections), 'coverage': coverage,
            'template_isolation_claimed': False}


def prepare(base, seed=SEED):
    base = Path(base)
    rows = read_benchmarks(base)
    partition = partition_rows(rows, seed)
    partition.update(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                     source_manifest=identity(base / 'source_manifest.json'),
                     all_rows_sha256=digest(rows), evaluator=identity(__file__),
                     use='Evaluation-only; labels/text never used for training or tokenizer; all raw texts excluded by hash from training documents')
    # Row payloads remain separate from the frozen IDs so no model can affect sampling.
    for language in ('english', 'german'):
        path = base / language / 'pairs.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                if row['language'] == language:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        partition.setdefault('pairs_files', {})[language] = identity(path)
    save_new(base / 'split_manifest.json', partition)
    return partition


def word_spans(text):
    def core(char):
        return char == '_' or unicodedata.category(char)[0] in 'LNM'
    result = []
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        start = i
        if core(text[i]):
            i += 1
            while i < len(text):
                if core(text[i]):
                    i += 1
                elif text[i] in "'’‐‑-" and i + 1 < len(text) and core(text[i + 1]):
                    i += 2
                else:
                    break
        else:
            i += 1
        result.append((start, i))
    return result


def map_offsets(text, offsets):
    spans = word_spans(text)
    if not spans:
        raise ValueError('empty_text')
    groups = []
    for start, end in offsets:
        if not 0 <= start < end <= len(text):
            raise ValueError('invalid_or_zero_offset')
        overlaps = [i for i, (a, b) in enumerate(spans) if max(a, start) < min(b, end)]
        if len(overlaps) > 1:
            raise ValueError('token_crosses_multiple_word_units')
        if overlaps:
            groups.append(overlaps[0])
        elif text[start:end].isspace():
            groups.append(next((i for i, (a, _) in enumerate(spans) if a >= end), len(spans) - 1))
        else:
            raise ValueError('unmapped_nonspace_token')
    if groups != sorted(groups):
        raise ValueError('nonmonotonic_word_offsets')
    return spans, groups


def encode_sentence(tokenizer, text, max_len, special_ids=None):
    # Disable silent truncation/padding configured in a tokenizer JSON.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    encoded = tokenizer.encode(text, add_special_tokens=False)
    special = tokenizer_special_ids(tokenizer)[0] if special_ids is None else special_ids
    if not encoded.ids:
        raise ValueError('empty_tokenization')
    if any(token in special for token in encoded.ids):
        raise ValueError('unknown_or_special_content_token')
    if len(encoded.ids) + 2 > max_len:
        raise ValueError('over_checkpoint_max_len_no_truncation')
    spans, groups = map_offsets(text, encoded.offsets)
    return {'input_ids': [2] + encoded.ids + [3], 'offsets': encoded.offsets,
            'word_spans': spans, 'word_groups': groups, 'content_tokens': len(encoded.ids),
            'word_units': len(spans)}


def pll_cases(encoded):
    ids, groups = encoded['input_ids'], encoded['word_groups']
    cases = []
    for index, group in enumerate(groups):
        position = index + 1
        masked = list(ids)
        mask_positions = [j + 1 for j in range(index, len(groups)) if groups[j] == group]
        for p in mask_positions:
            masked[p] = 1
        cases.append({'input_ids': masked, 'position': position, 'target': ids[position],
                      'masked_positions': mask_positions})
    return cases


def score_encoded(model, language, encoded, bs=8, deadline=float('inf')):
    if bs <= 0:
        raise ValueError('bs must be positive')
    cases = pll_cases(encoded)
    values = []
    device = next(model.parameters()).device
    previous = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(cases), bs):
                if time.monotonic() > deadline:
                    raise TimeoutError('Grammar wall-time budget exhausted; no result file written')
                part = cases[start:start + bs]
                ids, _ = pad([c['input_ids'] for c in part])
                logits = mlm_logits(model, language, ids.to(device))
                positions = torch.tensor([c['position'] for c in part], device=device)
                target = torch.tensor([c['target'] for c in part], device=device)
                selected = logits[torch.arange(len(part), device=device), positions].float()
                values.extend(selected.log_softmax(-1).gather(1, target[:, None])[:, 0].cpu().tolist())
    finally:
        model.train(previous)
    return {'sum_pll': math.fsum(values), 'mean_token_pll_secondary': math.fsum(values) / len(values),
            'token_log_probs': values, 'content_tokens': len(values), 'word_units': encoded['word_units']}


def preference(good, bad, tolerance=TIE_TOLERANCE):
    delta = good - bad
    return 0.5 if abs(delta) <= tolerance else float(delta > 0)


def unigram_pll(encoded, counts):
    denominator = sum(counts[4:]) + len(counts) - 4
    return math.fsum(math.log((counts[t] + 1) / denominator) for t in encoded['input_ids'][1:-1])


def validate_unigram(cache, assets, vocab, max_len):
    counts = cache['counts']
    if len(counts) != vocab or any(type(c) is not int or c < 0 for c in counts):
        raise ValueError('Invalid native-token unigram counts')
    contract = cache.get('contract', {})
    trained = assets['checkpoint_train_fingerprint']
    if any(contract.get('train', {}).get(k) != trained[k] for k in ('sha256', 'bytes')):
        raise ValueError('Unigram training source does not match checkpoint training SHA256/bytes')
    if contract.get('vocab_size') != vocab or contract.get('max_len') != max_len:
        raise ValueError('Unigram vocabulary/length contract mismatch')
    if cache.get('tokenizer_sha256') not in (None, assets['tokenizer']['sha256']):
        raise ValueError('Unigram tokenizer hash mismatch')
    if sum(counts[4:]) <= 0 or any(counts[:4]):
        raise ValueError('Unigram requires nonempty content counts and zero special IDs 0..3')
    return counts


def sentence_clusters(rows):
    """Bootstrap exact-sentence connected components, not correlated sides of pairs."""
    parent = list(range(len(rows)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    owners = {}
    for i, row in enumerate(rows):
        for text in (row['good'], row['bad']):
            key = canonical(text)
            if key in owners:
                parent[find(i)] = find(owners[key])
            owners[key] = i
    result = defaultdict(list)
    for i in range(len(rows)):
        result[find(i)].append(i)
    return list(result.values())


def summarize(rows, key='preference', repetitions=1000, seed=SEED):
    if not rows:
        return {'pairs': 0, 'accuracy': None, 'ci95': None}
    groups = defaultdict(list)
    for row in rows:
        groups[row['phenomenon']].append(row)
    rng = np.random.default_rng(seed)
    per = {}
    samples = []
    sizes = []
    for name, part in sorted(groups.items()):
        values = np.array([r[key] for r in part], dtype=float)
        clusters = sentence_clusters(part)
        sums = np.array([values[c].sum() for c in clusters])
        counts = np.array([len(c) for c in clusters])
        draws = rng.integers(len(clusters), size=(repetitions, len(clusters)))
        boot = sums[draws].sum(1) / counts[draws].sum(1)
        samples.append(boot)
        sizes.append(len(part))
        per[name] = {'pairs': len(part), 'accuracy': float(values.mean()),
                     'ties': int(np.count_nonzero(values == 0.5)), 'clusters': len(clusters),
                     'ci95': np.quantile(boot, [.025, .975]).tolist()}
    boot_array = np.stack(samples)
    overall = np.average(boot_array, axis=0, weights=sizes)
    # Hierarchical macro CI: generator/phenomenon families are resampled too.
    family_draws = rng.integers(len(samples), size=(repetitions, len(samples)))
    macro = boot_array[family_draws, np.arange(repetitions)[:, None]].mean(axis=1)
    return {'pairs': len(rows), 'accuracy': float(np.mean([r[key] for r in rows])),
            'ties': sum(r[key] == .5 for r in rows), 'ci95': np.quantile(overall, [.025, .975]).tolist(),
            'macro_phenomenon_accuracy': float(np.mean([p['accuracy'] for p in per.values()])),
            'macro_ci95': np.quantile(macro, [.025, .975]).tolist(), 'per_phenomenon': per,
            'bootstrap': {'seed': seed, 'repetitions': repetitions, 'unit': 'Per-phenomenon exact-sentence components; micro stratified by phenomenon; macro additionally resamples generator/phenomenon families',
                          'limitation': 'Latent grammar-template dependence is not eliminated; CIs are conditional diagnostic intervals, not population general-language guarantees.'}}


def paired_comparison(rows, repetitions=1000):
    pairs = [{**row, 'paired_difference': row['preference'] - row['unigram_preference']} for row in rows]
    summary = summarize(pairs, 'paired_difference', repetitions)
    def rename(item):
        if not isinstance(item, dict):
            return item
        names = {'accuracy': 'model_minus_unigram', 'macro_phenomenon_accuracy': 'macro_model_minus_unigram',
                 'ties': 'difference_exactly_half'}
        return {names.get(key, key): rename(value) for key, value in item.items() if key != 'ties'}
    return rename(summary)


def evaluate(args):
    start = time.monotonic()
    if args.device not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if min(args.bs, args.max_seconds, args.bootstrap) <= 0:
        raise ValueError('bs, max-seconds and bootstrap must be positive')
    out = Path(args.out)
    if out.exists():
        raise FileExistsError('Choose a new output; existing evidence is preserved')
    torch.set_num_threads(4)
    base = Path(args.benchmark_dir)
    manifest = json.loads((base / 'split_manifest.json').read_text(encoding='utf-8'))
    if identity(base / 'source_manifest.json')['sha256'] != manifest['source_manifest']['sha256']:
        raise ValueError('Source manifest changed after split freeze')
    pairs_path = base / args.lang / 'pairs.jsonl'
    if identity(pairs_path)['sha256'] != manifest['pairs_files'][args.lang]['sha256']:
        raise ValueError('Frozen benchmark pairs hash mismatch')
    if digest(manifest['ids']) != manifest['selection_sha256']:
        raise ValueError('Frozen split ID hash mismatch')
    rows = [json.loads(line) for line in pairs_path.read_text(encoding='utf-8').splitlines()]
    if args.split != 'all':
        selected = set(manifest['ids'][args.lang][args.split])
        rows = [row for row in rows if row['id'] in selected]
        if len(rows) != len(selected):
            raise ValueError('Missing or duplicate selected IDs')
    assets = verify_assets(args.ckpt, args.lang, args.data_manifest, args.tokenizer)
    model, checkpoint = load_model(args.ckpt, args.device)
    tok_id = assets['tokenizer']
    if args.expected_tokenizer_sha256 and tok_id['sha256'] != args.expected_tokenizer_sha256.lower():
        raise ValueError('Tokenizer hash differs from explicit expected training tokenizer hash')
    tokenizer = load_tokenizer(args.tokenizer, model.cfg.vocabs[args.lang])
    special_ids = tokenizer_special_ids(tokenizer)[0]
    counts = None
    baseline_identity = None
    if args.unigram_cache:
        cache = json.loads(Path(args.unigram_cache).read_text(encoding='utf-8'))
        counts = validate_unigram(cache, assets, model.cfg.vocabs[args.lang], model.cfg.max_len)
        baseline_identity = identity(args.unigram_cache)
    output_rows, exclusions = [], []
    deadline = start + args.max_seconds
    for row in rows:
        try:
            good = encode_sentence(tokenizer, row['good'], model.cfg.max_len, special_ids)
            bad = encode_sentence(tokenizer, row['bad'], model.cfg.max_len, special_ids)
        except ValueError as exc:
            exclusions.append({'id': row['id'], 'phenomenon': row['phenomenon'], 'reason': str(exc)})
            continue
        a = score_encoded(model, args.lang, good, args.bs, deadline)
        b = score_encoded(model, args.lang, bad, args.bs, deadline)
        result = {**row, 'good_score': a, 'bad_score': b, 'sum_pll_difference': a['sum_pll'] - b['sum_pll'],
                  'preference': preference(a['sum_pll'], b['sum_pll']),
                  'bpe_length_equal': good['content_tokens'] == bad['content_tokens'],
                  'word_unit_length_equal': good['word_units'] == bad['word_units'],
                  'good_encoding': good, 'bad_encoding': bad}
        if counts is not None:
            ga, gb = unigram_pll(good, counts), unigram_pll(bad, counts)
            result.update(unigram_good_sum=ga, unigram_bad_sum=gb,
                          unigram_preference=preference(ga, gb))
        output_rows.append(result)
    summaries = {'all': summarize(output_rows, repetitions=args.bootstrap)}
    for name, equal in [('equal_bpe_length', True), ('unequal_bpe_length', False)]:
        summaries[name] = summarize([r for r in output_rows if r['bpe_length_equal'] == equal], repetitions=args.bootstrap)
    baseline = None if counts is None else {name: summarize(part, 'unigram_preference', args.bootstrap) for name, part in
        [('all', output_rows), ('equal_bpe_length', [r for r in output_rows if r['bpe_length_equal']]),
         ('unequal_bpe_length', [r for r in output_rows if not r['bpe_length_equal']])]}
    paired = None if counts is None else {name: paired_comparison(part, args.bootstrap) for name, part in
        [('all', output_rows), ('equal_bpe_length', [r for r in output_rows if r['bpe_length_equal']]),
         ('unequal_bpe_length', [r for r in output_rows if not r['bpe_length_equal']])]}
    if identity(args.ckpt)['sha256'] != assets['checkpoint']['sha256']:
        raise ValueError('Checkpoint changed during grammar evaluation')
    if time.monotonic() > deadline:
        raise TimeoutError('Grammar wall-time budget exhausted; no result file written')
    result = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'language': args.lang, 'split': args.split, 'checkpoint': checkpoint,
              'inputs': {'checkpoint': identity(args.ckpt), 'tokenizer': tok_id,
                         'expected_tokenizer_sha256': args.expected_tokenizer_sha256,
                         'tokenizer_binding': 'Verified checkpoint training-source SHA256/bytes -> data manifest -> tokenizer SHA256; explicit expected hash is optional extra check.',
                         'split_manifest': identity(base / 'split_manifest.json'), 'unigram_cache': baseline_identity},
              'asset_verification': assets,
              'scoring': {'name': 'PLL-word-l2r', 'primary': 'sum of log probabilities of each content BPE with target and same-word BPEs to its right masked',
                          'word_policy': WORD_POLICY, 'tie_absolute_tolerance': TIE_TOLERANCE, 'tie_credit': .5,
                          'BOS_EOS_PAD_scored': False, 'length_normalized_score_primary': False,
                          'external_models': False, 'decoder_called': False, 'weights_updated': False},
              'coverage': {'requested_pairs': len(rows), 'scored_pairs': len(output_rows),
                           'excluded_pairs': len(exclusions), 'reasons': dict(Counter(r['reason'] for r in exclusions)),
                           'requested_per_phenomenon': dict(Counter(r['phenomenon'] for r in rows)),
                           'scored_per_phenomenon': dict(Counter(r['phenomenon'] for r in output_rows))},
              'metrics': summaries, 'unigram_metrics': baseline, 'paired_model_minus_unigram': paired,
              'baseline_status': 'complete' if counts is not None else 'pending_no_unigram_cache_supplied',
              'capability_gate_evaluated': False,
              'rows': output_rows, 'exclusions': exclusions,
              'runtime': {'device': args.device, 'threads': torch.get_num_threads(), 'batch_size': args.bs,
                          'elapsed_seconds': time.monotonic() - start},
              'source_files': {'evaluator': identity(__file__), 'native_mlm': identity(ROOT / 'research/evaluate_original_mlm.py'),
                               'asset_verifier': identity(ROOT / 'research/evaluate_scale_mlm.py'),
                               'model': identity(ROOT / 'slll/model_v51.py')},
              'limitations': ['Grammar diagnostic, not translation accuracy or proof of general language competence.',
                              'Sum PLL is a pseudo-score, not an autoregressive normalized sentence probability.',
                              'Dev/final exact sentences are disjoint, but generator/template independence is not claimed.',
                              'Unknown, ambiguous-offset and overlength pairs are excluded transparently; no truncation or model-based selection.',
                              'Unigram baseline is evaluation-only; absence is explicit when no cache is supplied.']}
    save_new(out, result)
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest='command', required=True)
    prepare_parser = commands.add_parser('prepare', help='Freeze IDs from already pinned local raw sources')
    prepare_parser.add_argument('--benchmark-dir', required=True)
    prepare_parser.add_argument('--seed', type=int, default=SEED)
    score_parser = commands.add_parser('evaluate', help='Native-MLM grammar scoring; CUDA scheduling belongs to the campaign runner')
    for flag in ('ckpt', 'tokenizer', 'data-manifest', 'benchmark-dir', 'out'):
        score_parser.add_argument('--' + flag, required=True)
    score_parser.add_argument('--expected-tokenizer-sha256')
    score_parser.add_argument('--lang', choices=['english', 'german'], required=True)
    score_parser.add_argument('--split', choices=['dev', 'final', 'all'], default='dev')
    score_parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    score_parser.add_argument('--bs', type=int, default=8)
    score_parser.add_argument('--bootstrap', type=int, default=1000)
    score_parser.add_argument('--max-seconds', type=float, default=3600)
    score_parser.add_argument('--unigram-cache')
    return ap


if __name__ == '__main__':
    args = parser().parse_args()
    result = prepare(args.benchmark_dir, args.seed) if args.command == 'prepare' else evaluate(args)
    print(json.dumps({'command': args.command, 'selection_sha256': result.get('selection_sha256'),
                      'coverage': result.get('coverage'), 'out': getattr(args, 'out', None)}, ensure_ascii=False))
