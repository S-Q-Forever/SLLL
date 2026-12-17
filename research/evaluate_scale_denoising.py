"""Fixed-mask free generation with the original V51, never a gold prefix."""
import argparse
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from scripts.train_v51 import mk
from research.evaluate_original_generation import (
    generate_sample, identity, load_original, load_tokenizer,
    output_diagnostics, read_rows, tokenizer_special_ids,
)


def prepare_rows(rows, tokenizer, max_len):
    prepared = []
    for index, row in enumerate(rows):
        full_content = tokenizer.encode(row['text'], add_special_tokens=False).ids
        expected = [2] + full_content[:250] + [3]
        if expected != row['input_ids']:
            raise ValueError('Evaluation row does not match its frozen tokenizer and 250-token cap')
        ids = expected if len(expected) <= max_len else expected[:max_len-1] + [3]
        masked, targets = mk(torch.tensor(ids), random.Random(20261214 + index))
        masked_ids, labels = masked.tolist(), targets.tolist()
        positions = [i for i, token in enumerate(labels) if token != -100]
        if not positions or any(masked_ids[i] != 1 or ids[i] < 4 for i in positions):
            raise AssertionError('Invalid original mask')
        if any(masked_ids[i] != token for i, token in enumerate(ids) if i not in positions):
            raise AssertionError('Mask altered visible content')
        prepared.append({'index': index, 'source_group_id': row.get('source_group_id'),
            'text': row['text'], 'input_ids': ids, 'masked_ids': masked_ids,
            'labels': labels, 'positions': positions, 'seed': 20261214 + index,
            'full_content_tokens': len(full_content), 'model_content_tokens': len(ids)-2,
            'truncated': len(full_content) > len(ids)-2})
    return prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'manifest', 'tokenizer', 'input', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--language', choices=('english', 'german'), required=True)
    parser.add_argument('--split', choices=('valid', 'test'), required=True)
    parser.add_argument('--limit', type=int, default=32)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--max-seconds', type=float, default=600)
    args = parser.parse_args(argv)
    if args.limit <= 0 or args.max_seconds <= 0:
        raise ValueError('Positive sample and time budgets are required')
    if args.out.exists():
        raise FileExistsError(args.out)
    from research.evaluate_scale_mlm import verify_assets
    start = time.monotonic()
    deadline = start + args.max_seconds
    torch.set_num_threads(4)
    assets = verify_assets(args.checkpoint, args.language, args.manifest,
                           args.tokenizer, eval_path=args.input, split=args.split)
    model, checkpoint_info = load_original(args.checkpoint, args.device, 'sinusoidal')
    tokenizer = load_tokenizer(args.tokenizer, model.cfg.vocabs[args.language])
    tokenizer.no_truncation()
    tokenizer.no_padding()
    rows = prepare_rows(read_rows(args.input, args.limit), tokenizer, model.cfg.max_len)
    if len(rows) != args.limit:
        raise ValueError('Not enough fixed evaluation rows')
    specials, unknown = tokenizer_special_ids(tokenizer)
    mask_bytes = json.dumps([{'index': r['index'], 'masked_ids': r['masked_ids'], 'targets': r['labels']}
                            for r in rows], sort_keys=True, separators=(',', ':')).encode('utf-8')
    result = {'schema_version': 1, 'status': 'running', 'language': args.language,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'verified_assets': assets,
        'checkpoint_info': checkpoint_info,
        'inputs': {'checkpoint': identity(args.checkpoint), 'evaluation': identity(args.input),
                   'tokenizer': identity(args.tokenizer)},
        'implementation': {name: identity(ROOT/name) for name in (
            'research/evaluate_scale_denoising.py', 'research/evaluate_original_generation.py',
            'scripts/train_v51.py', 'slll/model_v51.py')},
        'protocol': {'split': args.split, 'requested_rows': args.limit,
            'selection': 'first fixed source-rank rows, no replacement',
            'mask_seed': '20261214+zero_based_row_index', 'mask_function': 'original train_v51.mk',
            'mask_sha256': hashlib.sha256(mask_bytes).hexdigest(),
            'encoder_input': 'masked source only', 'decoder_prompt_ids': [2],
            'modes': ['normal', 'shared'], 'max_new_tokens': 255,
            'gold_prefix_or_reference_used_by_generation': False,
            'weights_updated': False, 'external_models_loaded': False,
            'semantic_review': 'pending, model-assisted rubric separately; not human annotations'},
        'records': []}

    def save():
        result['elapsed_seconds'] = time.monotonic()-start
        result['summary_by_mode'] = {}
        for mode in ('normal', 'shared'):
            selected = [r for r in result['records'] if r['mode'] == mode]
            result['summary_by_mode'][mode] = {
                'generations': len(selected),
                'natural_eos': sum(r['diagnostics']['natural_EOS'] for r in selected),
                'unfinished': sum(r['diagnostics']['non_EOS_at_limit'] for r in selected),
                'literal_reference_matches': sum(r['literal_reference_match'] for r in selected),
                'visible_token_literal_retention_mean': (
                    sum(r['visible_token_literal_retention'] for r in selected)/len(selected) if selected else None)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_suffix(args.out.suffix+'.tmp')
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        os.replace(temporary, args.out)

    def guard(module=None, inputs=None):
        if time.monotonic() >= deadline:
            raise TimeoutError('Denoising evaluation time budget exhausted')

    handle = model.dec[args.language].register_forward_pre_hook(guard)
    save()
    try:
        for row in rows:
            for mode in ('normal', 'shared'):
                guard()
                generation = generate_sample(model, args.language, args.language, row['masked_ids'],
                                             mode=mode, prompt=[2], max_new_tokens=255)
                generated = generation['generated_ids']
                content = generated[:-1] if generated and generated[-1] == 3 else generated
                original = row['input_ids'][1:-1]
                aligned = set()
                for block in difflib.SequenceMatcher(a=original, b=content, autojunk=False).get_matching_blocks():
                    aligned.update(range(block.a, block.a+block.size))
                visible = [i-1 for i in range(1, len(row['input_ids'])-1) if i not in row['positions']]
                result['records'].append({**row, 'mode': mode,
                    'masked_text': tokenizer.decode(row['masked_ids'], skip_special_tokens=False),
                    'model_reference_text': tokenizer.decode(row['input_ids'], skip_special_tokens=True),
                    'generation': generation,
                    'generated_text': tokenizer.decode(generated, skip_special_tokens=True),
                    'generated_text_with_specials': tokenizer.decode(generated, skip_special_tokens=False),
                    'diagnostics': output_diagnostics(generation, special_ids=specials, unknown_ids=unknown),
                    'literal_reference_match': content == original,
                    'visible_token_literal_retention': sum(i in aligned for i in visible)/max(1,len(visible)),
                    'literal_alignment_is_not_semantic_accuracy': True})
                save()
                if len(result['records']) % 16 == 0:
                    print(json.dumps({'generations': len(result['records']), 'seconds': time.monotonic()-start}), flush=True)
        result['status'] = 'complete'
    except BaseException as exc:
        result['status'] = 'incomplete'
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        handle.remove()
        save()
    print(json.dumps({'output': str(args.out), 'status': result['status'], 'summary': result['summary_by_mode']}), flush=True)


if __name__ == '__main__':
    main()
