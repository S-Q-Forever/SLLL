"""Greedy generation diagnostics for the original, unmodified V51.

No pretrained evaluator or alignment algorithm is loaded. Reference files are
opened only after all free-running outputs have been generated. Teacher-forced
CE/PPL are a separate diagnostic and never supply a generation prefix.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slll.model_v51 import Config, V51

PAD, MASK, BOS, EOS = 0, 1, 2, 3
MODES = ('normal', 'shared', 'none')


def resolve(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def read_rows(path, limit=None):
    rows = []
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{number}: expected a JSON object')
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError('Empty evaluation input')
    return rows


def load_original(checkpoint, device='cpu', expected_encoder_position='none'):
    if expected_encoder_position not in {'none', 'sinusoidal'}:
        raise ValueError('expected_encoder_position must be none or sinusoidal')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload.get('snapshot_kind') is not None:
        raise ValueError('Research architecture snapshots are not original V51 checkpoints')
    if not isinstance(payload.get('model_config'), dict) or 'model' not in payload:
        raise ValueError('Require an original checkpoint with explicit model_config and model weights')
    cfg = Config(**payload['model_config'])
    if cfg.encoder_position != expected_encoder_position:
        raise ValueError(f"Evaluation requires encoder_position={expected_encoder_position!r}; checkpoint has {cfg.encoder_position!r}")
    with torch.random.fork_rng(devices=[]):
        model = V51(cfg)
    model.load_state_dict(payload['model'], strict=True)
    return model.to(device).eval(), {'step': payload.get('step'), 'model_config': asdict(cfg),
                                   'checkpoint_version': payload.get('checkpoint_version'),
                                   'expected_encoder_position': expected_encoder_position}


def load_tokenizer(path, vocabulary_size):
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size() != vocabulary_size:
        raise ValueError('Tokenizer size must exactly match the checkpoint decoder vocabulary')
    names = [tokenizer.id_to_token(i) for i in range(4)]
    if any(value is None for value in names) or [value.strip('<>[]').lower() for value in names] != ['pad', 'mask', 'bos', 'eos']:
        raise ValueError('Original V51 requires PAD/MASK/BOS/EOS IDs 0/1/2/3')
    return tokenizer


def tokenizer_special_ids(tokenizer):
    """Use tokenizer metadata, never assume that every ID >=4 is content."""
    config = json.loads(tokenizer.to_str())
    special = {PAD, MASK, BOS, EOS}
    unknown = set()
    for token in config.get('added_tokens', []):
        if token.get('special'):
            special.add(token['id'])
            if token['content'].strip('<>[]').lower() == 'unk':
                unknown.add(token['id'])
    unknown_name = config.get('model', {}).get('unk_token')
    if isinstance(unknown_name, str):
        unknown_id = tokenizer.token_to_id(unknown_name)
        if unknown_id is not None:
            unknown.add(unknown_id)
    special.update(unknown)
    return special, unknown


def content_ids(row, tokenizer, vocabulary_size):
    if 'input_ids' in row:
        ids = row['input_ids']
        if not isinstance(ids, list) or len(ids) < 3 or ids[0] != BOS or ids[-1] != EOS:
            raise ValueError('Processed rows require BOS, nonempty content, EOS')
        content = ids[1:-1]
    else:
        text = row.get('text')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Each row needs text or input_ids')
        content = tokenizer.encode(text, add_special_tokens=False).ids
    if not content or any(type(token) is not int or not 4 <= token < vocabulary_size for token in content):
        raise ValueError('Content must contain valid non-special tokenizer IDs')
    return content


def memory_for(model, source_language, target_language, source_ids, mode):
    if source_language not in model.cfg.vocabs or target_language not in model.cfg.vocabs:
        raise ValueError('Requested language is absent from the checkpoint')
    if mode not in MODES or (source_language != target_language and mode != 'shared'):
        raise ValueError('Cross decoding requires shared source and target null-private route')
    if not 1 <= len(source_ids) <= model.cfg.max_len:
        raise ValueError('Encoder input length exceeds configured positions')
    if any(type(token) is not int or not 0 <= token < model.cfg.vocabs[source_language] for token in source_ids):
        raise ValueError('Invalid source-language token ID')
    device = next(model.parameters()).device
    ids = torch.tensor([source_ids], dtype=torch.long, device=device)
    pad = ids.eq(PAD)
    if pad.all():
        raise ValueError('Source input cannot be entirely padding')
    if mode == 'none':
        shape = (1, len(source_ids), model.cfg.d)
        shared = model.null_s[target_language].expand(shape)
        private = model.null_p[target_language].expand(shape)
    else:
        encoded = model.encode(source_language, ids, pad)
        shared = encoded['s']
        private = (encoded['p'] if mode == 'normal'
                   else model.null_p[target_language].expand_as(shared))
    return model.merge[target_language](shared, private, pad), pad


def greedy_decode(model, target_language, memory, pad, prompt, max_new_tokens):
    if not prompt or prompt[0] != BOS or any(type(t) is not int or not 4 <= t < model.cfg.vocabs[target_language] for t in prompt[1:]):
        raise ValueError('Decoder prompt must be target BOS followed only by explicitly supplied content')
    if max_new_tokens < 1 or len(prompt) >= model.cfg.max_len:
        raise ValueError('Need a positive generation budget and room after the prompt')
    budget = min(max_new_tokens, model.cfg.max_len - len(prompt))
    running = list(prompt)
    generated = []
    stop = 'max_new_tokens' if budget == max_new_tokens else 'model_length_limit'
    for _ in range(budget):
        decoder_ids = torch.tensor([running], dtype=torch.long, device=memory.device)
        logits = model.dec[target_language](decoder_ids, memory, pad)[0, -1]
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite generation logits')
        token = int(logits.argmax())
        generated.append(token)
        running.append(token)
        if token == EOS:
            stop = 'eos'
            break
    return {'generated_ids': generated, 'prompt_ids': list(prompt), 'full_ids': running,
            'stop_reason': stop, 'requested_max_new_tokens': max_new_tokens,
            'effective_max_new_tokens': budget}


@torch.inference_mode()
def generate_sample(model, source_language, target_language, source_ids, *, mode='shared', prompt=None, max_new_tokens=64):
    """No reference argument exists at the free-generation boundary."""
    previous = model.training
    model.eval()
    try:
        memory, pad = memory_for(model, source_language, target_language, source_ids, mode)
        return greedy_decode(model, target_language, memory, pad, [BOS] if prompt is None else prompt, max_new_tokens)
    finally:
        model.train(previous)


@torch.inference_mode()
def teacher_forced(model, source_language, target_language, source_ids, target_ids, *, mode, skip_prefix_content=0):
    """Separate conditional CE. This function never creates a free-running output."""
    if len(target_ids) < 2 or target_ids[0] != BOS or target_ids[-1] != EOS or len(target_ids) > model.cfg.max_len:
        raise ValueError('Teacher-forced target must be a bounded BOS/EOS sequence')
    if not 0 <= skip_prefix_content < len(target_ids) - 1:
        raise ValueError('No teacher-forced prediction targets after supplied prefix')
    previous = model.training
    model.eval()
    try:
        memory, pad = memory_for(model, source_language, target_language, source_ids, mode)
        target = torch.tensor([target_ids], dtype=torch.long, device=memory.device)
        logits = model.dec[target_language](target[:, :-1], memory, pad)[:, skip_prefix_content:]
        labels = target[:, 1 + skip_prefix_content:]
        valid = labels.ne(PAD)
        if not valid.any():
            raise ValueError('No non-padding reference targets')
        total = F.cross_entropy(logits[valid].float(), labels[valid], reduction='sum')
        if not torch.isfinite(total):
            raise FloatingPointError('Non-finite teacher-forced loss')
        n = int(valid.sum()); ce = float(total) / n
        return {'token_nll_sum': float(total), 'predicted_tokens': n, 'token_CE': ce,
                'PPL': math.exp(ce) if ce < 700 else None, 'PPL_overflow': ce >= 700,
                'supplied_prefix_content_excluded_from_loss': skip_prefix_content,
                'includes_reference_EOS': True, 'affects_free_generation': False}
    finally:
        model.train(previous)


def output_diagnostics(generation, *, special_ids=None, unknown_ids=None):
    special = {PAD, MASK, BOS, EOS} | set(special_ids or ())
    unknown = set(unknown_ids or ())
    special.update(unknown)
    tokens = generation['generated_ids']
    raw = tokens[:-1] if tokens and tokens[-1] == EOS else tokens
    content = [token for token in raw if token not in special]
    adjacent = sum(a == b for a, b in zip(raw, raw[1:])) / max(len(raw) - 1, 1)
    grams = [tuple(raw[i:i + 3]) for i in range(max(0, len(raw) - 2))]
    repetitions = 1 - len(set(grams)) / len(grams) if grams else 0.
    tail_loop = any(len(raw) >= 3 * width and raw[-width:] == raw[-2 * width:-width] == raw[-3 * width:-2 * width]
                    for width in range(1, min(8, len(raw) // 3) + 1))
    return {'natural_EOS': generation['stop_reason'] == 'eos',
        'immediate_EOS': tokens == [EOS], 'empty_content': not content,
        'non_EOS_at_limit': generation['stop_reason'] != 'eos',
        'generated_tokens_excluding_EOS': len(raw), 'generated_content_tokens': len(content),
        'unexpected_special_tokens': {str(token): raw.count(token) for token in sorted(special - {EOS}) if token in raw},
        'unknown_token_count': sum(token in unknown for token in raw),
        'adjacent_repeat_fraction': adjacent, 'repeated_trigram_fraction': repetitions,
        'non_EOS_repeated_tail': generation['stop_reason'] != 'eos' and tail_loop}


def summarize(records):
    result = {}
    for mode in dict.fromkeys(record['mode'] for record in records if record['status'] == 'generated'):
        selected = [record for record in records if record['status'] == 'generated' and record['mode'] == mode]
        total = len(selected)
        entry = {'samples': total,
            **{key + '_rate': sum(bool(row['diagnostics'][key]) for row in selected) / total
               for key in ('natural_EOS', 'immediate_EOS', 'empty_content', 'non_EOS_at_limit', 'non_EOS_repeated_tail')},
            'mean_generated_content_tokens': sum(row['diagnostics']['generated_content_tokens'] for row in selected) / total,
            'generated_content_length_histogram': dict(Counter(row['diagnostics']['generated_content_tokens'] for row in selected)),
            'unknown_token_count': sum(row['diagnostics']['unknown_token_count'] for row in selected),
            'unknown_token_output_rate': sum(row['diagnostics']['unknown_token_count'] > 0 for row in selected) / total,
            'mean_adjacent_repeat_fraction': sum(row['diagnostics']['adjacent_repeat_fraction'] for row in selected) / total,
            'mean_repeated_trigram_fraction': sum(row['diagnostics']['repeated_trigram_fraction'] for row in selected) / total}
        losses = [row['teacher_forced'] for row in selected if row.get('teacher_forced') is not None]
        if losses:
            n = sum(row['predicted_tokens'] for row in losses)
            ce = sum(row['token_nll_sum'] for row in losses) / n
            entry['teacher_forced_separate'] = {'predicted_tokens': n, 'token_CE': ce,
                'PPL': math.exp(ce) if ce < 700 else None, 'PPL_overflow': ce >= 700,
                'not_a_free_generation_or_translation_accuracy': True}
        result[mode] = entry
    return result


def paired_references(source_rows, path):
    references = read_rows(path)
    key = next((key for key in ('id', 'sample_id') if all(key in row for row in source_rows)), None)
    if key is None or any(key not in row for row in references):
        raise ValueError('Cross-language references need explicit matching id/sample_id; positional pairing is not inferred')
    all_ids = [row[key] for row in references]
    source_ids = [row[key] for row in source_rows]
    if any(type(value) not in (str, int) or value == '' for value in all_ids + source_ids):
        raise ValueError('Reference IDs must be nonempty strings or integers')
    if len(set(all_ids)) != len(all_ids) or len(set(source_ids)) != len(source_ids):
        raise ValueError('Reference/source IDs must be unique')
    lookup = {row[key]: row for row in references}
    if not all(value in lookup for value in source_ids):
        raise ValueError('A source ID is missing from the reference file')
    return [lookup[value] for value in source_ids], key


def evaluate(args):
    if min(args.limit, args.max_new_tokens, args.prefix_tokens) < 1:
        raise ValueError('limit, max-new-tokens and prefix-tokens must be positive')
    device = torch.device(args.device)
    if device.type not in {'cpu', 'cuda'}:
        raise ValueError('Use CPU or an explicitly requested CUDA device')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA is unavailable')
    checkpoint, source_path, source_tok_path, output = map(resolve, (args.ckpt, args.source_data, args.source_tokenizer, args.out))
    if output.exists():
        raise FileExistsError('Choose a new output path; existing generation evidence is preserved')
    target_language = args.target_lang or args.source_lang
    if args.task == 'cross' and (target_language == args.source_lang or args.target_tokenizer is None):
        raise ValueError('Cross generation needs a different target language and its tokenizer')
    if args.task != 'cross' and (target_language != args.source_lang or args.reference_data is not None):
        raise ValueError('Monolingual/prefix evaluation uses its own language and continuation reference')
    model, checkpoint_info = load_original(checkpoint, device, args.expected_encoder_position)
    if args.source_lang not in model.cfg.vocabs or target_language not in model.cfg.vocabs:
        raise ValueError('Requested source/target language is absent from the model')
    source_tok = load_tokenizer(source_tok_path, model.cfg.vocabs[args.source_lang])
    target_tok_path = resolve(args.target_tokenizer) if args.task == 'cross' else source_tok_path
    target_tok = load_tokenizer(target_tok_path, model.cfg.vocabs[target_language]) if args.task == 'cross' else source_tok
    target_special_ids, target_unknown_ids = tokenizer_special_ids(target_tok)
    maximum = model.cfg.max_len - 2 if args.max_source_tokens is None else args.max_source_tokens
    if not 1 <= maximum <= model.cfg.max_len - 2:
        raise ValueError('max-source-tokens must fit BOS/EOS inside the model max_len')
    rows = read_rows(source_path, args.limit)
    modes = ['shared'] if args.task == 'cross' else list(dict.fromkeys(args.mono_modes))
    records, prepared = [], []
    for index, row in enumerate(rows):
        original = content_ids(row, source_tok, model.cfg.vocabs[args.source_lang])
        used = original[:maximum]
        prefix_length = min(args.prefix_tokens, len(used) - 1) if args.task == 'prefix' else 0
        if args.task == 'prefix' and prefix_length < 1:
            records.append({'index': index, 'status': 'skipped_no_hidden_content', 'mode': 'not_generated'})
            prepared.append(None); continue
        source_ids = [BOS] + used[:prefix_length] if args.task == 'prefix' else [BOS] + used + [EOS]
        prompt = [BOS] + used[:prefix_length] if args.task == 'prefix' else [BOS]
        prepared.append({'used': used, 'source_ids': source_ids, 'prefix_length': prefix_length, 'prompt': prompt})
        for mode in modes:
            generation = generate_sample(model, args.source_lang, target_language, source_ids,
                                         mode=mode, prompt=prompt, max_new_tokens=args.max_new_tokens)
            records.append({'index': index, 'sample_id': row.get('id', row.get('sample_id', index)),
                'status': 'generated', 'mode': mode, 'source_language': args.source_lang,
                'target_language': target_language, 'source_text': row.get('text', source_tok.decode(original)),
                'source_original_content_tokens': len(original), 'source_truncated_content_tokens': max(0, len(original) - len(used)),
                'encoder_input_ids': source_ids, 'encoder_text_seen': source_tok.decode(source_ids),
                'prefix_text': target_tok.decode(prompt),
                'generation': generation, 'generated_text': target_tok.decode(generation['generated_ids']),
                'generated_text_with_special_tokens': target_tok.decode(generation['generated_ids'], skip_special_tokens=False),
                'full_output_text': target_tok.decode(generation['full_ids']),
                'diagnostics': output_diagnostics(generation, special_ids=target_special_ids, unknown_ids=target_unknown_ids),
                'reference_used_during_generation': False})
    generation_finished = datetime.now(timezone.utc).isoformat()
    reference_rows, reference_key = None, None
    reference_path = resolve(args.reference_data) if args.reference_data else None
    if reference_path is not None:
        reference_rows, reference_key = paired_references(rows, reference_path)
    for record in records:
        if record['status'] != 'generated':
            continue
        i = record['index']; item = prepared[i]
        if args.task == 'cross' and reference_rows is None:
            record['reference_text'] = None; record['teacher_forced'] = None; continue
        if args.task == 'cross':
            full_reference = content_ids(reference_rows[i], target_tok, model.cfg.vocabs[target_language])
            reference = full_reference[:model.cfg.max_len - 2]
            record['reference_original_text'] = reference_rows[i].get('text', target_tok.decode(full_reference))
            record['reference_truncated_content_tokens'] = len(full_reference) - len(reference)
        else:
            reference = item['used']
        suffix = reference[item['prefix_length']:]
        record['reference_text'] = target_tok.decode(suffix)
        record['reference_full_text_for_teacher_forcing'] = target_tok.decode(reference)
        record['generated_to_reference_content_length_ratio'] = record['diagnostics']['generated_content_tokens'] / max(len(suffix), 1)
        record['teacher_forced'] = None if args.skip_teacher_forced else teacher_forced(
            model, args.source_lang, target_language, item['source_ids'], [BOS] + reference + [EOS],
            mode=record['mode'], skip_prefix_content=item['prefix_length'])
    inputs = {'checkpoint': identity(checkpoint), 'source': identity(source_path),
              'source_tokenizer': identity(source_tok_path), 'target_tokenizer': identity(target_tok_path)}
    if reference_path is not None:
        inputs['reference_evaluation_only'] = identity(reference_path)
    result = {'schema_version': 1, 'task': args.task, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'free_generation_finished_before_reference_file_open': generation_finished,
        'reference_pairing_key': reference_key, 'checkpoint': checkpoint_info, 'inputs': inputs,
        'source_files': {'evaluator': identity(__file__), 'original_model': identity(ROOT / 'slll/model_v51.py')},
        'runtime': {'torch': torch.__version__, 'device': str(device)},
        'decoding': {'method': 'greedy', 'limit': args.limit, 'max_new_tokens': args.max_new_tokens,
            'max_source_content_tokens': maximum, 'prefix_tokens_requested': args.prefix_tokens,
            'modes': modes, 'forbidden_special_tokens_masked': False, 'repetition_penalty': None,
            'target_special_token_ids': sorted(target_special_ids), 'target_unknown_token_ids': sorted(target_unknown_ids),
            'gold_prefix_used_for_free_translation_or_reconstruction': False,
            'prefix_task_only': 'Both encoder and decoder see only the explicitly supplied prefix; no future content.'},
        'cross_route': 'source encoder/shared -> target merge(shared, target null_p) -> target decoder/tokenizer',
        'semantic_scoring': 'Not performed. Text/reference records are for subsequent human semantic review.',
        'external_pretrained_evaluation_models_loaded': False, 'summary': summarize(records), 'records': records,
        'limitations': ['Teacher-forced CE/PPL are conditional prediction diagnostics, not free-generation success.',
            'Default16 examples are a small execution diagnostic, not a stable translation-quality estimate.',
            'Prefix continuations may be valid without matching the one observed reference continuation.',
            ('encoder_position=none cannot distinguish permutations of the same source token multiset through attention memory.'
             if model.cfg.encoder_position == 'none' else
             'Sinusoidal encoder positions provide token-order information; semantic fidelity still requires evaluation.'),
            'No pretrained embeddings, extra alignment, learned semantic judge, beam reranking or training updates are used.']}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--task', choices=['mono', 'cross', 'prefix'], required=True)
    ap.add_argument('--source-lang', '--source-language', choices=['english', 'german'], required=True)
    ap.add_argument('--target-lang', '--target-language', choices=['english', 'german'])
    ap.add_argument('--source-data', required=True, help='JSONL text or original BOS/content/EOS input_ids')
    ap.add_argument('--source-tokenizer', required=True)
    ap.add_argument('--target-tokenizer')
    ap.add_argument('--reference-data', help='Cross-only JSONL with matching IDs; read after generation')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=16)
    ap.add_argument('--max-new-tokens', type=int, default=64)
    ap.add_argument('--max-source-tokens', type=int)
    ap.add_argument('--prefix-tokens', type=int, default=8)
    ap.add_argument('--mono-modes', nargs='+', choices=MODES, default=list(MODES))
    ap.add_argument('--skip-teacher-forced', action='store_true')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--expected-encoder-position', choices=['none', 'sinusoidal'], default='none',
                    help='Explicit checkpoint position setting expected by this evaluation; defaults to the original none condition')
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    result = evaluate(args)
    print(json.dumps({'output': str(resolve(args.out)), 'task': args.task, 'summary': result['summary']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
