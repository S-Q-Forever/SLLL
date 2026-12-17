"""Direct sentence generation through original V51; translation ability is unverified."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.evaluate_original_generation import (
    content_ids, generate_sample, identity, load_original, load_tokenizer,
    output_diagnostics, resolve, tokenizer_special_ids,
)

LANGUAGES = {'english': 'en', 'german': 'de'}


def verified_training_assets(checkpoint, tokenizer_paths, manifest_paths):
    """Bind supplied tokenizers to the actual checkpoint's training data hashes."""
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = payload.get('extra', {}).get('training_state', {})
    contract = state.get('contract', {})
    if not isinstance(contract, dict) or contract.get('model_config') != payload.get('model_config'):
        raise ValueError('Checkpoint lacks a matching original training contract/model_config')
    active = contract.get('run_config', {}).get('active_languages', [])
    counts = state.get('content_tokens_by_modality', {})
    if (not isinstance(active, list) or not set(LANGUAGES).issubset(active)
            or any(type(counts.get(lang)) is not int or counts[lang] <= 0 for lang in LANGUAGES)):
        raise ValueError('Require both English and German active_languages with positive training token counts; monolingual diagnostic checkpoints are not bilingual models')
    fingerprints = contract.get('data_fingerprints', {})
    verified = {}
    for language, short in LANGUAGES.items():
        train = fingerprints.get(language, {}).get('train', {})
        if not isinstance(train, dict) or not isinstance(train.get('path'), str) or not isinstance(train.get('sha256'), str):
            raise ValueError(f'Missing {language} training data fingerprint in checkpoint')
        train_path = resolve(train['path'])
        path = (resolve(manifest_paths[language]) if manifest_paths[language]
                else train_path.parent / f'{short}_manifest.json')
        if not path.is_file():
            raise ValueError(f'Cannot verify {language} tokenizer: missing data manifest {path}; provide --{short}-data-manifest with the matching training manifest')
        manifest = json.loads(path.read_text(encoding='utf-8'))
        output = manifest.get('outputs', {}).get(train_path.name, {})
        if (manifest.get('language') != short or not isinstance(output, dict)
                or output.get('sha256') != train['sha256']):
            raise ValueError(f'{language} data manifest does not match checkpoint training data SHA256/language')
        supplied = identity(tokenizer_paths[language])
        expected = manifest.get('tokenizer', {})
        if not isinstance(expected, dict) or expected.get('sha256') != supplied['sha256']:
            raise ValueError(f'{language} tokenizer SHA256 does not match its training data manifest; vocabulary size alone is insufficient')
        verified[language] = {'verified': True, 'checkpoint_train_fingerprint': train,
                              'data_manifest': identity(path), 'tokenizer': supplied}
    return {'active_languages': active, 'content_tokens_by_modality': counts,
            'tokenizer_identity_verified': True, 'languages': verified,
            'verification_chain': 'checkpoint training JSONL SHA256 -> data manifest outputs SHA256 -> supplied tokenizer SHA256',
            'training_corpus_rehashed_during_inference': False}


def translate(args):
    checkpoint = resolve(args.ckpt)
    out = resolve(args.out) if args.out else None
    if out is not None and out.exists():
        raise FileExistsError(f'Refusing to overwrite existing output: {out}')
    if not isinstance(args.text, str) or not args.text.strip():
        raise ValueError('--text must contain a nonempty sentence')
    if args.max_new_tokens < 1:
        raise ValueError('--max-new-tokens must be positive')
    if (checkpoint.parent / '.training.lock').exists():
        raise ValueError('Checkpoint directory has an active training lock; use a completed, inactive run')
    tokenizer_paths = {'english': resolve(args.en_tokenizer), 'german': resolve(args.de_tokenizer)}
    before = identity(checkpoint)
    assets = verified_training_assets(checkpoint, tokenizer_paths,
        {'english': args.en_data_manifest, 'german': args.de_data_manifest})
    model, checkpoint_info = load_original(checkpoint, args.device, args.encoder_position)
    if not set(LANGUAGES).issubset(model.cfg.vocabs):
        raise ValueError('Checkpoint must contain English and German branches')
    if identity(checkpoint)['sha256'] != before['sha256']:
        raise ValueError('Checkpoint changed while loading; use a completed, inactive checkpoint')
    tokenizers = {lang: load_tokenizer(path, model.cfg.vocabs[lang])
                  for lang, path in tokenizer_paths.items()}
    # Never inherit a tokenizer file's automatic truncation/padding settings.
    for tokenizer in tokenizers.values():
        tokenizer.no_truncation()
        tokenizer.no_padding()
    source = args.source_lang
    target = 'german' if source == 'english' else 'english'
    source_tok, target_tok = tokenizers[source], tokenizers[target]
    content = content_ids({'text': args.text}, source_tok, model.cfg.vocabs[source])
    source_ids = [2] + content + [3]
    if len(source_ids) > model.cfg.max_len:
        raise ValueError(f'Source has {len(content)} content tokens; maximum is {model.cfg.max_len - 2}. Input was not truncated')
    generation = generate_sample(model, source, target, source_ids, mode='shared',
                                 prompt=[2], max_new_tokens=args.max_new_tokens)
    target_special, target_unknown = tokenizer_special_ids(target_tok)
    _, source_unknown = tokenizer_special_ids(source_tok)
    result = {
        'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'translation_ability_verified': False,
        'notice': 'Experimental original V51 generation. Translation ability has not been validated; output may be incorrect or nonsensical.',
        'source_language': source, 'target_language': target,
        'input': {'text': args.text, 'utf8_sha256': hashlib.sha256(args.text.encode('utf-8')).hexdigest(),
                  'content_ids': content, 'encoder_input_ids': source_ids,
                  'encoded_text_with_special_tokens': source_tok.decode(source_ids, skip_special_tokens=False),
                  'unknown_token_count': sum(token in source_unknown for token in content),
                  'truncated': False},
        'generated_text': target_tok.decode(generation['generated_ids'], skip_special_tokens=True),
        'generated_text_with_special_tokens': target_tok.decode(generation['generated_ids'], skip_special_tokens=False),
        'generation': generation,
        'output_diagnostics': output_diagnostics(generation, special_ids=target_special, unknown_ids=target_unknown),
        'method': {'route': 'source shared -> target null-private merge -> target decoder',
                   'decoding': 'greedy from target BOS only', 'reference_used': False,
                   'dictionary_used': False, 'reranking_used': False, 'external_model_used': False},
        'checkpoint': {**checkpoint_info, 'file': before}, 'training_assets': assets,
        'implementation': {'cli': identity(__file__),
                           'generation_helper': identity(ROOT / 'research/evaluate_original_generation.py'),
                           'model': identity(ROOT / 'slll/model_v51.py')},
        'runtime': {'device': str(next(model.parameters()).device), 'torch': str(torch.__version__),
                    'torch_threads': torch.get_num_threads()},
    }
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    return result


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--source-lang', choices=list(LANGUAGES), required=True)
    ap.add_argument('--en-tokenizer', required=True)
    ap.add_argument('--de-tokenizer', required=True)
    ap.add_argument('--text', required=True)
    ap.add_argument('--encoder-position', choices=['none', 'sinusoidal'], default='sinusoidal',
                    help='Must exactly match checkpoint; none is available for original unrepaired models')
    ap.add_argument('--en-data-manifest', help='Matching en_manifest.json if its training-directory location moved')
    ap.add_argument('--de-data-manifest', help='Matching de_manifest.json if its training-directory location moved')
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--max-new-tokens', type=int, default=128)
    ap.add_argument('--threads', type=int, choices=range(1, 5), default=4)
    ap.add_argument('--out', help='Optional JSON file; existing files are never overwritten')
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    torch.set_num_threads(args.threads)
    result = translate(args)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
