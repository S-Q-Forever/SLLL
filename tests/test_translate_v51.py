"""CPU contract tests for direct original V51 sentence inference."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import translate_v51 as cli
from slll.model_v51 import Config, V51


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def assets(tmp_path):
    torch.manual_seed(11)
    model = V51(Config(d=8, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
        decoder_layers=1, dropout=0., max_len=8, encoder_position='sinusoidal',
        vocabs={'english': 8, 'german': 8})).eval()
    paths, manifests, train_files = {}, {}, {}
    for language, short in cli.LANGUAGES.items():
        words = ['<pad>', '<mask>', '<bos>', '<eos>', '<unk>'] + (
            ['cat', 'runs', 'the'] if language == 'english' else ['die', 'Katze', 'rennt'])
        tokenizer = Tokenizer(models.WordLevel(vocab={word: i for i, word in enumerate(words)}, unk_token='<unk>'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.add_special_tokens(words[:5])
        paths[language] = tmp_path / f'{short}_tokenizer.json'
        tokenizer.save(str(paths[language]))
        train = tmp_path / f'{short}_train.jsonl'
        train.write_text(json.dumps({'input_ids': [2, 5, 6, 3]}) + '\n', encoding='utf-8')
        train_files[language] = {'train': cli.identity(train)}
        manifests[language] = tmp_path / f'{short}_manifest.json'
        manifests[language].write_text(json.dumps({'language': short,
            'outputs': {train.name: cli.identity(train)}, 'tokenizer': cli.identity(paths[language])}), encoding='utf-8')
        with torch.no_grad():
            model.null_p[language].fill_(.7 if language == 'english' else -.4)
            model.dec[language].head.weight.zero_()
            model.dec[language].head.bias.fill_(-10.)
            model.dec[language].head.bias[5 if language == 'english' else 6] = 10.
    payload = {'model_config': asdict(model.cfg), 'model': model.state_dict(), 'step': 1,
        'checkpoint_version': 2, 'extra': {'training_state': {
            'contract': {'model_config': asdict(model.cfg),
                         'run_config': {'active_languages': ['english', 'german']},
                         'data_fingerprints': train_files},
            'content_tokens_by_modality': {'english': 2, 'german': 2}}}}
    checkpoint = tmp_path / 'final.pt'
    torch.save(payload, checkpoint)
    return checkpoint, paths, manifests, payload


def arguments(assets, source='english', text=None, extra=()):
    checkpoint, paths, _, _ = assets
    return cli.parser().parse_args(['--ckpt', str(checkpoint), '--source-lang', source,
        '--en-tokenizer', str(paths['english']), '--de-tokenizer', str(paths['german']),
        '--text', text or ('cat runs' if source == 'english' else 'Katze rennt'),
        '--max-new-tokens', '2', *extra])


@pytest.mark.parametrize('source,target,expected', [('english', 'german', [6, 6]), ('german', 'english', [5, 5])])
def test_direct_bilingual_input_uses_source_encoder_target_null_private_and_decoder(assets, monkeypatch, source, target, expected):
    real_load = cli.load_original
    observed = {'encoders': [], 'decoders': [], 'merge': []}
    def load(*args, **kwargs):
        model, info = real_load(*args, **kwargs)
        for language in cli.LANGUAGES:
            model.enc[language].register_forward_hook(lambda m, a, o, lang=language: observed['encoders'].append(lang))
            model.dec[language].register_forward_hook(lambda m, a, o, lang=language: observed['decoders'].append(lang))
        def merge(m, a):
            torch.testing.assert_close(a[1], model.null_p[target].expand_as(a[0]))
            observed['merge'].append(target)
        model.merge[target].register_forward_pre_hook(merge)
        return model, info
    monkeypatch.setattr(cli, 'load_original', load)
    result = cli.translate(arguments(assets, source))
    assert observed == {'encoders': [source], 'decoders': [target, target], 'merge': [target]}
    assert result['target_language'] == target
    assert result['generation']['generated_ids'] == expected
    assert result['generation']['prompt_ids'] == [2]
    assert result['generation']['stop_reason'] == 'max_new_tokens'
    assert result['training_assets']['tokenizer_identity_verified']
    assert not result['translation_ability_verified'] and not result['method']['reference_used']


def test_wrong_same_size_tokenizer_is_rejected_by_sha_identity(assets):
    args = arguments(assets)
    args.en_tokenizer = args.de_tokenizer
    with pytest.raises(ValueError, match='tokenizer SHA256'):
        cli.translate(args)


def test_tokenizer_special_ids_are_checked_even_with_matching_manifest_sha(assets):
    _, paths, manifests, _ = assets
    original = Tokenizer.from_file(str(paths['german']))
    vocab = original.get_vocab()
    vocab['<pad>'], vocab['<bos>'] = vocab['<bos>'], vocab['<pad>']
    wrong = Tokenizer(models.WordLevel(vocab=vocab, unk_token='<unk>'))
    wrong.pre_tokenizer = pre_tokenizers.Whitespace()
    wrong.save(str(paths['german']))
    manifest = json.loads(manifests['german'].read_text(encoding='utf-8'))
    manifest['tokenizer'] = cli.identity(paths['german'])
    manifests['german'].write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='PAD/MASK/BOS/EOS IDs'):
        cli.translate(arguments(assets))


def test_manifest_must_bind_actual_training_sha_and_can_be_explicit_after_move(assets, tmp_path):
    _, _, manifests, _ = assets
    moved = tmp_path / 'moved_en_manifest.json'
    manifests['english'].rename(moved)
    with pytest.raises(ValueError, match='provide --en-data-manifest'):
        cli.translate(arguments(assets))
    assert cli.translate(arguments(assets, extra=['--en-data-manifest', str(moved)]))['training_assets']['tokenizer_identity_verified']
    manifest = json.loads(moved.read_text(encoding='utf-8'))
    manifest['outputs']['en_train.jsonl']['sha256'] = '0' * 64
    moved.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='training data SHA256'):
        cli.translate(arguments(assets, extra=['--en-data-manifest', str(moved)]))


def test_checkpoint_position_must_match_explicit_option(assets):
    with pytest.raises(ValueError, match="requires encoder_position='none'"):
        cli.translate(arguments(assets, extra=['--encoder-position', 'none']))


def test_monolingual_checkpoint_is_rejected_even_with_two_architecture_branches(assets):
    checkpoint, _, _, payload = assets
    payload['extra']['training_state']['contract']['run_config']['active_languages'] = ['english']
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match='both English and German active_languages'):
        cli.translate(arguments(assets))


def test_long_source_is_rejected_even_if_tokenizer_has_automatic_truncation(assets):
    _, paths, manifests, _ = assets
    tok = Tokenizer.from_file(str(paths['english']))
    tok.enable_truncation(max_length=3)
    tok.save(str(paths['english']))
    manifest = json.loads(manifests['english'].read_text(encoding='utf-8'))
    manifest['tokenizer'] = cli.identity(paths['english'])
    manifests['english'].write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='Input was not truncated'):
        cli.translate(arguments(assets, text=' '.join(['cat'] * 7)))
    result = cli.translate(arguments(assets, text=' '.join(['cat'] * 6)))
    assert result['input']['encoder_input_ids'] == [2] + [5] * 6 + [3]


def test_output_refuses_overwrite_and_main_emits_json(assets, tmp_path, capsys):
    out = tmp_path / 'result.json'
    args = arguments(assets, extra=['--out', str(out)])
    result = cli.translate(args)
    assert json.loads(out.read_text(encoding='utf-8')) == result
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        cli.translate(args)
    assert out.read_bytes() == before
    checkpoint, paths, _, _ = assets
    cli.main(['--ckpt', str(checkpoint), '--source-lang', 'german',
        '--en-tokenizer', str(paths['english']), '--de-tokenizer', str(paths['german']),
        '--text', 'Katze rennt', '--max-new-tokens', '1', '--threads', '1'])
    emitted = json.loads(capsys.readouterr().out)
    assert emitted['source_language'] == 'german' and emitted['target_language'] == 'english'
    assert emitted['runtime']['device'] == 'cpu'
