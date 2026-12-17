from pathlib import Path
from dataclasses import asdict
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import evaluate_monolingual_grammar as grammar
from slll.model_v51 import Config, V51


def test_right_subwords_masked_but_left_and_other_words_visible():
    encoded = {'input_ids': [2, 5, 6, 7, 8, 9, 3], 'word_groups': [0, 0, 0, 1, 2]}
    cases = grammar.pll_cases(encoded)
    assert len(cases) == 5
    assert cases[0]['input_ids'] == [2, 1, 1, 1, 8, 9, 3]
    assert cases[1]['input_ids'] == [2, 5, 1, 1, 8, 9, 3]
    assert cases[2]['input_ids'] == [2, 5, 6, 1, 8, 9, 3]
    for index, case in enumerate(cases, 1):
        assert case['position'] == index
        assert case['target'] == encoded['input_ids'][index]
        assert case['input_ids'][index] == 1
        assert case['input_ids'][0] == 2 and case['input_ids'][-1] == 3
        assert all(case['input_ids'][p] == 1 for p in case['masked_positions'])
    assert all(c['target'] not in {0, 1, 2, 3} for c in cases)


def test_unicode_offsets_whitespace_punctuation_and_multiple_subwords():
    text = '  Königs-tochter,  geht! '
    spans = grammar.word_spans(text)
    assert [text[a:b] for a, b in spans] == ['Königs-tochter', ',', 'geht', '!']
    offsets = [(0, 2), (2, 5), (5, 16), (16, 17), (17, 19), (19, 21), (21, 23), (23, 24), (24, 25)]
    _, groups = grammar.map_offsets(text, offsets)
    assert groups == [0, 0, 0, 1, 2, 2, 2, 3, 3]
    assert grammar.word_spans("can't e\u0301lan") == [(0, 5), (6, 11)]
    with pytest.raises(ValueError, match='multiple_word'):
        grammar.map_offsets('cat dog', [(0, 7)])
    with pytest.raises(ValueError, match='zero_offset'):
        grammar.map_offsets('cat', [(0, 0)])


def test_encoding_never_truncates_scores_special_or_silently_unknown():
    tok = Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(['the princess walks . the prince walks .'], trainers.BpeTrainer(
        vocab_size=40, special_tokens=['<pad>', '<mask>', '<bos>', '<eos>', '<unk>']))
    tok.enable_truncation(3)
    encoded = grammar.encode_sentence(tok, 'the princess walks .', 32)
    assert encoded['input_ids'][0] == 2 and encoded['input_ids'][-1] == 3
    assert len(encoded['input_ids']) > 3
    with pytest.raises(ValueError, match='over_checkpoint'):
        grammar.encode_sentence(tok, 'the princess walks .', 3)
    with pytest.raises(ValueError, match='unknown_or_special'):
        grammar.encode_sentence(tok, '漢', 32)


@pytest.mark.parametrize('position', ['none', 'sinusoidal'])
def test_native_mlm_only_no_decoder_or_updates_and_batch_independence(monkeypatch, position):
    torch.set_num_threads(1)
    model = V51(Config(d=8, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
                      decoder_layers=1, dropout=0., max_len=32, vocabs={'english': 12},
                      encoder_position=position)).eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    def forbidden(*args, **kwargs):
        raise AssertionError('No decoder/shared/reconstruction path allowed')
    monkeypatch.setattr(model, 'forward', forbidden)
    monkeypatch.setattr(model.dec['english'], 'forward', forbidden)
    monkeypatch.setattr(model.shared, 'forward', forbidden)
    encoded = {'input_ids': [2, 5, 6, 7, 8, 3], 'word_groups': [0, 0, 1, 2], 'word_units': 3}
    seen = []
    handle = model.emb['english'].register_forward_pre_hook(lambda module, args: seen.extend(args[0].tolist()))
    a = grammar.score_encoded(model, 'english', encoded, bs=1)
    b = grammar.score_encoded(model, 'english', encoded, bs=3)
    handle.remove()
    assert a['sum_pll'] == pytest.approx(b['sum_pll'], abs=2e-6)
    assert a['content_tokens'] == 4
    assert seen[:4] == [c['input_ids'] for c in grammar.pll_cases(encoded)]
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in state.items())
    assert all(p.grad is None for p in model.parameters())


def test_label_swap_ties_and_unigram_use_only_content():
    assert grammar.preference(-10., -11.) == 1
    assert grammar.preference(-11., -10.) == 0
    assert grammar.preference(-10., -10. + 1e-9) == .5
    assert grammar.preference(-10., -10. + 1e-7) == 0
    a = {'input_ids': [2, 5, 6, 3]}
    counts = [100000, 100000, 100000, 100000, 1, 4, 2]
    first = grammar.unigram_pll(a, counts)
    counts[:4] = [0] * 4
    assert grammar.unigram_pll(a, counts) == first


def test_freeze_disjoint_sentence_ids_reproducible_and_cluster_paired_bootstrap():
    rows = [{'id': f'p/{i}', 'language': 'english', 'phenomenon': 'p',
             'good': f'good {i}', 'bad': f'bad {i}'} for i in range(100)]
    a = grammar.partition_rows(rows)
    b = grammar.partition_rows(list(reversed(rows)))
    assert a['selection_sha256'] == b['selection_sha256']
    dev = set(a['ids']['english']['dev']); final = set(a['ids']['english']['final'])
    assert len(dev) == 20 and len(final) == 50 and not dev & final
    scored = [{**rows[i], 'preference': 1., 'unigram_preference': 0.} for i in range(4)]
    result = grammar.paired_comparison(scored, 50)
    assert result['model_minus_unigram'] == 1
    assert result['ci95'] == [1, 1]
    assert result['macro_ci95'] == [1, 1]
    scored[1]['good'] = scored[0]['good']
    assert sorted(map(len, grammar.sentence_clusters(scored))) == [1, 1, 2]


def test_unigram_same_vocabulary_different_training_source_rejected():
    assets = {'checkpoint_train_fingerprint': {'sha256': 'abc', 'bytes': 123},
              'tokenizer': {'sha256': 'tokenizer'}}
    cache = {'counts': [0, 0, 0, 0, 2, 5], 'contract': {
        'train': {'sha256': 'abc', 'bytes': 123}, 'vocab_size': 6, 'max_len': 32}}
    assert grammar.validate_unigram(cache, assets, 6, 32) == cache['counts']
    cache['contract']['train']['sha256'] = 'different'
    with pytest.raises(ValueError, match='training source'):
        grammar.validate_unigram(cache, assets, 6, 32)


def test_end_to_end_tiny_cpu_artifact_binding_scores_and_label_swap(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    tok = Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(['the princess walks . the prince walk .'], trainers.BpeTrainer(
        vocab_size=40, special_tokens=['<pad>', '<mask>', '<bos>', '<eos>', '<unk>']))
    tok_path = tmp_path / 'tokenizer.json'; tok.save(str(tok_path))
    cfg = Config(d=8, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
                 decoder_layers=1, dropout=0., max_len=32, vocabs={'english': tok.get_vocab_size()},
                 encoder_position='sinusoidal')
    model = V51(cfg).eval()
    train = tmp_path / 'en_train.jsonl'; train.write_text('{"input_ids":[2,5,6,3]}\n')
    train_identity = grammar.identity(train)
    checkpoint = tmp_path / 'tiny.pt'
    torch.save({'model_config': asdict(cfg), 'model': model.state_dict(), 'step': 1,
                'extra': {'training_state': {'content_tokens_by_modality': {'english': 2},
                    'contract': {'model_config': asdict(cfg), 'run_config': {'active_languages': ['english']},
                                 'data_fingerprints': {'english': {'train': train_identity}}}}}}, checkpoint)
    data_manifest = tmp_path / 'data_manifest.json'
    grammar.save_new(data_manifest, {'language': 'en', 'outputs': {train.name: train_identity},
                                    'tokenizer': grammar.identity(tok_path)})
    counts = [0] * 4 + [1] * (tok.get_vocab_size() - 4)
    cache = tmp_path / 'unigram.json'
    grammar.save_new(cache, {'counts': counts, 'contract': {'train': train_identity,
                       'vocab_size': tok.get_vocab_size(), 'max_len': 32}})
    base = tmp_path / 'benchmark'; (base / 'english').mkdir(parents=True)
    grammar.save_new(base / 'source_manifest.json', {'fixture': True})
    row = {'id': 'fixture/0', 'language': 'english', 'benchmark': 'fixture', 'phenomenon': 'agreement',
           'category': 'agreement', 'good': 'the princess walks .', 'bad': 'the princess walk .'}
    args = SimpleNamespace(device='cpu', bs=3, max_seconds=30, bootstrap=20, out=tmp_path/'score.json',
                           benchmark_dir=base, lang='english', split='dev', ckpt=checkpoint,
                           tokenizer=tok_path, expected_tokenizer_sha256=None, data_manifest=data_manifest,
                           unigram_cache=cache)
    def freeze_one(value):
        pairs = base/'english/pairs.jsonl'; pairs.write_text(json.dumps(value)+'\n', encoding='utf-8')
        ids = {'english': {'dev': ['fixture/0'], 'final': []}}
        manifest = {'ids': ids, 'selection_sha256': grammar.digest(ids),
                    'source_manifest': grammar.identity(base/'source_manifest.json'),
                    'pairs_files': {'english': grammar.identity(pairs)}}
        (base/'split_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    freeze_one(row)
    a = grammar.evaluate(args)
    freeze_one({**row, 'good': row['bad'], 'bad': row['good']})
    args.out = tmp_path/'swapped.json'
    b = grammar.evaluate(args)
    assert a['coverage']['scored_pairs'] == 1
    assert a['asset_verification']['verified']
    assert a['rows'][0]['good_score'] == b['rows'][0]['bad_score']
    assert a['rows'][0]['bad_score'] == b['rows'][0]['good_score']
    assert a['rows'][0]['preference'] + b['rows'][0]['preference'] == 1
    assert a['baseline_status'] == 'complete'
    assert not a['capability_gate_evaluated']
    # Verify CUDA dispatch without allocating CUDA tensors or accessing a GPU.
    original_loader = grammar.load_model
    received = []
    def cpu_surrogate(path, device):
        received.append(device)
        return original_loader(path, 'cpu')
    monkeypatch.setattr(grammar, 'load_model', cpu_surrogate)
    args.device = 'cuda'
    args.out = tmp_path/'cuda_dispatch_mock.json'
    c = grammar.evaluate(args)
    assert received == ['cuda']
    assert c['runtime']['device'] == 'cuda'
    assert c['rows'][0]['good_score'] == b['rows'][0]['good_score']


def test_cpu_default_and_cuda_cli_option():
    flags = ['evaluate', '--ckpt', 'c', '--tokenizer', 't', '--data-manifest', 'm',
             '--benchmark-dir', 'b', '--out', 'o', '--lang', 'english']
    assert grammar.parser().parse_args(flags).device == 'cpu'
    args = grammar.parser().parse_args(flags + ['--device', 'cuda', '--bs', '128', '--bootstrap', '2000'])
    assert args.device == 'cuda' and args.bs == 128 and args.bootstrap == 2000
