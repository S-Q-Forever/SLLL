"""CPU tests for reference isolation, original routes and autoregressive stopping."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import evaluate_original_generation as generation
from slll.model_v51 import Config, V51


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def model():
    torch.manual_seed(4)
    return V51(Config(d=8, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
        decoder_layers=1, dropout=0., max_len=8, encoder_position='none',
        vocabs={'english': 10, 'german': 10})).eval()


def constant_output(model, language, token):
    with torch.no_grad():
        model.dec[language].head.weight.zero_()
        model.dec[language].head.bias.fill_(-10.)
        model.dec[language].head.bias[token] = 10.


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def resources(tmp_path, model):
    vocab = {word: i for i, word in enumerate(['<pad>', '<mask>', '<bos>', '<eos>',
                                            'the', 'cat', 'runs', 'die', 'katze', 'rennt'])}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token='<mask>'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(['<pad>', '<mask>', '<bos>', '<eos>'])
    tok = tmp_path / 'tokenizer.json'; tokenizer.save(str(tok))
    checkpoint = tmp_path / 'model.pt'
    torch.save({'model_config': asdict(model.cfg), 'model': model.state_dict(),
                'checkpoint_version': 2, 'step': 0}, checkpoint)
    source = tmp_path / 'source.jsonl'
    write_rows(source, [{'id': 'a', 'text': 'the cat runs the cat'}])
    return checkpoint, tok, source


@pytest.mark.parametrize('mode', ['normal', 'shared', 'none'])
def test_monolingual_memory_matches_existing_original_forward(model, mode):
    ids = torch.tensor([[2, 4, 5, 3]])
    prefix = torch.tensor([[2, 4]])
    with torch.inference_mode():
        memory, pad = generation.memory_for(model, 'english', 'english', ids[0].tolist(), mode)
        actual = model.dec['english'](prefix, memory, pad)
        expected = model('english', ids, prefix, ids.eq(0), mode)['logits']
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_cross_uses_target_decoder_and_target_null_private_and_stops_eos(model):
    constant_output(model, 'english', 4)
    constant_output(model, 'german', 3)
    calls = {'english': 0, 'german': 0}
    handles = []
    for language in calls:
        def count(module, args, output, language=language):
            calls[language] += 1
        handles.append(model.dec[language].register_forward_hook(count))
    merge_inputs = []
    handles.append(model.merge['german'].register_forward_pre_hook(lambda module, args: merge_inputs.append(args)))
    result = generation.generate_sample(model, 'english', 'german', [2, 4, 5, 3], max_new_tokens=6)
    for handle in handles:
        handle.remove()
    assert result['prompt_ids'] == [2] and result['generated_ids'] == [3]
    assert result['stop_reason'] == 'eos'
    assert calls == {'english': 0, 'german': 1}
    shared, private, pad = merge_inputs[0]
    torch.testing.assert_close(private, model.null_p['german'].expand_as(shared))
    assert pad.shape == (1, 4)


def test_loop_and_position_limit_are_reported_without_gold_length(model):
    constant_output(model, 'english', 4)
    result = generation.generate_sample(model, 'english', 'english', [2, 5, 3],
                                        mode='normal', max_new_tokens=100)
    assert result['generated_ids'] == [4] * 7
    assert len(result['full_ids']) == model.cfg.max_len
    assert result['stop_reason'] == 'model_length_limit'
    diagnostics = generation.output_diagnostics(result, special_ids={0, 1, 2, 3}, unknown_ids=set())
    assert diagnostics['non_EOS_at_limit'] and diagnostics['non_EOS_repeated_tail']
    assert diagnostics['adjacent_repeat_fraction'] == 1.


def test_reference_file_changes_do_not_change_free_generation(tmp_path, model, monkeypatch):
    constant_output(model, 'german', 3)
    checkpoint, tok, source = resources(tmp_path, model)
    reference = tmp_path / 'reference.jsonl'
    events = []
    original_generate, original_read = generation.generate_sample, generation.read_rows
    def track_generate(*args, **kwargs):
        events.append('generate')
        return original_generate(*args, **kwargs)
    def track_read(path, *args, **kwargs):
        if Path(path) == reference:
            events.append('reference')
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(generation, 'generate_sample', track_generate)
    monkeypatch.setattr(generation, 'read_rows', track_read)
    results = []
    for index, text in enumerate(['die katze', 'katze rennt']):
        write_rows(reference, [{'id': 'a', 'text': text}])
        args = generation.parser().parse_args(['--ckpt', str(checkpoint), '--task', 'cross',
            '--source-lang', 'english', '--target-lang', 'german', '--source-data', str(source),
            '--source-tokenizer', str(tok), '--target-tokenizer', str(tok),
            '--reference-data', str(reference), '--out', str(tmp_path / f'output{index}.json')])
        result = generation.evaluate(args)
        results.append(result['records'][0])
        assert result['summary']['shared']['teacher_forced_separate']['predicted_tokens'] == 3
    assert events == ['generate', 'reference', 'generate', 'reference']
    assert results[0]['generation'] == results[1]['generation']
    assert results[0]['reference_text'] != results[1]['reference_text']
    assert results[0]['generation']['prompt_ids'] == [2]
    assert not results[0]['reference_used_during_generation']


def test_prefix_encoder_and_decoder_never_receive_hidden_suffix(tmp_path, model):
    constant_output(model, 'english', 3)
    checkpoint, tok, source = resources(tmp_path, model)
    write_rows(source, [{'id': 'a', 'text': 'the cat runs the cat'},
                        {'id': 'b', 'text': 'the cat cat runs runs'}])
    args = generation.parser().parse_args(['--ckpt', str(checkpoint), '--task', 'prefix',
        '--source-lang', 'english', '--source-data', str(source), '--source-tokenizer', str(tok),
        '--prefix-tokens', '2', '--mono-modes', 'shared', '--out', str(tmp_path / 'prefix.json')])
    result = generation.evaluate(args)
    first, second = result['records']
    assert first['encoder_input_ids'] == second['encoder_input_ids'] == [2, 4, 5]
    assert first['generation']['prompt_ids'] == second['generation']['prompt_ids'] == [2, 4, 5]
    assert first['generation'] == second['generation']
    assert first['reference_text'] != second['reference_text']
    assert first['teacher_forced']['predicted_tokens'] == 4  # three hidden tokens plus EOS
    assert first['teacher_forced']['supplied_prefix_content_excluded_from_loss'] == 2


def test_incompatible_research_snapshot_is_rejected(tmp_path, model):
    path = tmp_path / 'research.pt'
    torch.save({'snapshot_kind': 'geometric', 'model_config': asdict(model.cfg),
                'model': model.state_dict()}, path)
    with pytest.raises(ValueError, match='Research architecture'):
        generation.load_original(path)


def test_sinusoidal_checkpoint_is_rejected_by_original_campaign_gate(tmp_path, model):
    path = tmp_path / 'sinusoidal.pt'
    config = {**asdict(model.cfg), 'encoder_position': 'sinusoidal'}
    torch.save({'model_config': config, 'model': model.state_dict()}, path)
    with pytest.raises(ValueError, match="requires encoder_position='none'"):
        generation.load_original(path)


def test_explicit_sinusoidal_load_preserves_checkpoint_weights(tmp_path, model):
    path = tmp_path / 'sinusoidal.pt'
    config = {**asdict(model.cfg), 'encoder_position': 'sinusoidal'}
    torch.save({'model_config': config, 'model': model.state_dict()}, path)
    before = path.read_bytes()
    loaded, info = generation.load_original(path, expected_encoder_position='sinusoidal')
    assert loaded.cfg.encoder_position == info['expected_encoder_position'] == 'sinusoidal'
    assert loaded.state_dict().keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value)
    assert path.read_bytes() == before


def test_evaluate_passes_explicit_position_expectation_and_records_it(tmp_path, model):
    constant_output(model, 'english', 3)
    checkpoint, tok, source = resources(tmp_path, model)
    payload = torch.load(checkpoint, weights_only=False)
    payload['model_config']['encoder_position'] = 'sinusoidal'
    torch.save(payload, checkpoint)
    args = generation.parser().parse_args(['--ckpt', str(checkpoint), '--task', 'mono',
        '--source-lang', 'english', '--source-data', str(source), '--source-tokenizer', str(tok),
        '--mono-modes', 'normal', '--expected-encoder-position', 'sinusoidal',
        '--out', str(tmp_path / 'position.json')])
    result = generation.evaluate(args)
    assert result['checkpoint']['expected_encoder_position'] == 'sinusoidal'
    assert result['checkpoint']['model_config']['encoder_position'] == 'sinusoidal'
    assert result['records'][0]['generation']['generated_ids'] == [3]


def test_unk_only_output_is_empty_without_rewriting_raw_prediction():
    prediction = {'generated_ids': [4, 3], 'stop_reason': 'eos'}
    ordinary = generation.output_diagnostics(prediction, special_ids={0, 1, 2, 3}, unknown_ids=set())
    assert not ordinary['empty_content'] and ordinary['generated_content_tokens'] == 1
    unknown = generation.output_diagnostics(prediction, special_ids={0, 1, 2, 3, 4}, unknown_ids={4})
    assert unknown['empty_content'] and unknown['generated_content_tokens'] == 0
    assert unknown['unknown_token_count'] == 1 and unknown['unexpected_special_tokens'] == {'4': 1}
    assert prediction['generated_ids'] == [4, 3]


def test_evaluator_reads_real_tokenizer_unk_metadata_and_does_not_mask_it(tmp_path, model):
    constant_output(model, 'english', 4)
    checkpoint, tokenizer_path, source = resources(tmp_path, model)
    vocab = {word: i for i, word in enumerate(['<pad>', '<mask>', '<bos>', '<eos>',
                                            '<unk>', 'cat', 'runs', 'die', 'katze', 'rennt'])}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token='<unk>'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(['<pad>', '<mask>', '<bos>', '<eos>', '<unk>'])
    tokenizer.save(str(tokenizer_path))
    write_rows(source, [{'id': 'a', 'text': 'cat runs'}])
    args = generation.parser().parse_args(['--ckpt', str(checkpoint), '--task', 'mono',
        '--source-lang', 'english', '--source-data', str(source), '--source-tokenizer', str(tokenizer_path),
        '--mono-modes', 'normal', '--max-new-tokens', '2', '--out', str(tmp_path / 'unk.json')])
    result = generation.evaluate(args)
    row = result['records'][0]
    assert result['decoding']['target_special_token_ids'] == [0, 1, 2, 3, 4]
    assert result['decoding']['target_unknown_token_ids'] == [4]
    assert row['generation']['generated_ids'] == [4, 4]  # no masking or replacement
    assert row['generated_text'] == '' and row['generated_text_with_special_tokens'] == '<unk> <unk>'
    assert row['diagnostics']['empty_content'] and row['diagnostics']['unknown_token_count'] == 2
    assert result['summary']['normal']['empty_content_rate'] == 1.
    assert result['summary']['normal']['unknown_token_count'] == 2
