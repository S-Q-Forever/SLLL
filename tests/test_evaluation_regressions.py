"""CPU regressions for previously incorrect evaluation measurements."""
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import eval_v51 as ev
from slll.model_v51 import Config, V51


@pytest.fixture
def model():
    torch.set_num_threads(1)
    return V51(Config(d=16, heads=2, enc_layers=1, shared_layers=1,
                      private_layers=1, decoder_layers=1, dropout=0,
                      vocabs={'english':32, 'german':32}, encoder_position='sinusoidal')).eval()


def test_masked_pooling_is_independent_of_batch_padding(model):
    data = [[2, 5, 3], [2, 6, 7, 8, 9, 10, 3], [2, 8, 3]]
    individual = ev.encode_pooled(model, 'english', data, batch_size=1)
    batched = ev.encode_pooled(model, 'english', data, batch_size=3)
    for expected, actual in zip(individual, batched):
        torch.testing.assert_close(expected, actual, atol=2e-6, rtol=2e-6)
        assert not actual.requires_grad
    assert all(parameter.grad is None for parameter in model.parameters())


def test_direction_labels_and_per_sample_ranks_are_correct():
    en = torch.eye(3)
    de = torch.tensor([[.8, .6, 0], [.72, .7, .1], [.72, .1, .7]])
    result = ev.bilingual_retrieval(en, de, ['a', 'b', 'c'], batch_size=2)
    assert result['en_to_de']['R@1'] == 1.0
    assert result['de_to_en']['R@1'] == pytest.approx(1/3)
    assert [row['rank'] for row in result['en_to_de']['per_sample']] == [1, 1, 1]
    assert result['de_to_en']['per_sample'][1]['top1_pair_id'] == 'a'
    for direction in ('en_to_de', 'de_to_en'):
        single = ev.bilingual_retrieval(en, de, ['a', 'b', 'c'], batch_size=1)[direction]
        assert single == result[direction]


def test_pairing_joins_ids_and_rejects_invalid_candidates():
    en = [{'id':1, 'text':'hello'}, {'id':2, 'text':'world'}]
    de = [{'id':2, 'text':'Welt'}, {'id':1, 'text':'Hallo'}]
    _, aligned, pair_ids, field = ev.align_pairs(en, de)
    assert [row['text'] for row in aligned] == ['Hallo', 'Welt']
    assert pair_ids == [1, 2] and field == 'id'
    for other in (de[:1], [de[0], de[0]], [{'id':3}, {'id':4}], []):
        with pytest.raises(ValueError):
            ev.align_pairs(en, other)
    with pytest.raises(ValueError, match='Pair IDs missing'):
        ev.align_pairs([{'text':'hello'}], [{'text':'Hallo'}])


def test_invalid_tokens_are_rejected_before_truncation():
    for sequence in ([2, 0, 3], [2, 1, 3], [2, 2, 3], [2, 3, 3], [2, 3],
                     [2, -1, 3], [2, 32, 3], [2, True, 3], [2, 6], []):
        with pytest.raises(ValueError):
            ev.processed_sequences([{'input_ids':sequence}], 32)
    with pytest.raises(ValueError):
        ev.dog_sequences([{'tokens':[4, 5, 250]}], 256, max_tokens=1)
    assert ev.processed_sequences([{'input_ids':[2, 4, 5, 6, 3]}], 32, 2) == [[2,4,5,3]]


def test_text_tokenization_adds_special_tokens_once_and_rejects_reserved_content():
    tokenizer = Tokenizer(models.WordLevel({'[PAD]':0, '[MASK]':1, '[BOS]':2, '[EOS]':3,
                                           '[UNK]':4, 'hello':5}, unk_token='[UNK]'))
    tokenizer.add_special_tokens(['[PAD]', '[MASK]', '[BOS]', '[EOS]', '[UNK]'])
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single='[BOS] $A [EOS]', special_tokens=[('[BOS]',2), ('[EOS]',3)])
    assert tokenizer.encode('hello').ids == [2,5,3]
    assert ev.text_ids('hello', tokenizer, 6) == [2,5,3]
    for reserved in ('[PAD]', '[MASK]', '[BOS]', '[EOS]'):
        with pytest.raises(ValueError, match='reserved'):
            ev.text_ids('hello ' + reserved, tokenizer, 6, max_tokens=1)


def test_random_query_restores_parameters_and_rng_even_after_error(model):
    original = model.q_shared.clone()
    parameter_id = id(model.q_shared)
    cpu_rng, numpy_rng, python_rng = torch.get_rng_state(), np.random.get_state(), random.getstate()
    with pytest.raises(RuntimeError):
        with ev.random_shared_query(model):
            assert not torch.equal(original, model.q_shared)
            raise RuntimeError('simulated evaluation failure')
    assert id(model.q_shared) == parameter_id
    torch.testing.assert_close(model.q_shared, original, rtol=0, atol=0)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert np.array_equal(numpy_rng[1], np.random.get_state()[1])
    assert python_rng == random.getstate()


def test_interventions_use_valid_donors_and_token_weighted_batch_invariant_loss(model):
    data = [[2, 5, 3], [2, 6, 7, 8, 3], [2, 9, 3], [2, 11, 3], [2, 10, 11, 12, 3]]
    permutation = ev.same_length_permutation(data)
    assert sorted(permutation) == list(range(len(data)))
    assert all(i != donor and len(data[i]) == len(data[donor]) for i, donor in enumerate(permutation))
    solo, protocol = ev.interventions(model, 'english', data, batch_size=1)
    batched, _ = ev.interventions(model, 'english', data, batch_size=3)
    assert batched == pytest.approx(solo, abs=2e-6)
    assert protocol['swapped_samples'] == len(data)
    assert protocol['target_tokens'] == sum(len(seq)-1 for seq in data)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert ev.same_length_permutation([[2, 5, 3], [2, 6, 7, 3]]) == [0, 1]


def test_checkpoint_config_restored_and_task_checked(model, tmp_path):
    checkpoint = tmp_path / 'model.pt'
    torch.save({'model':model.state_dict(), 'model_config':asdict(model.cfg), 'step':7}, checkpoint)
    cpu_rng = torch.get_rng_state()
    loaded, metadata = ev.load_model(checkpoint, 'en_de')
    assert metadata['step'] == 7
    assert loaded.cfg.encoder_position == 'sinusoidal'
    assert loaded.cfg.d == 16
    assert torch.equal(cpu_rng, torch.get_rng_state())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match='modalities'):
        ev.load_model(checkpoint, 'en_dog')


def test_effective_rank_uses_entropy_not_participation_ratio():
    # Centered singular values are sqrt(2)*[3,1].
    embedding = torch.tensor([[3.,0], [-3.,0], [0,1.], [0,-1.]])
    result = ev.rank_statistics(embedding)
    expected = np.exp(-(.75*np.log(.75) + .25*np.log(.25)))
    assert result['effective_rank'] == pytest.approx(expected)
    assert result['singular_value_participation_ratio'] == pytest.approx(1.6)


def test_cpu_end_to_end_keeps_outputs_and_records_fixed_candidates(model, tmp_path, monkeypatch):
    checkpoint = tmp_path / 'model.pt'
    torch.save({'model':model.state_dict(), 'model_config':asdict(model.cfg), 'step':7}, checkpoint)
    tokenizer = Tokenizer(models.WordLevel({'[PAD]':0, '[MASK]':1, '[BOS]':2, '[EOS]':3,
                                           '[UNK]':4, 'hello':5, 'world':6, 'Hallo':7, 'Welt':8}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    token_path = tmp_path / 'tokenizer.json'
    tokenizer.save(str(token_path))
    en, de = tmp_path / 'en.jsonl', tmp_path / 'de.jsonl'
    en.write_text('\n'.join(json.dumps(x) for x in [{'id':1,'text':'hello'}, {'id':2,'text':'hello world'}]), encoding='utf-8')
    de.write_text('\n'.join(json.dumps(x) for x in [{'id':2,'text':'Hallo Welt'}, {'id':1,'text':'Hallo'}]), encoding='utf-8')
    output = tmp_path / 'result.json'
    args = ev.parser().parse_args(['--ckpt',str(checkpoint),'--out',str(output),'--task','en_de',
                                  '--device','cpu','--batch-size','1','--en-data',str(en),'--de-data',str(de),
                                  '--en-tokenizer',str(token_path),'--de-tokenizer',str(token_path)])
    monkeypatch.chdir(tmp_path)
    result = ev.evaluate(args)
    assert result['metadata']['candidate_ids'] == [1,2]
    assert result['metadata']['candidate_count'] == 2
    assert result['metadata']['checkpoint']['model_config']['d'] == 16
    assert result['metadata']['inputs']['en_data']['sha256'] == ev.file_identity(en)['sha256']
    assert len(result['shared']['en_to_de']['per_sample']) == 2
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        ev.evaluate(args)
    assert output.read_bytes() == original
    ev.write_result(output, {'replacement':True}, overwrite=True)
    assert json.loads(output.read_text()) == {'replacement':True}


def test_empty_dataset_is_rejected(tmp_path):
    path = tmp_path / 'empty.jsonl'
    path.write_text('\n', encoding='utf-8')
    with pytest.raises(ValueError, match='empty'):
        ev.read_jsonl(path)


def test_dog_cpu_end_to_end_uses_processed_validation_ids(tmp_path):
    model = V51(Config(d=16, heads=2, enc_layers=1, shared_layers=1, private_layers=1,
                      decoder_layers=1, dropout=0, vocabs={'english':32,'dog':32})).eval()
    checkpoint = tmp_path / 'dog.pt'
    torch.save({'model':model.state_dict(), 'model_config':asdict(model.cfg)}, checkpoint)
    tokenizer = Tokenizer(models.WordLevel({'[PAD]':0,'[MASK]':1,'[BOS]':2,'[EOS]':3,
                                           '[UNK]':4,'rest':5,'play':6}, unk_token='[UNK]'))
    token_path = tmp_path / 'tokenizer.json'
    tokenizer.save(str(token_path))
    dog, val, queries = tmp_path / 'dog.jsonl', tmp_path / 'val.jsonl', tmp_path / 'queries.json'
    dog.write_text('\n'.join(json.dumps(x) for x in [
        {'sample_id':'a','tokens':[1,2],'activity':'rest'},
        {'sample_id':'b','tokens':[3,4,5],'activity':'play'}]), encoding='utf-8')
    val.write_text('\n'.join(json.dumps(x) for x in [
        {'input_ids':[2,5,6,3]}, {'input_ids':[2,7,8,3]}]), encoding='utf-8')
    queries.write_text(json.dumps({'rest':['rest'],'play':['play','play']}), encoding='utf-8')
    args = ev.parser().parse_args(['--ckpt',str(checkpoint),'--out',str(tmp_path/'result.json'),
        '--task','en_dog','--device','cpu','--batch-size','1','--en-tokenizer',str(token_path),
        '--dog-data',str(dog),'--dog-val',str(val),'--queries',str(queries)])
    result = ev.evaluate(args)
    assert result['metadata']['inputs']['dog_val']['path'] == str(val.resolve())
    assert result['metadata']['query_counts'] == [1,2]
    assert result['shared']['n'] == 2
    assert len(result['shared']['scores']) == 2
    assert result['recon_protocol']['target_tokens'] == 6
    assert result['recon_protocol']['swapped_samples'] == 2
    assert all(np.isfinite(value) for value in result['recon'].values())
