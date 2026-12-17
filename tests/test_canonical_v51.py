import sys
from pathlib import Path
import json
import torch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.train_canonical_v51 import candidate_implementation, read_mapping
from scripts import train_v51 as baseline
from slll.model_v51 import Config, V51


def test_tied_input_and_inference_state_compatibility(tmp_path):
    alignment=tmp_path/'mapping.json'
    alignment.write_text('{}')
    original=baseline.V51
    cfg=Config(d=16,heads=2,enc_layers=1,shared_layers=1,private_layers=1,
               decoder_layers=1,dropout=0,vocabs={'english':8,'german':8},encoder_position='sinusoidal')
    with candidate_implementation({i:i for i in range(8)},alignment):
        model=baseline.V51(cfg).eval()
        assert model.emb['english'] is model.emb['german']
        assert model.enc['english'] is model.enc['german']
        assert model.priv['english'] is not model.priv['german']
        x=torch.tensor([[2,4,5,3]])
        with torch.no_grad():
            a=model.encode('english',x,x.eq(0))['s']
            b=model.encode('german',x,x.eq(0))['s']
            assert torch.equal(a,b)
            restored=V51(cfg).eval()
            restored.load_state_dict(model.state_dict())
            assert torch.equal(b,restored.encode('german',x,x.eq(0))['s'])
    assert baseline.V51 is original


def test_mapping_must_cover_train_vocab_and_match_source(tmp_path):
    for prefix in ['en','de']:
        (tmp_path/f'{prefix}_train.jsonl').write_text('{"input_ids":[2,4,5,3]}\n')
    record={'target_to_source':{'4':5,'5':4},'source_hashes':{
        mod+'_train':baseline.fingerprint(tmp_path/f'{prefix}_train.jsonl')['sha256']
        for mod,prefix in [('english','en'),('german','de')]}}
    path=tmp_path/'map.json';path.write_text(json.dumps(record))
    assert read_mapping(path,tmp_path,6)[4]==5
    record['source_hashes']['german_train']='wrong'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='declared training'):
        read_mapping(path,tmp_path,6)
