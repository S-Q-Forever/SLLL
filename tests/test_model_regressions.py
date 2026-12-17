from dataclasses import asdict
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slll import Config, V51
from slll.checkpoint import save_checkpoint, load_checkpoint


def tiny(position='sinusoidal'):
    return V51(Config(d=16, heads=2, enc_layers=1, shared_layers=1,
                     private_layers=1, decoder_layers=1, dropout=0,
                     vocabs={'english':32,'german':32}, encoder_position=position)).eval()


def test_encoder_has_order_information_and_legacy_stays_compatible():
    torch.manual_seed(9)
    legacy=tiny('none')
    corrected=tiny()
    corrected.load_state_dict(legacy.state_dict(), strict=True)
    ids=torch.tensor([[2,5,6,7,3]])
    perm=torch.tensor([0,3,2,1,4])
    def representation(model,x):
        return model.encode('english',x,x.eq(0))['s'].mean(1)
    with torch.no_grad():
        assert torch.allclose(representation(legacy,ids),representation(legacy,ids[:,perm]),atol=1e-6)
        assert not torch.allclose(representation(corrected,ids),representation(corrected,ids[:,perm]),atol=1e-5)


def test_padded_sample_matches_single_on_valid_positions():
    model=tiny()
    batch=torch.tensor([[2,5,6,7,3],[2,8,3,0,0]])
    single=batch[1:2,:3]
    with torch.no_grad():
        both=model('english',batch,batch[:,:-1],batch.eq(0))
        one=model('english',single,single[:,:-1],single.eq(0))
    assert torch.allclose(both['logits'][1,:2],one['logits'][0],atol=1e-5)
    assert torch.allclose(both['s'][1,:3],one['s'][0],atol=1e-5)


def test_both_modalities_call_one_shared_module_and_query():
    model=tiny()
    seen=[]
    handle=model.shared.register_forward_hook(lambda module,args,out: seen.append(id(module)))
    x=torch.tensor([[2,5,3]])
    for modality in ['english','german']:
        model.zero_grad()
        model(modality,x,x[:,:-1],x.eq(0))['logits'].square().sum().backward()
        assert model.q_shared.grad.abs().sum()>0
    handle.remove()
    assert seen==[id(model.shared),id(model.shared)]
    assert [name for name,p in model.named_parameters(remove_duplicate=False) if p is model.q_shared]==['q_shared']


def test_checkpoint_records_architecture_and_rejects_wrong_config(tmp_path):
    model=tiny()
    path=tmp_path/'state.pt'
    save_checkpoint(path,model,step=3)
    loaded=load_checkpoint(path,tiny())
    assert loaded['model_config']==asdict(model.cfg)
    with pytest.raises(ValueError,match='model_config'):
        load_checkpoint(path,tiny('none'))


def test_invalid_mode_and_all_padding_fail_explicitly():
    model=tiny()
    x=torch.tensor([[2,5,3]])
    with pytest.raises(ValueError,match='mode'):
        model('english',x,x[:,:-1],None,'typo')
    x=torch.zeros(1,3,dtype=torch.long)
    with pytest.raises(ValueError,match='valid token'):
        model.encode('english',x,x.eq(0))


def test_legacy_checkpoint_cannot_silently_add_positions(tmp_path):
    path=tmp_path/'legacy.pt'
    save_checkpoint(path,tiny('none'))
    payload=torch.load(path,weights_only=False)
    del payload['model_config']
    torch.save(payload,path)
    load_checkpoint(path,tiny('none'))
    with pytest.raises(ValueError,match='legacy checkpoint'):
        load_checkpoint(path,tiny())
