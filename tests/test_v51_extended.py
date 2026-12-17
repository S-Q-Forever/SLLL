import sys,unittest,torch,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from slll.model_v51 import V51,Config
from slll.checkpoint import save_checkpoint,load_checkpoint
R=Path(__file__).resolve().parents[1]
class T(unittest.TestCase):
 def setUp(self):
  import tempfile
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
  self.cfg=Config(d=32,heads=4,enc_layers=1,shared_layers=1,private_layers=1,decoder_layers=1,dropout=0.0,vocabs={'english':64,'dog':32,'german':64});self.m=V51(self.cfg)
 def test03_private_transformers(self):self.assertIsNot(self.m.priv['english'],self.m.priv['dog'])
 def test05_private_extractors(self):self.assertIsNot(self.m.private_extract['english'],self.m.private_extract['german'])
 def test06_sequence_shape(self):
  x=torch.randint(1,64,(2,9));o=self.m('english',x,x[:,:-1],torch.zeros(2,9,dtype=torch.bool));self.assertEqual(tuple(o['s'].shape),(2,9,32));self.assertEqual(tuple(o['p'].shape),(2,9,32))
 def test07_private_grad(self):
  x=torch.randint(1,64,(2,7));self.m.zero_grad();self.m('english',x,x[:,:-1],torch.zeros(2,7,dtype=torch.bool))['logits'].sum().backward();self.assertIsNotNone(self.m.q_priv['english'].grad);self.assertIsNone(self.m.q_priv['dog'].grad)
 def test08_shared_grad(self):
  self.m.zero_grad();e=torch.randint(1,64,(2,7));d=torch.randint(1,32,(2,7));self.m('english',e,e[:,:-1],torch.zeros(2,7,dtype=torch.bool))['logits'].sum().backward();g1=self.m.q_shared.grad.clone();self.m.zero_grad();self.m('dog',d,d[:,:-1],torch.zeros(2,7,dtype=torch.bool))['logits'].sum().backward();self.assertTrue(g1.abs().sum()>0 and self.m.q_shared.grad.abs().sum()>0)
 def test09_german_private(self):
  x=torch.randint(1,64,(2,7));self.m.zero_grad();self.m('german',x,x[:,:-1],torch.zeros(2,7,dtype=torch.bool))['logits'].sum().backward();self.assertIsNotNone(self.m.q_priv['german'].grad);self.assertIsNone(self.m.q_priv['english'].grad)
 def test10_padding(self):
  ids=torch.tensor([[2,5,6,3,0,0],[2,7,8,9,10,3]]);pm=ids.eq(0);self.m.eval();o=self.m('english',ids,ids[:,:-1],pm);self.assertTrue(torch.isfinite(o['logits']).all())
 def test11_batch_single(self):
  self.m.eval();ids=torch.tensor([[2,5,6,7,3],[2,8,9,3,0]]);pm=ids.eq(0);o=self.m('english',ids,ids[:,:-1],pm);o1=self.m('english',ids[:1,:5],ids[:1,:-1],pm[:1,:5]);self.assertTrue(torch.allclose(o['logits'][0,:3],o1['logits'][0,:3],atol=1e-4))
 def test12_causal(self):
  self.m.eval();ids=torch.tensor([[2,5,6,7,3]]);pm=torch.zeros_like(ids,dtype=torch.bool);d1=ids[:,:-1];d2=d1.clone();d2[0,2]=9;a=self.m('english',ids,d1,pm);c=self.m('english',ids,d2,pm);self.assertTrue(torch.allclose(a['logits'][0,:2],c['logits'][0,:2],atol=1e-4))
 def test13_modes(self):
  x=torch.randint(1,64,(2,7));
  for mode in ['normal','shared','private','none']:
   o=self.m('english',x,x[:,:-1],torch.zeros(2,7,dtype=torch.bool),mode);self.assertTrue(torch.isfinite(o['logits']).all())
 def test14_pad_loss(self):
  logits=torch.randn(1,4,8);targets=torch.tensor([[1,2,0,0]]);import torch.nn.functional as F;self.assertTrue(torch.isfinite(F.cross_entropy(logits.reshape(-1,8),targets.reshape(-1),ignore_index=0)))
 def test15_checkpoint(self):
  p=Path(self.tmp.name)/'_t.pt';save_checkpoint(p,self.m,step=4,extra={'a':1});m2=V51(self.cfg);self.assertEqual(load_checkpoint(p,m2)['step'],4)
 def test16_no_nan(self):
  x=torch.randint(1,64,(2,7));o=self.m('english',x,x[:,:-1],torch.zeros(2,7,dtype=torch.bool));self.assertTrue(torch.isfinite(o['logits']).all() and torch.isfinite(o['mlm']).all())
 def test17_tokenizer(self):
  for n in ['en_bpe8192.json','de_bpe8192.json']:self.assertTrue((R/'data'/'tokenizers'/n).exists())
 def test18_data_no_leak(self):
  for p in ['en','dog','de']:
   sets={}
   for s in ['train','valid','test']:
    fn=R/'data'/'processed'/f'{p}_{s}.jsonl'
    if not fn.exists():fn=R/'data'/'processed'/f'{p}_val.jsonl'
    rows=[json.loads(x) for x in open(fn,encoding='utf-8')];sets[s]={hashlib.sha256(json.dumps(r['input_ids']).encode()).hexdigest() for r in rows}
   self.assertEqual(len(sets['train']&sets['valid']),0);self.assertEqual(len(sets['train']&sets['test']),0);self.assertEqual(len(sets['valid']&sets['test']),0)
if __name__=='__main__':unittest.main()
