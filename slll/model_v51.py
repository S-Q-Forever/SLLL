from dataclasses import dataclass,field
from typing import Dict,Optional
import math
import torch,torch.nn as nn,torch.nn.functional as F
@dataclass
class Config:
 d:int=256;heads:int=8;enc_layers:int=4;shared_layers:int=6;private_layers:int=4;decoder_layers:int=4;dropout:float=.1
 vocabs:Dict[str,int]=field(default_factory=lambda:{'english':8192,'dog':256})
 encoder_position:str='none'  # Legacy checkpoints have no encoder positions.
 max_len:int=256
 def __post_init__(self):
  if self.d < 2 or self.heads < 1 or self.d % self.heads:raise ValueError('d must be >= 2 and divisible by heads')
  if min(self.enc_layers,self.shared_layers,self.private_layers,self.decoder_layers)<1:raise ValueError('layer counts must be positive')
  if not 0 <= self.dropout < 1:raise ValueError('dropout must be in [0, 1)')
  if self.encoder_position not in {'none','sinusoidal'}:raise ValueError('unknown encoder_position')
  if self.max_len < 3:raise ValueError('max_len must be >= 3')
  if not self.vocabs or any(v <= 4 for v in self.vocabs.values()):raise ValueError('vocabularies must contain special and content tokens')

def sinusoidal_positions(length,dim,device,dtype):
 position=torch.arange(length,device=device,dtype=torch.float32)[:,None]
 scale=torch.exp(torch.arange(0,dim,2,device=device,dtype=torch.float32)*(-math.log(10000.0)/dim))
 out=torch.zeros(length,dim,device=device,dtype=torch.float32)
 out[:,0::2]=torch.sin(position*scale)
 out[:,1::2]=torch.cos(position*scale[:dim//2])
 return out.to(dtype=dtype)
class Stack(nn.Module):
 def __init__(self,d,layers,heads,drop=.1):
  super().__init__();self.net=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,heads,4*d,dropout=drop,activation='gelu',batch_first=True,norm_first=True),num_layers=layers,enable_nested_tensor=False);self.norm=nn.LayerNorm(d)
 def forward(self,x,pad=None):return self.norm(self.net(x,src_key_padding_mask=pad))
class Extractor(nn.Module):
 """Token-wise query-conditioned extractor. Output is [B,L,d], never pooled."""
 def __init__(self,d,drop=.1):
  super().__init__();self.gate=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1));self.proj=nn.Linear(d,d);self.ctx=nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,d));self.norm=nn.LayerNorm(d);self.drop=nn.Dropout(drop)
 def forward(self,h,q):
  b,n,d=h.shape;qq=q.expand(b,n,-1);g=torch.sigmoid(self.gate(torch.cat([h,qq],-1)));out=self.proj(h)*g+self.ctx(torch.cat([h,qq],-1));return self.norm(self.drop(out))
class Merge(nn.Module):
 def __init__(self,d,heads,drop):
  super().__init__();self.a=nn.MultiheadAttention(d,heads,dropout=drop,batch_first=True);self.b=nn.MultiheadAttention(d,heads,dropout=drop,batch_first=True);self.ns=nn.LayerNorm(d);self.np=nn.LayerNorm(d);self.g=nn.Linear(2*d,d)
 def forward(self,s,p,pad=None):
  sc,_=self.a(s,p,p,key_padding_mask=pad,need_weights=False);pc,_=self.b(p,s,s,key_padding_mask=pad,need_weights=False);s=self.ns(s+sc);p=self.np(p+pc);g=torch.sigmoid(self.g(torch.cat([s,p],-1)));return g*s+(1-g)*p
class Decoder(nn.Module):
 def __init__(self,vocab,d,layers,heads,drop,maxlen=256):
  super().__init__();self.emb=nn.Embedding(vocab,d,padding_idx=0);self.pos=nn.Embedding(maxlen,d);self.layers=nn.ModuleList([nn.TransformerDecoderLayer(d,heads,4*d,dropout=drop,activation='gelu',batch_first=True,norm_first=True) for _ in range(layers)]);self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,vocab);self.maxlen=maxlen
 def forward(self,ids,memory,pad=None):
  b,n=ids.shape
  if not 0<n<=self.maxlen:raise ValueError('decoder length outside configured max_len')
  x=self.emb(ids)+self.pos(torch.arange(n,device=ids.device))[None];causal=torch.triu(torch.ones(n,n,device=ids.device,dtype=torch.bool),1)
  for l in self.layers:x=l(x,memory,tgt_mask=causal,memory_key_padding_mask=pad)
  return self.head(self.norm(x))
class V51(nn.Module):
 def __init__(self,cfg:Config):
  super().__init__();self.cfg=cfg;d=cfg.d;self.emb=nn.ModuleDict({m:nn.Embedding(v,d,padding_idx=0) for m,v in cfg.vocabs.items()});self.enc=nn.ModuleDict({m:Stack(d,cfg.enc_layers,cfg.heads,cfg.dropout) for m in cfg.vocabs});self.q_shared=nn.Parameter(torch.randn(1,1,d)*.02);self.q_priv=nn.ParameterDict({m:nn.Parameter(torch.randn(1,1,d)*.02) for m in cfg.vocabs});self.shared_extract=Extractor(d,cfg.dropout);self.private_extract=nn.ModuleDict({m:Extractor(d,cfg.dropout) for m in cfg.vocabs});self.shared=Stack(d,cfg.shared_layers,cfg.heads,cfg.dropout);self.priv=nn.ModuleDict({m:Stack(d,cfg.private_layers,cfg.heads,cfg.dropout) for m in cfg.vocabs});self.merge=nn.ModuleDict({m:Merge(d,cfg.heads,cfg.dropout) for m in cfg.vocabs});self.dec=nn.ModuleDict({m:Decoder(v,d,cfg.decoder_layers,cfg.heads,cfg.dropout,maxlen=cfg.max_len) for m,v in cfg.vocabs.items()});self.mlm=nn.ModuleDict({m:nn.Linear(d,v) for m,v in cfg.vocabs.items()});self.null_s=nn.ParameterDict({m:nn.Parameter(torch.zeros(1,1,d)) for m in cfg.vocabs});self.null_p=nn.ParameterDict({m:nn.Parameter(torch.zeros(1,1,d)) for m in cfg.vocabs})
 def encode(self,m,ids,pad):
  if m not in self.cfg.vocabs:raise ValueError(f'unknown modality: {m}')
  if ids.ndim!=2 or ids.shape[0]==0 or not 0<ids.shape[1]<=self.cfg.max_len:raise ValueError('invalid input batch or sequence length')
  if pad is None:pad=ids.eq(0)
  if pad.shape!=ids.shape or pad.dtype!=torch.bool:raise ValueError('pad must be a boolean tensor matching ids')
  if pad.all(1).any():raise ValueError('each sequence needs at least one valid token')
  x=self.emb[m](ids)
  if self.cfg.encoder_position=='sinusoidal':x=x+sinusoidal_positions(ids.shape[1],self.cfg.d,ids.device,x.dtype)[None]
  h=self.enc[m](x,pad);s=self.shared_extract(h,self.q_shared);p=self.private_extract[m](h,self.q_priv[m]);z=self.shared(s,pad);r=self.priv[m](p,pad);return {'h':h,'s':z,'p':r}
 def forward(self,m,ids,dec_in,pad,mode='normal'):
  if mode not in {'normal','shared','private','none'}:raise ValueError(f'unknown mode: {mode}')
  if pad is None:pad=ids.eq(0)
  e=self.encode(m,ids,pad);s=e['s'];p=e['p'];ns=self.null_s[m].expand_as(s);np_=self.null_p[m].expand_as(p)
  if mode=='shared':p=np_
  elif mode=='private':s=ns
  elif mode=='none':s=ns;p=np_
  mem=self.merge[m](s,p,pad);logits=self.dec[m](dec_in,mem,pad);mlm=self.mlm[m](e['h']);return {'logits':logits,'mlm':mlm,'s':s,'p':p,'h':e['h']}
