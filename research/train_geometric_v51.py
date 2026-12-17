"""Unpaired architecture integration pilot with frozen geometric word inputs."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from research.geometric_v51 import build_from_alignment,texts_to_sequences,monolingual_objective,save_snapshot
from research.word_geometry import select_training_text,fingerprint
from scripts.train_v51 import get,pad,mk


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--alignment-dir',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--steps',type=int,default=300)
    ap.add_argument('--bs',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--geometry-weight',type=float,default=10.)
    ap.add_argument('--lr',type=float,default=2e-5)
    ap.add_argument('--p',type=float,default=.4)
    args=ap.parse_args()
    if min(args.steps,args.bs)<1 or args.geometry_weight<0 or not 0<=args.p<=1:
        raise ValueError('Invalid training settings')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    lock=ROOT/'.cuda-training.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(json.dumps({'pid':os.getpid(),'out':str(out)}))
    try:
        torch.set_num_threads(4)
        torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
        torch.use_deterministic_algorithms(True)
        model=build_from_alignment(args.alignment_dir,seed=args.seed,max_len=128)
        data={};provenance={}
        for modality,prefix in [('english','en'),('german','de')]:
            texts,audit=select_training_text(ROOT.parent/f'SLLL/data/processed/{prefix}_train.txt',
                       ROOT/f'data/processed/{prefix}_train.jsonl',
                       [ROOT/f'data/processed/{prefix}_{s}.jsonl' for s in ['valid','test']])
            sequences,coverage=texts_to_sequences(model,texts,modality,max_length=128)
            data[modality]=[seq for seq in sequences if len(seq)>2]
            provenance[modality]={'training':audit,'coverage':coverage,'retained_rows':len(data[modality])}
        config={**vars(args),'out':str(out),'alignment_dir':str(args.alignment_dir.resolve()),
                'precision':'bf16','max_len':128,'objective':'normal + 0.5 shared-only + 0.5 MLM + lambda clean shared unit-vector squared L2',
                'paired_training':False,'common_spelling_anchors':False,'external_mono_pretraining':True}
        source={n:fingerprint(ROOT/n) for n in ['research/train_geometric_v51.py','research/geometric_v51.py','slll/model_v51.py']}
        manifest={'config':config,'data':provenance,'source':source,'alignment_manifest':fingerprint(args.alignment_dir/'manifest.json')}
        (out/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        model.to('cuda').train()
        optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=.01)
        start=time.monotonic();counts={'english':0,'german':0}
        with (out/'train.jsonl').open('x',encoding='utf-8') as log:
            for step in range(1,args.steps+1):
                optimizer.zero_grad(set_to_none=True)
                loss=torch.zeros((),device='cuda');terms={}
                for index,modality in enumerate(['english','german']):
                    seq=get(data[modality],step-1,args.bs,args.seed+index*1009)
                    ids,_=pad(seq);ids=ids.cuda();counts[modality]+=int(ids.ge(4).sum())
                    rng=random.Random(args.seed*100000+step*17+index)
                    pairs=[mk(row,rng) for row in ids]
                    masked,labels=[torch.stack(values) for values in zip(*pairs)]
                    rng=random.Random(args.seed*100000+step*31+index)
                    shared_rows=torch.tensor([rng.random()<args.p for _ in seq],device='cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        term,observed=monolingual_objective(model,modality,ids,masked,labels,shared_rows,
                                                           geometry_weight=args.geometry_weight)
                        loss=loss+term
                    terms[modality]={k:float(v.detach()) if isinstance(v,torch.Tensor) else v for k,v in observed.items()}
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite pilot loss')
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                if step%50==0 or step==args.steps:
                    record={'step':step,'loss':float(loss.detach()),'grad_norm':float(norm),
                            'terms':terms,'content_tokens':counts.copy(),'seconds':time.monotonic()-start,
                            'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
                    log.write(json.dumps(record)+'\n');log.flush();print(json.dumps(record),flush=True)
        save_snapshot(out/'final.pt',model,step=args.steps,optimizer=optimizer,
                      training_state={'config':config,'source':source,'content_tokens':counts,'elapsed_seconds':time.monotonic()-start})
    finally:
        lock.unlink()


if __name__=='__main__':main()
