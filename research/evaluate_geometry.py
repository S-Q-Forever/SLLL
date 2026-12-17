"""Fixed-candidate evaluation of already-fitted monolingual graph maps."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import eval_v51 as evaluation
from research.synthetic_grounding import score_both, load_token_map


def average_vectors(rows, token_ids, vectors):
    lookup={int(token):vectors[i] for i,token in enumerate(token_ids)}
    matrix=np.zeros((len(rows),vectors.shape[1]),np.float32)
    total=covered=0
    for i,row in enumerate(rows):
        content=[t for t in row if t>=4]
        selected=[lookup[t] for t in content if t in lookup]
        total+=len(content);covered+=len(selected)
        if selected:matrix[i]=np.mean(selected,axis=0)
    return torch.from_numpy(matrix), {'content_tokens':total,'covered_tokens':covered,
                                     'coverage':covered/max(1,total)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--alignment',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--synthetic',type=Path)
    ap.add_argument('--en-data',type=Path,default=Path(r'D:\SLLL\eval_data\flores4_devtest_eng_Latn.jsonl'))
    ap.add_argument('--de-data',type=Path,default=Path(r'D:\SLLL\eval_data\flores4_devtest_deu_Latn.jsonl'))
    args=ap.parse_args()
    mapping=json.loads(args.alignment.read_text(encoding='utf-8'))
    vectors=np.load(args.alignment.with_suffix('.npz'))
    if args.synthetic:
        en=evaluation.read_jsonl(args.synthetic/'evaluation/en_heldout.jsonl')
        de=evaluation.read_jsonl(args.synthetic/'evaluation/de_heldout.jsonl')
        em,dm=[x['input_ids'] for x in en],[x['input_ids'] for x in de]
        ei,di=[x['id'] for x in en],[x['id'] for x in de]
    else:
        en,de,ei,_=evaluation.align_pairs(evaluation.read_jsonl(args.en_data),evaluation.read_jsonl(args.de_data))
        di=ei
        et=Tokenizer.from_file(str(ROOT/'data/tokenizers/en_bpe8192.json'))
        dt=Tokenizer.from_file(str(ROOT/'data/tokenizers/de_bpe8192.json'))
        em=[evaluation.text_ids(x['text'],et,8192) for x in en]
        dm=[evaluation.text_ids(x['text'],dt,8192) for x in de]
    output={'method':mapping['method'],'alignment':evaluation.file_identity(args.alignment),
            'vectors':evaluation.file_identity(args.alignment.with_suffix('.npz')),
            'candidate_count':len(ei),'evaluation_only':True}
    for name,source,target in [('spectral_mean',vectors['source_token_vectors'],vectors['target_token_vectors']),
                              ('canonical_bow',np.eye(len(vectors['source_token_ids']),dtype=np.float32),
                               np.eye(len(vectors['source_token_ids']),dtype=np.float32)[vectors['target_to_source_indices']])]:
        ev,ec=average_vectors(em,vectors['source_token_ids'],source)
        dv,dc=average_vectors(dm,vectors['target_token_ids'],target)
        output[name]={**score_both(ev,dv,ei,di,32,2026),'coverage':{'en':ec,'de':dc}}
    if args.synthetic:
        fitted,_=load_token_map(args.alignment,args.synthetic)
        oracle=json.loads((args.synthetic/'oracle_only/hidden_mapping.json').read_text())['latent_to_token']
        output['token_mapping_accuracy']=sum(fitted[d]==e for e,d in zip(oracle['english'],oracle['german']))/64
        output['mapping_accuracy_scope']='Diagnostic only; hidden truth read after fitting, not by the alignment algorithm'
    evaluation.write_result(args.out,output)
    print(json.dumps({k:({d:v[d]['R@1'] for d in ['en_to_de','de_to_en']} if isinstance(v,dict) and 'en_to_de' in v else v)
                      for k,v in output.items() if k in ['spectral_mean','canonical_bow','token_mapping_accuracy']}))


if __name__=='__main__':main()
