"""Evaluate frozen anonymous word-space alignment on fixed sentence candidates."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.eval_v51 import read_jsonl,align_pairs,write_result,file_identity
from research.lexical_control import score_matrix
from research.external_pooling import encode_sentences as external_encode
from research.word_geometry import encode_sentences as small_encode


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model-dir',type=Path,required=True)
    ap.add_argument('--en-data',type=Path,required=True)
    ap.add_argument('--de-data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--pooling',choices=['external','small'],default='external')
    ap.add_argument('--include-unaligned',action='store_true')
    ap.add_argument('--csls-k',type=int,default=10)
    args=ap.parse_args()
    manifest=json.loads((args.model_dir/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='complete':raise ValueError('Alignment not complete')
    en,de,ids,_=align_pairs(read_jsonl(args.en_data),read_jsonl(args.de_data))
    if not 1<=args.csls_k<=len(ids):raise ValueError('Invalid fixed CSLS k')
    encode=external_encode if args.pooling=='external' else small_encode
    result={'model':file_identity(args.model_dir/'manifest.json'),'evaluation_source':file_identity(__file__),
            'source':file_identity(args.en_data),'target':file_identity(args.de_data),
            'candidate_count':len(ids),'shared_word_forms_used':False,'paired_training':False,
            'csls_k_fixed':args.csls_k,'pooling':args.pooling}
    settings=[('aligned','.npy')]
    if args.include_unaligned:settings.append(('unaligned','.mono.npy'))
    for setting,suffix in settings:
        embedded=[];coverage={}
        for language,rows in [('en',en),('de',de)]:
            info=json.loads((args.model_dir/f'{language}.words.json').read_text(encoding='utf-8'))
            vector=np.load(args.model_dir/(language+suffix))
            values,cov=encode([r['text'] for r in rows],info,vector)
            embedded.append(values);coverage[language]=cov
        similarity=embedded[0]@embedded[1].T
        source_density=np.partition(similarity,-args.csls_k,axis=1)[:,-args.csls_k:].mean(1)
        target_density=np.partition(similarity,-args.csls_k,axis=0)[-args.csls_k:,:].mean(0)
        csls=2*similarity-source_density[:,None]-target_density[None,:]
        result[setting]={'cosine':score_matrix(similarity,ids),'csls':score_matrix(csls,ids),'coverage':coverage}
    write_result(args.out,result)
    print(json.dumps({s:{metric:{d:result[s][metric][d]['R@1'] for d in ['en_to_de','de_to_en']}
                        for metric in ['cosine','csls']} for s,_ in settings}))


if __name__=='__main__':main()
