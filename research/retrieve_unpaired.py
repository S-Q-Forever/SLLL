"""Retrieve target-language sentences using frozen independently learned spaces.

This command searches a supplied candidate collection. It does not generate a
translation or consult a bilingual dictionary. Alignment must be complete.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.external_pooling import encode_sentences
from scripts.eval_v51 import read_jsonl, write_result, file_identity


def validate_request(query, candidates, top_k):
    if not isinstance(query,str) or not query.strip() or not candidates or top_k<1:
        raise ValueError('Supply a nonempty query/candidate collection and positive top-k')
    if any(not isinstance(row.get('text'),str) or not row['text'].strip() for row in candidates):
        raise ValueError('Each candidate needs nonempty text')
    ids=[row.get('id',i) for i,row in enumerate(candidates)]
    if len(set(ids))!=len(ids):raise ValueError('Candidate IDs must be unique')
    return ids


def rank_embeddings(query,candidates,q,c,qcov,ccov,top_k=5):
    ids=validate_request(query,candidates,top_k)
    if qcov['all_oov_sentences']:raise ValueError('The query contains no words in the source vocabulary')
    similarity=(q@c.T)[0]
    if not np.isfinite(similarity).all():raise ValueError('Nonfinite candidate scores')
    order=np.argsort(-similarity,kind='stable')[:top_k]
    return {'query':query,'task':'candidate_sentence_retrieval_not_generation',
            'candidate_count':len(candidates),'coverage':{'query':qcov,'candidates':ccov},
            'matches':[{'rank':rank+1,'id':ids[int(i)],'text':candidates[int(i)]['text'],
                        'cosine':float(similarity[i])} for rank,i in enumerate(order)]}


def retrieve(query, candidates, source_info, target_info, source_vectors, target_vectors, top_k=5):
    validate_request(query,candidates,top_k)
    q,qcov=encode_sentences([query],source_info,source_vectors)
    c,ccov=encode_sentences([row['text'] for row in candidates],target_info,target_vectors)
    return rank_embeddings(query,candidates,q,c,qcov,ccov,top_k)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    models=ap.add_mutually_exclusive_group(required=True)
    models.add_argument('--model-dir',type=Path)
    models.add_argument('--ckpt',type=Path,help='Geometry-initialized V51 snapshot')
    ap.add_argument('--device',default='cpu',help='Device for V51 snapshot inference')
    ap.add_argument('--direction',choices=['en_to_de','de_to_en'],required=True)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--query')
    group.add_argument('--query-file',type=Path)
    ap.add_argument('--candidates',type=Path,required=True,help='UTF-8 JSONL with text and optional id')
    ap.add_argument('--top-k',type=int,default=5)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    source,target=args.direction.split('_to_')
    query=args.query if args.query is not None else args.query_file.read_text(encoding='utf-8-sig').strip()
    candidates=read_jsonl(args.candidates)
    validate_request(query,candidates,args.top_k)
    if args.ckpt:
        from research.geometric_v51 import load_snapshot,encode_texts
        model,payload=load_snapshot(args.ckpt,device=args.device)
        del payload
        q,qcov=encode_texts(model,[query],source,device=args.device)
        c,ccov=encode_texts(model,[row['text'] for row in candidates],target,device=args.device)
        result=rank_embeddings(query,candidates,q,c,qcov,ccov,args.top_k)
        result['checkpoint']=file_identity(args.ckpt)
    else:
        manifest_path=args.model_dir/'manifest.json'
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('status')!='complete':raise ValueError('The alignment is not complete')
        info={lang:json.loads((args.model_dir/f'{lang}.words.json').read_text(encoding='utf-8')) for lang in [source,target]}
        vectors={lang:np.load(args.model_dir/f'{lang}.npy') for lang in [source,target]}
        result=retrieve(query,candidates,info[source],info[target],vectors[source],vectors[target],args.top_k)
        result['model_manifest']=file_identity(manifest_path)
    result.update(direction=args.direction,candidates=file_identity(args.candidates))
    if args.out:write_result(args.out,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
