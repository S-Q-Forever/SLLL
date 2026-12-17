"""Frozen word-vector retrieval diagnostics, with no bilingual surface features.

Predeclared comparisons: original cosine, CSLS(k=10), and cosine after subtracting
each language's own training sentence mean. No combined/tuned variant is selected.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_name] = '4'

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.word_geometry import encode_sentences, fingerprint, select_training_text


CSLS_K = 10


def csls_scores(cosine, k=CSLS_K):
    if cosine.ndim != 2 or min(cosine.shape) < k or k < 1 or not np.isfinite(cosine).all():
        raise ValueError('CSLS needs finite scores and at least k candidates per direction')
    source_density = np.partition(cosine, -k, axis=1)[:, -k:].mean(1)
    target_density = np.partition(cosine, -k, axis=0)[-k:, :].mean(0)
    return 2 * cosine - source_density[:, None] - target_density[None, :]


def center_and_normalize(vectors, training_mean):
    if vectors.ndim != 2 or training_mean.shape != (vectors.shape[1],):
        raise ValueError('Training mean dimension must match sentence vectors')
    empty = np.linalg.norm(vectors, axis=1) <= 1e-12
    centered = vectors - training_mean
    centered[empty] = 0  # Do not turn all-OOV sentences into synthetic content.
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)


def distribution(values):
    values = np.asarray(values)
    if not values.size or not np.isfinite(values).all():
        raise ValueError('Expected nonempty finite diagnostic values')
    return {'mean': float(values.mean()), 'std': float(values.std()),
            'min': float(values.min()), 'q05': float(np.quantile(values,.05)),
            'median': float(np.median(values)), 'q95': float(np.quantile(values,.95)),
            'max': float(values.max())}


def rank_geometry(vectors):
    centered = vectors.astype(np.float64) - vectors.mean(0)
    singular = np.linalg.svd(centered, compute_uv=False)
    positive = singular[singular > 1e-12]
    if not positive.size:
        effective = participation = 0.0
    else:
        probability = positive / positive.sum()
        effective = float(np.exp(-(probability * np.log(probability)).sum()))
        participation = float(positive.sum()**2 / (positive**2).sum())
    return {'centered_effective_rank_entropy': effective,
            'singular_value_participation_ratio': participation,
            'sentence_mean_norm': float(np.linalg.norm(vectors.mean(0))),
            'zero_vectors': int((np.linalg.norm(vectors,axis=1) <= 1e-12).sum())}


def direction_diagnostics(scores, cosine, ids):
    n = len(ids)
    order = np.argsort(-scores,axis=1,kind='stable')
    top = order[:,0]
    ranks = np.argmax(order == np.arange(n)[:,None],axis=1) + 1
    counts = np.bincount(top,minlength=n)
    unique = int((counts > 0).sum())
    largest = np.argsort(-counts,kind='stable')[:10]
    return {'R@1':float((ranks == 1).mean()), 'R@5':float((ranks <= 5).mean()),
            'R@10':float((ranks <= 10).mean()), 'MRR':float((1/ranks).mean()),
            'median_rank':float(np.median(ranks)), 'n':n,
            'paired_cosine':distribution(np.diag(cosine)),
            'nearest_neighbor_cosine':distribution(cosine[np.arange(n),top]),
            'paired_scoring_margin':distribution(np.diag(scores) - scores[np.arange(n),top]),
            'hubness': {'distinct_top1_candidates':unique, 'duplicate_top1_hits':n-unique,
                        'candidates_hit_more_than_once':int((counts>1).sum()),
                        'max_hits_one_candidate':int(counts.max()),
                        'top1_hhi':float(((counts/n)**2).sum()),
                        'top_hubs':[{'candidate_id':ids[int(i)],'hits':int(counts[i])} for i in largest],
                        'candidate_hit_counts':counts.tolist()},
            'per_sample':[{'pair_id':ids[i],'rank':int(ranks[i]),'top1_pair_id':ids[int(top[i])],
                           'paired_cosine':float(cosine[i,i])} for i in range(n)]}


def compare_embeddings(en, de, training_means, ids):
    if en.shape != de.shape or len(en) != len(ids) or len(en) < CSLS_K:
        raise ValueError('Both directions require equal fixed candidate matrices with at least 10 rows')
    raw = en @ de.T
    centered_en = center_and_normalize(en,training_means['en'])
    centered_de = center_and_normalize(de,training_means['de'])
    centered = centered_en @ centered_de.T
    variants = [('cosine',raw,raw,en,de),
                ('csls_k10',csls_scores(raw),raw,en,de),
                ('training_mean_centered_cosine',centered,centered,centered_en,centered_de)]
    output = {}
    for name, scores, cosine, source, target in variants:
        output[name] = {'en_to_de':direction_diagnostics(scores,cosine,ids),
                        'de_to_en':direction_diagnostics(scores.T,cosine.T,ids),
                        'unpaired_cosine':distribution(cosine[~np.eye(len(ids),dtype=bool)]),
                        'representation':{'english':rank_geometry(source),'german':rank_geometry(target)}}
    return output


def load_development(en_path,de_path):
    rows=[]
    for path in (en_path,de_path):
        with Path(path).open(encoding='utf-8-sig') as stream:
            side=[json.loads(line) for line in stream if line.strip()]
        if len(side) != 1012 or any(type(row.get('id')) not in (str,int) or not row.get('text') for row in side):
            raise ValueError('This diagnostic is restricted to the fixed 1012 development candidates')
        if len({row['id'] for row in side}) != len(side):
            raise ValueError('Duplicate candidate IDs')
        rows.append(side)
    ids=[row['id'] for row in rows[0]]
    target={row['id']:row['text'] for row in rows[1]}
    if set(ids) != set(target):
        raise ValueError('Candidate IDs differ across languages')
    return {'en':[row['text'] for row in rows[0]],'de':[target[key] for key in ids]},ids


def run(candidate,output):
    start=time.monotonic()
    candidate,output=Path(candidate).resolve(),Path(output).resolve()
    means_path=output.with_suffix('.train_means.npz')
    if output.exists() or means_path.exists():
        raise FileExistsError('Diagnostic output already exists; refusing to replace evidence')
    manifest=json.loads((candidate/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete':
        raise ValueError('Word alignment must already be complete')
    training_means,training_audit,inputs,vectors,word_info={}, {}, {}, {}, {}
    with threadpool_limits(limits=4):
        for lang in ('en','de'):
            vectors[lang]=np.load(candidate/f'{lang}.npy',allow_pickle=False)
            word_info[lang]=json.loads((candidate/f'{lang}.words.json').read_text(encoding='utf-8'))
            for suffix in ('.npy','.words.json'):
                name=f'{lang}{suffix}'
                identity=fingerprint(candidate/name)
                if identity['sha256'] != manifest['outputs'][name]['sha256']:
                    raise ValueError('Frozen candidate artifact hash mismatch')
                inputs[name]=identity
            manifest_path=ROOT/f'data/processed/{lang}_train.jsonl'
            if fingerprint(manifest_path)['sha256'] != manifest['languages'][lang]['train']['sha256']:
                raise ValueError('Training selection no longer matches the frozen candidate')
            train_text,audit=select_training_text(ROOT.parent/f'SLLL/data/processed/{lang}_train.txt',
                manifest_path,[ROOT/f'data/processed/{lang}_{split}.jsonl' for split in ('valid','test')])
            if len(train_text) != 50000:
                raise ValueError('Expected the same 50k monolingual training rows')
            train_vectors,coverage=encode_sentences(train_text,word_info[lang],vectors[lang])
            training_means[lang]=train_vectors.mean(0,dtype=np.float64).astype(np.float32)
            training_audit[lang]={'selection':audit,'coverage':coverage,
                                  'mean_norm':float(np.linalg.norm(training_means[lang]))}
            del train_text,train_vectors
        en_path=ROOT.parent/'SLLL/eval_data/flores4_devtest_eng_Latn.jsonl'
        de_path=ROOT.parent/'SLLL/eval_data/flores4_devtest_deu_Latn.jsonl'
        text,ids=load_development(en_path,de_path)
        embeddings,coverage={},{}
        for lang in ('en','de'):
            embeddings[lang],coverage[lang]=encode_sentences(text[lang],word_info[lang],vectors[lang])
        result=compare_embeddings(embeddings['en'],embeddings['de'],training_means,ids)
    result['metadata']={
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'method':'fixed_mapping_retrieval_hubness_diagnostics_v1',
        'predeclared_diagnostics':['CSLS k=10 vs cosine','own-training-mean centered cosine vs cosine'],
        'k':10,'hyperparameter_search':False,'mapping_refitted':False,
        'shared_surface_matching':False,'dictionary_used':False,
        'word_lookup':'English texts only English vocabulary; German texts only German vocabulary',
        'centering':'Subtract each language own mean of 50000 frozen IDF-pooled unit sentence vectors; re-L2',
        'csls_density':'Top-10 opposite-language development candidates; unlabeled transductive scoring only',
        'candidate_count':len(ids),'candidate_ids':ids,'rank_base':1,
        'tie_policy':'stable candidate order after ID alignment',
        'reserved997_accessed':False,'evaluation':{'en':fingerprint(en_path),'de':fingerprint(de_path)},
        'candidate_manifest':fingerprint(candidate/'manifest.json'),'frozen_inputs':inputs,
        'training':training_audit,'coverage':coverage,'source_code':fingerprint(__file__),
        'encoding_source':fingerprint(ROOT/'research/word_geometry.py'),
        'cpu_threads':4,'elapsed_seconds':time.monotonic()-start}
    output.parent.mkdir(parents=True,exist_ok=True)
    with means_path.open('xb') as stream:
        np.savez(stream,english=training_means['en'],german=training_means['de'])
    result['metadata']['frozen_training_means']=fingerprint(means_path)
    with output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=ROOT/'research/campaign_20261214/word_ppmi_vecmap_seed42')
    parser.add_argument('--out',type=Path,default=ROOT/'research/campaign_20261214/word_ppmi_vecmap_seed42/retrieval_diagnostics_v1.json')
    args=parser.parse_args()
    result=run(args.candidate,args.out)
    print(json.dumps({name:{direction:values[direction]['R@1'] for direction in ('en_to_de','de_to_en')}
                      for name,values in result.items() if name != 'metadata'}))


if __name__=='__main__':
    main()
