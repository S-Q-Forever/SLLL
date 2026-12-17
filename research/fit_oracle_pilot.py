"""Fit independent anonymous character spaces; never read reference labels."""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[_key]='4'
import argparse,json,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.geometry_alignment import build_cooccurrence,file_identity
from research.word_geometry import ppmi_embeddings,write_anonymous_embeddings,read_mapped_embeddings,VENDOR

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--target',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--max-seconds',type=int,default=480)
    args=ap.parse_args()
    if not 1<=args.max_seconds<=480:raise ValueError('Pilot limit is 480 seconds')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    config={'source_max_vocab':256,'target_max_vocab':1024,'min_count':20,'window':2,'dimensions':64,'seed':42,'threads':4,'method':'official anonymous unsupervised VecMap','max_seconds':args.max_seconds}
    manifest={'status':'preparing','started_utc':datetime.now(timezone.utc).isoformat(),'config':config,
       'paired_training':False,'dictionary_or_form_seeds':False,'reference_read':False,
       'source':file_identity(args.source),'target':file_identity(args.target),
       'implementation':file_identity(__file__),'helpers':{name:file_identity(ROOT/name) for name in ['research/geometry_alignment.py','research/word_geometry.py','research/vendor/vecmap/map_embeddings.py']}}
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    save();sizes={}
    try:
        for side,path,max_vocab in [('source',args.source,256),('target',args.target,1024)]:
            graph=build_cooccurrence(path,max_vocab=max_vocab,window=2,min_count=20)
            vectors,svd=ppmi_embeddings(sparse.csr_matrix(graph.cooccurrence),dimensions=64,seed=42)
            sizes[side]=len(vectors)
            info={'tokens':graph.token_ids.tolist(),'counts':graph.token_counts.tolist(),'total_tokens':graph.total_content_tokens,
               'documents':graph.documents,'coverage':graph.retained_tokens/max(graph.total_content_tokens,1),'svd':svd}
            (out/f'{side}.words.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
            np.save(out/f'{side}.mono.npy',vectors)
            write_anonymous_embeddings(out/f'{side}.anonymous.vec',vectors,side)
            print(json.dumps({'event':'prepared','side':side,'types':len(vectors),'tokens':graph.total_content_tokens,'coverage':info['coverage']}),flush=True)
        command=[sys.executable,str(VENDOR/'map_embeddings.py'),'--unsupervised',
           str(out/'source.anonymous.vec'),str(out/'target.anonymous.vec'),str(out/'source.mapped.vec'),str(out/'target.mapped.vec'),
           '--unsupervised_vocab',str(min(sizes.values())),'--vocabulary_cutoff','1024','--batch_size','256','--csls','10','--seed','42','--log',str(out/'alignment.tsv')]
        manifest.update(status='aligning',command=command);save()
        remaining=args.max_seconds-(time.monotonic()-start)
        if remaining<=0:raise TimeoutError('Preparation exhausted CPU pilot limit')
        with (out/'alignment.log').open('x',encoding='utf-8') as log:
            subprocess.run(command,cwd=ROOT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1'},
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=remaining)
        for side in ['source','target']:
            np.save(out/f'{side}.npy',read_mapped_embeddings(out/f'{side}.mapped.vec',side,sizes[side],64))
        manifest.update(status='complete',elapsed_seconds=time.monotonic()-start,
            outputs={name:file_identity(out/name) for name in ['source.npy','target.npy','source.words.json','target.words.json']})
        save();print(json.dumps({'status':'complete','elapsed_seconds':manifest['elapsed_seconds']}),flush=True)
    except Exception as exc:
        manifest.update(status='execution_failed',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-start)
        save();raise

if __name__=='__main__':main()
