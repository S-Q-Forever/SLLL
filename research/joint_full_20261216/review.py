"""Compact, hash-bound review batches for the scheduled chat. No automatic semantic judge."""
import argparse,json,math,subprocess,sys
from campaign import HERE, LANG, ENV, PY, ROOT, state, read, write, sha, verify, checkpoint, stamp
DIRECTIONS=('en_to_de','de_to_en')
REVIEWER='assistant/model-assisted qualitative inspection; not human annotation'
def ci(k,n):
    z=1.959963984540054
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    error=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0,center-error),min(1,center+error)]
def batch(folder, key, cross):
    if cross:
        fp=folder/(key+'.json')
        data=read(fp)
        ids=read(HERE/'plan.json')['semantic_sample_ids']
        rows={str(r['sample_id']):r for r in data['records'] if r['sample_id'] in ids}
        verify(set(rows)==set(map(str,ids)) and len(rows)==100,'semantic sample selection')
        dest=folder/(key+'_judgments.json')
    else:
        fp=folder/key/'denoising.json'
        data=read(fp)
        verify(data['status']=='complete' and data['language']==key,'generation file not ready')
        rows={str(r['index'])+':'+r['mode']:r for r in data['records']}
        verify(len(rows)==2*data['protocol']['requested_rows'],'missing rows')
        dest=folder/key/'review_progress.json'
    digest=sha(fp)
    doc=read(dest) if dest.exists() else {'observed_generation_sha256':digest,'reviewer':REVIEWER,'judgments':{}}
    verify(doc['observed_generation_sha256']==digest and set(doc['judgments'])<=set(rows),'stale ratings')
    return fp,dest,rows,doc
def compact(r,cross):
    if cross:return [r['source_text'],r['reference_original_text'],r['generated_text_with_special_tokens']]
    return [r['masked_text'],r['generated_text_with_specials'],r['diagnostics']['non_EOS_at_limit']]
def validate(value,row,cross):
    verify(isinstance(value,list) and isinstance(value[-1],str) and len(value[-1].strip())>=8,'need a specific reason')
    if cross:
        verify(len(value)==2 and type(value[0]) is int and value[0] in (0,1,2),'use 0/1/2')
        if row['diagnostics']['empty_content']:verify(value[0]==0,'empty output')
    else:
        verify(len(value)==4 and all(type(v) is bool for v in value[:3]),'need three booleans')
        if row['diagnostics']['non_EOS_at_limit']:verify(value[2],'missing EOS must count as unfinished')
def finish(folder,cross,keys):
    result={}
    for key in keys:
        fp,dest,rows,doc=batch(folder,key,cross)
        judgments=doc['judgments']
        verify(set(rows)==set(judgments),'missing ratings '+key)
        for k,r in rows.items():validate(judgments[k],r,cross)
        if cross:
            counts=[sum(v[0]==i for v in judgments.values()) for i in range(3)]
            result[key]={'generation_sha256':sha(fp),'review_sha256':sha(dest),'n':len(rows),
                         'full':counts[2],'partial':counts[1],'incorrect':counts[0],
                         'full_fraction':counts[2]/len(rows),'wilson_95':ci(counts[2],len(rows)),
                         'mean_0_to_2':(counts[1]+2*counts[2])/len(rows)}
        else:
            ratings=folder/key/'generation_ratings.json'
            if ratings.exists():verify(read(ratings)==doc,'completed ratings differ')
            else:write(ratings,doc)
            if not (folder/key/'generation_review.json').exists():
                subprocess.run([PY,'-B',HERE/'finalize_generation_review.py','--directory',folder/key,
                                '--ratings',ratings],cwd=ROOT,check=True,env=ENV)
    if cross:
        result.update(status='complete',time=stamp(),reviewer=REVIEWER,
                      checkpoint_sha256=read(folder.parent/'pass.json')['sha256'],
                      scope='100 frozen random IDs per direction out of 1012. Wilson intervals reflect sampling only, not reviewer uncertainty.',
                      rubric='2 complete semantic agreement with the reference in the requested language, 1 partial meaning, 0 wrong or uninterpretable. Only 2 counts as full.')
        write(folder/'semantic_result.json',result)
        print(json.dumps(result))
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('next','submit','finish'))
    a.add_argument('--limit',type=int,default=16)
    a.add_argument('--file',type=str)
    args=a.parse_args()
    s=state()
    verify(s['stage'] in ('dev_review','final_review','translation_review'),'no active review request')
    cross=s['stage']=='translation_review'
    folder=Path(s['directory'])
    expected=checkpoint(s['epoch']).parent/s['stage'].removesuffix('_review')
    verify(folder.resolve()==expected.resolve(),'wrong review path')
    keys=DIRECTIONS if cross else list(LANG)
    if args.action=='finish':
        finish(folder,cross,keys)
        return
    supplied=read(args.file) if args.action=='submit' and args.file else None
    for key in keys:
        fp,dest,rows,doc=batch(folder,key,cross)
        pending={k:compact(r,cross) for k,r in rows.items() if k not in doc['judgments']}
        if not pending: continue
        if args.action=='next':
            print(json.dumps({'key':key,'sha256':sha(fp),'remaining':len(pending),
                'fields':['source','reference','model'] if cross else ['masked_input','model','unfinished'],
                'rows':dict(list(pending.items())[:args.limit])},ensure_ascii=False))
        else:
            verify(supplied and supplied['key']==key and sha(fp)==supplied['sha256'],'bind correct review artifact')
            verify(supplied['judgments'] and set(supplied['judgments'])<=set(pending),'invalid or duplicate review keys')
            for k,value in supplied['judgments'].items():validate(value,rows[k],cross)
            doc['judgments'].update(supplied['judgments'])
            write(dest,doc)
            print(json.dumps({'saved':key,'remaining':len(rows)-len(doc['judgments'])}))
        return
    print('All requested ratings are present. Run finish.')
if __name__=='__main__':
    from pathlib import Path
    if sys.stdout:sys.stdout.reconfigure(encoding='utf-8')
    main()
