"""V51 joint EN/DE campaign, full passes, no model changes. Windows interactive tasks."""
import argparse, ctypes, hashlib, json, os, random, shutil, subprocess, sys, time, traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCALE = ROOT/'research/scale_monolingual_20261214'
CLEAN = SCALE/'lid_clean_v1'
DATA = CLEAN/'data'
OUT = HERE/'training'
PY = Path('D:/MinQwenWork/environment/venv/Scripts/python.exe')
ZONE = timezone(timedelta(hours=8))
START = datetime(2026, 12, 16, 1, tzinfo=ZONE)
LANG = {'english':'en','german':'de'}
EPOCH = 156250
MAX_EPOCHS = 5
LIMIT = EPOCH*MAX_EPOCHS
TOKENS = {'english':311343688,'german':278877531}
TASK = 'SLLL-V51-Joint-20261216'
CHECK_TASK = TASK+'-Check'
TERMINAL = {'completed','limit_not_passed','holdout_not_passed','stopped_by_user'}
REVIEW = {'dev_review','final_review','translation_review'}
FLAGS = subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
ENV = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
           PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
def now(): return datetime.now(ZONE)
def stamp(): return now().isoformat(timespec='seconds')
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def verify(ok, msg):
    if not ok: raise ValueError(msg)
def write(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)
def state(): return read(HERE/'state.json') if (HERE/'state.json').exists() else {'stage':'pending'}
def setstate(stage,**details):
    v={'stage':stage,'time':stamp(),'controller_pid':os.getpid(),**details}
    write(HERE/'state.json',v)
    with (HERE/'events.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(v,ensure_ascii=False)+'\n')
def digest_entry(item):
    path=Path(item['path'])
    verify(sha(path)==item['sha256'],f'Identity changed: {path}')
    return path
def frozen_inputs(full=False):
    old=read(SCALE/'execution_plan_v3.json')
    for rel,h in old['frozen_sources'].items(): verify(sha(ROOT/rel)==h,rel)
    verify(sha(SCALE/'capability_protocol_v1.json')=='e506d0e2810f031135c69ee766948c40d29370f396549679935ab00cc5b390da','gate change')
    verify(sha(CLEAN/'filter_policy.json')==old['LID_policy_sha256'],'LID policy changed')
    assets=read(CLEAN/'preparation/asset_completion.json')
    verify(assets['status']=='complete','incomplete assets')
    split=read(SCALE/'evaluation/split_manifest.json')
    ident={}
    for name,short in LANG.items():
        a=assets['languages'][short]
        verify(a['accepted_for_new_scaled_training'],'data not accepted')
        m=read(digest_entry(a['manifest']))
        audit=read(digest_entry(a['asset_audit']))
        quality=read(digest_entry(a['quality_review']))
        verify(audit['implemented_checks_passed'] and audit['LID_is_filter_only'] and
               audit['manifest']['sha256']==a['manifest']['sha256'] and not quality['material_issue_requires_rebuild'],'data audit')
        verify(m['selection']['selected']=={'train':10000000,'valid':5000,'test':5000},'split size')
        verify(not any(m['information_conditions'][k] for k in ('LID_outputs_in_training_inputs','parallel_training','external_pretraining')),'unexpected training inputs')
        verify(m['statistics']['train']['model_content_tokens']==TOKENS[name],'token count')
        tok=digest_entry(m['tokenizer'])
        verify(tok.resolve()==tokenizer(name).resolve(),'wrong tokenizer')
        unigram=CLEAN/'evaluation'/f'{short}_unigram.json'
        verify(read(unigram)['contract']['train']['sha256']==m['outputs'][short+'_train.jsonl']['sha256'],'unigram mismatch')
        digest_entry(split['pairs_files'][name])
        flo=next(v for v in m['exclusions']['files'] if 'flores4_devtest_' in v['path'])
        verify(flo['rows']==1012 and flo['purpose'].endswith('no pair IDs'),'FLORES exclusions')
        ident[name]={'manifest':a['manifest']['sha256'],'tokenizer':sha(tok),'unigram':sha(unigram),
                     'evaluation_only_flores':flo,'mmap':{}}
        for part in ('train','valid'):
            fp=DATA/'mmap'/f'{short}_{part}.mmap.json'
            d=read(fp)
            source=m['outputs'][short+'_'+part+'.jsonl']
            verify(len(d['sources'])==1 and d['sources'][0]['sha256']==source['sha256'] and
                   d['rows']==m['selection']['selected'][part] and d['max_stored_length']<=256,'mmap lineage or length')
            if part=='train': verify(d['token_count']-2*d['rows']==TOKENS[name],'wrong content count')
            if full:
                digest_entry(source)
                for k in ('tokens','offsets'): verify(sha(fp.parent/d[k]['file'])==d[k]['sha256'],'mmap storage mismatch')
            ident[name]['mmap'][part]=sha(fp)
        if full:
            digest_entry(flo)
            digest_entry(m['outputs'][short+'_test.jsonl'])
    verify(ident['english']['tokenizer']!=ident['german']['tokenizer'],'separate tokenizers expected')
    return ident
def tokenizer(lang): return CLEAN/'tokenizers'/f'{LANG[lang]}_bpe8192.json'
def train_cmd(epoch,resume):
    verify(1<=epoch<=MAX_EPOCHS,'outside pass limit')
    return [PY,'-B',ROOT/'scripts/train_v51.py','--out',OUT,'--task','en_de','--train-language','both',
            '--data-dir',DATA,'--data-format','mmap','--encoder-position','sinusoidal','--steps',str(LIMIT),
            '--stop-after',str(EPOCH*epoch),'--bs','64','--seed','42','--save-every','2500',
            '--log-every','250','--eval-limit','256','--device','cuda','--precision','bf16',
            '--no-fill-uninitialized-memory']+(['--resume'] if resume else [])
def prepare():
    verify(not (HERE/'plan.json').exists(),'already prepared')
    identity=frozen_inputs(True)
    refs=[read_lines(Path(a['evaluation_only_flores']['path'])) for a in identity.values()]
    verify(all(len(rows)==1012 and {r['id'] for r in rows}==set(range(1,1013)) for rows in refs),'reference identity mismatch')
    sample=sorted(random.Random(2026121601).sample(range(1,1013),100))
    plan={'recorded':stamp(),'start':START.isoformat(),'max_full_passes':MAX_EPOCHS,'step_limit':LIMIT,
          'steps_per_pass':EPOCH,'per_language_batch':64,'per_language_rows':10000000,
          'authorization':'New joint campaign, up to five complete passes. The earlier eight-hour English-only round remains closed. Estimated 40-60 hours is not a time guarantee.',
          'training':'Original V51 from seed 42. Both independent monolingual batches at every update. One continuous OneCycle schedule with exact resume at pass boundaries.',
          'promotion':'User now explicitly requests joint training first. The original monolingual gates apply independently to the same joint checkpoint before translation. No separate monolingual prerequisite for starting.',
          'monitor_hours_local':[1,5,9,13,17,21],'first_progress_after_start':'2026-12-16T05:00:00+08:00',
          'command_first_pass':list(map(str,train_cmd(1,False))),'assets':identity,
          'protocol':str(SCALE/'capability_protocol_v1.json'),
          'evaluation':'Both dev checks each completed pass. Both qualitative reviews required before one final holdout. Translation only on a joint pass of both final gates. Failure on final is terminal for this holdout.',
          'translation':'Generate all 1012 per direction independently. Read reference after generation. Semantic review of the same 100 preselected IDs per direction. No translation results used for selection or training.',
          'semantic_sample_ids':sample,'semantic_sample_seed':2026121601,
          'frozen_files':{str(p):sha(p) for p in [ROOT/'research/evaluate_original_generation.py',HERE/'inspect_clean_metrics.py',HERE/'finalize_generation_review.py',SCALE/'evaluation/split_manifest.json',SCALE/'capability_protocol_v1.json']}}
    write(HERE/'plan.json',plan)
    setstate('scheduled',start=START.isoformat(),plan_sha256=sha(HERE/'plan.json'))
    print(json.dumps({'status':'prepared','full_hash_check':True,'start':plan['start'],'steps':LIMIT,'rows_per_pass_each':10000000}))
def read_lines(p):
    with p.open(encoding='utf-8-sig') as f:return [json.loads(s) for s in f if s.strip()]
def env_check():
    p=read(HERE/'plan.json')
    verify((p['max_full_passes'],p['step_limit'],p['start'])==(MAX_EPOCHS,LIMIT,START.isoformat()),'plan mismatch')
    verify(p['assets']==frozen_inputs(),'asset change')
    verify(p['command_first_pass']==list(map(str,train_cmd(1,False))),'training arguments changed')
    for path,h in p['frozen_files'].items(): verify(sha(path)==h,'source changed: '+path)
    verify(shutil.disk_usage(ROOT).free>8*1024**3,'insufficient checkpoint space')
    return p
def run_job(label,cmd,epoch):
    logdir=HERE/'jobs'
    logdir.mkdir(exist_ok=True)
    tag=now().strftime('%Y%m%d_%H%M%S_%f')+'_'+label
    receipt=logdir/(tag+'.json')
    log=logdir/(tag+'.log')
    start=time.monotonic()
    cmd=list(map(str,cmd))
    job={'label':label,'started':stamp(),'command':cmd,'log':str(log),'epoch':epoch}
    with log.open('x',encoding='utf-8') as f:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT,creationflags=FLAGS)
        job.update(pid=proc.pid,status='running')
        write(receipt,job)
        setstate('training' if label.startswith('train_') else 'evaluating',job=label,epoch=epoch,child_pid=proc.pid,receipt=str(receipt))
        code=proc.wait()
    job.update(exit_code=code,finished=stamp(),elapsed_seconds=round(time.monotonic()-start,3),status='complete' if code==0 else 'failed')
    write(receipt,job)
    if code: raise RuntimeError(f'{label} exit={code}. See {log}')
def checkpoint_step():
    if not (OUT/'last.pt').exists():return 0
    import torch
    from scripts.train_v51 import validate_resume_payload
    payload=torch.load(OUT/'last.pt',map_location='cpu',weights_only=False)
    contract=read(OUT/'run_manifest.json')['contract']
    meta=validate_resume_payload(payload,contract)
    c=contract['run_config']
    verify(c['active_languages']==list(LANG) and c['steps']==LIMIT and c['bs']==64 and c['seed']==42,'wrong run')
    step=payload['step']
    if step%EPOCH==0:
        verify(meta['content_tokens_by_modality']=={k:v*(step//EPOCH) for k,v in TOKENS.items()},'not a complete pass')
    return step
def checkpoint(epoch): return HERE/f'pass_{epoch}'/'model.pt'
def archive(epoch):
    dest=checkpoint(epoch)
    verify(checkpoint_step()==epoch*EPOCH,'pass boundary not reached')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        tmp=dest.with_suffix('.copying')
        shutil.copyfile(OUT/'last.pt',tmp)
        verify(sha(tmp)==sha(OUT/'last.pt'),'checkpoint copy failed')
        os.replace(tmp,dest)
    verify(sha(dest)==sha(OUT/'last.pt'),'checkpoint diverged')
    receipt=dest.parent/'pass.json'
    if not receipt.exists():
        write(receipt,{'time':stamp(),'epoch':epoch,'step':epoch*EPOCH,'sha256':sha(dest),
                       'rows_per_language':10000000*epoch,'content_tokens':{k:v*epoch for k,v in TOKENS.items()}})
def eval_commands(epoch,split,lang):
    short=LANG[lang]
    folder=checkpoint(epoch).parent/split/lang
    token=tokenizer(lang)
    manifest=DATA/f'{short}_manifest.json'
    cache=CLEAN/'evaluation'/f'{short}_unigram.json'
    dev=split=='dev'
    part='valid' if dev else 'test'
    source=DATA/f'{short}_{part}.jsonl'
    snap=checkpoint(epoch)
    return {
        'mlm':[PY,'-B','research/evaluate_scale_mlm.py','--ckpt',snap,'--train',DATA/'mmap'/f'{short}_train.mmap.json',
               '--eval-data',source,'--data-manifest',manifest,'--tokenizer',token,'--lang',lang,'--split',part,
               '--out',folder/'mlm.json','--limit','5000','--bs','64','--device','cuda','--max-seconds','1800','--unigram-cache',cache,'--random-baseline'],
        'grammar':[PY,'-B','research/evaluate_monolingual_grammar.py','evaluate','--ckpt',snap,'--lang',lang,
                   '--tokenizer',token,'--data-manifest',manifest,'--benchmark-dir',SCALE/'evaluation','--split',split,
                   '--unigram-cache',cache,'--out',folder/'grammar.json','--device','cuda','--bs','64','--bootstrap','2000','--max-seconds','3600'],
        'denoising':[PY,'-B','research/evaluate_scale_denoising.py','--checkpoint',snap,'--manifest',manifest,
                     '--tokenizer',token,'--input',source,'--out',folder/'denoising.json','--language',lang,'--split',part,
                     '--limit','32' if dev else '100','--device','cuda','--max-seconds','3600'],
        'numerical_gates':[PY,'-B',HERE/'inspect_clean_metrics.py','--directory',folder,'--out',folder/'numerical_gates.json']}
def evaluation(epoch,split):
    parent=checkpoint(epoch).parent
    identity=read(parent/'pass.json')['sha256']
    verify(sha(checkpoint(epoch))==identity,'candidate changed')
    result={}
    for lang in LANG:
        directory=parent/split/lang
        directory.mkdir(parents=True,exist_ok=True)
        for k,cmd in eval_commands(epoch,split,lang).items():
            dest=directory/(k+'.json')
            if dest.exists() and k=='denoising' and read(dest).get('status')!='complete':
                dest.rename(directory/('incomplete_'+str(time.time_ns())+'.json'))
            if not dest.exists():run_job(f'{split}_{lang}_{k}',cmd,epoch)
        n=read(directory/'numerical_gates.json')
        g=read(directory/'denoising.json')
        verify(n['language']==lang==g['language'] and n['step']==epoch*EPOCH and n['split']==g['protocol']['split']==('valid' if split=='dev' else 'test'),'wrong eval split')
        verify(read(directory/'mlm.json')['verified_assets']['checkpoint']['sha256']==identity==g['verified_assets']['checkpoint']['sha256']==read(directory/'grammar.json')['asset_verification']['checkpoint']['sha256'],'mixed checkpoints')
        verify(g['status']=='complete' and len(g['records'])==(64 if split=='dev' else 200),'missing output')
        for src in n['source_artifacts'].values():digest_entry(src)
        result[lang]={'MLM_top1':n['MLM']['normal']['top1_accuracy'],'MLM_CE':n['MLM']['normal']['token_CE'],
                      'grammar_macro':n['grammar']['macro_accuracy'],'grammar_checks':n['grammar']['checks'],
                      'numeric_pass':n['MLM']['pass'] and n['grammar']['pass'],'generation_pass':None}
        review=directory/'generation_review.json'
        if review.exists():
            r=read(review)
            verify(r['generation_sha256']==sha(directory/'denoising.json') and r['checkpoint_sha256']==identity and
                   r['ratings_sha256']==sha(directory/'generation_ratings.json') and r['language']==lang and
                   r['split']==n['split'] and len(r['rows'])==len(g['records']),'review mismatch')
            result[lang].update(generation_pass=r['generation_gate_pass'],generation=r['summary_by_mode'])
    decision=outcome(result)
    write(parent/split/'decision.json',{'checkpoint_sha256':identity,'step':epoch*EPOCH,'split':split,'measures':result,'decision':decision})
    return decision
def outcome(result):
    verify(set(result)==set(LANG),'need both languages')
    if not all(v['numeric_pass'] for v in result.values()):return 'fail'
    if any(v['generation_pass'] is None for v in result.values()):return 'review'
    return 'pass' if all(v['generation_pass'] is True for v in result.values()) else 'fail'
def translation(epoch,plan):
    parent=checkpoint(epoch).parent
    final=read(parent/'final/decision.json')
    verify(final['decision']=='pass' and outcome(final['measures'])=='pass' and final['checkpoint_sha256']==sha(checkpoint(epoch)),'no joint qualification')
    folder=parent/'translation'
    folder.mkdir(exist_ok=True)
    for source,target in [('english','german'),('german','english')]:
        src=digest_entry(plan['assets'][source]['evaluation_only_flores'])
        ref=digest_entry(plan['assets'][target]['evaluation_only_flores'])
        name=LANG[source]+'_to_'+LANG[target]
        dest=folder/(name+'.json')
        if not dest.exists():
            run_job(name,[PY,'-B','research/evaluate_original_generation.py','--ckpt',checkpoint(epoch),
                   '--task','cross','--source-lang',source,'--target-lang',target,'--source-data',src,
                   '--source-tokenizer',tokenizer(source),'--target-tokenizer',tokenizer(target),'--reference-data',ref,
                   '--limit','1012','--max-new-tokens','255','--skip-teacher-forced','--device','cuda',
                   '--expected-encoder-position','sinusoidal','--out',dest],epoch)
        data=read(dest)
        rows=data['records']
        verify(data['inputs']['checkpoint']['sha256']==final['checkpoint_sha256'] and len(rows)==1012 and
               {r['sample_id'] for r in rows}==set(range(1,1013)) and all(r['status']=='generated' and
               r['source_language']==source and r['target_language']==target and not r['reference_used_during_generation'] and
               r['generation']['prompt_ids']==[2] and r['reference_original_text'] and not r['source_truncated_content_tokens']
               for r in rows),'translation integrity')
    if not (folder/'semantic_result.json').exists():
        setstate('translation_review',epoch=epoch,directory=str(folder))
        return
    semantic=read(folder/'semantic_result.json')
    verify(semantic['status']=='complete' and semantic['checkpoint_sha256']==final['checkpoint_sha256'],'semantic review mismatch')
    for direction in ('en_to_de','de_to_en'):
        verify(semantic[direction]['generation_sha256']==sha(folder/(direction+'.json')) and semantic[direction]['n']==100,'wrong translations')
    setstate('completed',epoch=epoch,report=str(folder/'semantic_result.json'))
def train_and_evaluate():
    if now()<START: raise RuntimeError('Refusing to start before the scheduled time')
    if state()['stage'] in TERMINAL:return
    plan=env_check()
    verify(not (ROOT/'.cuda-training.lock').exists() and not (SCALE/'.gpu_job.lock').exists(),'another GPU job or stale lock needs inspection')
    step=checkpoint_step()
    for epoch in range(1,MAX_EPOCHS+1):
        if step>epoch*EPOCH:
            verify(read(checkpoint(epoch).parent/'dev/decision.json')['decision']=='fail','prior pass not resolved')
            continue
        if step<epoch*EPOCH:
            run_job('train_pass_'+str(epoch),train_cmd(epoch,step>0),epoch)
            step=checkpoint_step()
        archive(epoch)
        dev=evaluation(epoch,'dev')
        if dev=='review':
            setstate('dev_review',epoch=epoch,directory=str(checkpoint(epoch).parent/'dev'))
            return
        if dev=='fail':
            if epoch==MAX_EPOCHS:
                setstate('limit_not_passed',epoch=epoch,decision=str(checkpoint(epoch).parent/'dev/decision.json'))
                return
            continue
        holdout=HERE/'holdout_binding.json'
        if not holdout.exists():write(holdout,{'epoch':epoch,'sha256':sha(checkpoint(epoch)),'first_open':stamp()})
        verify(read(holdout)['sha256']==sha(checkpoint(epoch)),'holdout already used on another model')
        result=evaluation(epoch,'final')
        if result=='review':
            setstate('final_review',epoch=epoch,directory=str(checkpoint(epoch).parent/'final'))
        elif result=='fail':
            setstate('holdout_not_passed',epoch=epoch,decision=str(checkpoint(epoch).parent/'final/decision.json'))
        else:translation(epoch,plan)
        return
def alive(pid):
    if not pid:return False
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.restype=ctypes.c_void_p
    handle=kernel.OpenProcess(0x1000,False,int(pid))
    if not handle:return ctypes.get_last_error()==5
    try:
        code=ctypes.c_ulong()
        return bool(kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code))) and code.value==259
    finally:kernel.CloseHandle(ctypes.c_void_p(handle))
def recover_interrupted(s):
    """Recover only this run's orphaned locks after both controller and trainer exited."""
    if s.get('stage') not in ('training','evaluating','starting'):return
    verify(not alive(s.get('controller_pid')) and not alive(s.get('child_pid')),'prior process still running')
    if s['stage']=='training':
        job=read(s['receipt'])
        verify(job['pid']==s['child_pid'] and job['command'][2]==str(ROOT/'scripts/train_v51.py')
               and job['command'][4]==str(OUT),'not our trainer')
        locks=[OUT/'.training.lock',ROOT/'.cuda-training.lock']
        pid=s['child_pid']
        for f in locks:
            if not f.exists():continue
            owner=read(f)
            if isinstance(owner,dict):
                verify(Path(owner['out']).resolve()==OUT.resolve(),'other run lock')
                owner=owner['pid']
            verify(type(owner) is int and not alive(owner),'live or unreadable training lock')
            if f==locks[0]:pid=owner
            verify(owner==pid,'checkpoint locks have different owners')
        # Windows venv launchers can have a different PID than the interpreter.
        for f in locks:
            if f.exists():
                current=read(f)
                verify((current if type(current) is int else current['pid'])==pid and not alive(pid),'lock changed')
                f.unlink()
        if OUT.exists() and not (OUT/'last.pt').exists() and any(OUT.iterdir()):
            verify(OUT.resolve()==HERE.resolve()/'training' and not OUT.is_symlink(),'unexpected training path')
            backup=HERE/('interrupted_before_first_save_'+str(time.time_ns()))
            verify(backup.resolve().parent==HERE.resolve() and not backup.exists(),'unexpected archive path')
            OUT.rename(backup)
    if s.get('receipt'):
        path=Path(s['receipt'])
        verify(path.resolve().parent==(HERE/'jobs').resolve(),'wrong interrupted receipt')
        job=read(path)
        if job['status']=='running':
            job.update(status='interrupted',interruption_detected=stamp())
            write(path,job)
def check_task():
    item=progress()
    if now()<START:return item
    write(HERE/'checks'/(now().strftime('%Y%m%d_%H%M%S')+'.json'),item)
    if item['stage'] in TERMINAL:
        subprocess.run(['schtasks.exe','/Change','/TN',CHECK_TASK,'/DISABLE'],creationflags=FLAGS,check=False)
    elif item['stage'] in ('scheduled','starting','training','evaluating') and not (
            item.get('controller_alive') or item.get('child_alive')):
        subprocess.run(['schtasks.exe','/Run','/TN',TASK],creationflags=FLAGS,check=True)
    return item
def progress():
    s=state()
    item={'checked':stamp(),'stage':s['stage'],'state_time':s.get('time'),'planned_start':START.isoformat(),
          'epoch':s.get('epoch'),'current_job':s.get('job'),'max_steps':LIMIT,'passes_limit':MAX_EPOCHS}
    if s['stage'] in ('training','evaluating','starting'):
        item.update(controller_alive=alive(s.get('controller_pid')),child_alive=alive(s.get('child_pid')))
    log=OUT/'train.jsonl'
    if log.exists():
        rows=[]
        for line in log.read_text(encoding='utf-8').splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r['event']=='resume':rows=[t for t in rows if t['step']<=r['from_step']]
            if r['event']=='train':rows.append(r)
        if rows:
            last=rows[-1]
            step=last['step']
            item.update(logged_step=step,passes=step/EPOCH,rows_seen_each=step*64,distinct_rows_each=min(step*64,10000000),
                        content_tokens=last['content_tokens_by_modality'],loss=last['loss'],terms=last['terms'],
                        log_age_minutes=round((time.time()-log.stat().st_mtime)/60,1))
            segment=[r for r in rows[-50:] if r['resumed_from']==last['resumed_from']]
            if len(segment)>1:
                sec=(last['sec']-segment[0]['sec'])/(step-segment[0]['step'])
                item.update(seconds_per_update=round(sec,4),hours_to_pass_end=round((-step%EPOCH)*sec/3600,2))
    for target in ('dev','final'):
        choices=sorted(HERE.glob('pass_*/'+target+'/decision.json'))
        if choices:
            d=read(choices[-1])
            item[target]={'step':d['step'],'decision':d['decision'],'metrics':{k:{f:m[f] for f in ('MLM_top1','grammar_macro','numeric_pass','generation_pass')} for k,m in d['measures'].items()}}
    if (OUT/'last.pt').exists():item['saved_at']=datetime.fromtimestamp((OUT/'last.pt').stat().st_mtime,ZONE).isoformat(timespec='seconds')
    if s.get('error'):item['error']=s['error']
    return item
def work():
    import msvcrt
    if now()<START:
        print('Not due. No training started.')
        return
    if state()['stage'] in TERMINAL:return
    with (HERE/'controller.lock').open('a+b') as guard:
        guard.seek(0)
        try:msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return
        prior=state()
        if prior['stage'] in TERMINAL:return
        if prior['stage'] in ('training','evaluating','starting') and (
                alive(prior.get('child_pid')) or alive(prior.get('controller_pid'))):return
        power=ctypes.windll.kernel32.SetThreadExecutionState
        power.argtypes=[ctypes.c_uint];power.restype=ctypes.c_uint
        power(0x80000001)
        try:
            recover_interrupted(prior)
            setstate('starting',prior_stage=prior['stage'])
            train_and_evaluate()
        except BaseException as exc:
            (HERE/'last_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
            setstate('error',error=str(exc),previous=state())
            raise
        finally:
            power(0x80000000)
            guard.seek(0)
            msvcrt.locking(guard.fileno(),msvcrt.LK_UNLCK,1)
def main():
    sys.path.insert(0,str(ROOT))
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','verify','run','status','check'])
    action=parser.parse_args().action
    if action=='prepare':prepare()
    elif action=='verify':
        env_check()
        print('Verified training command, sources, input identities and evaluation prerequisites.')
    elif action=='run':work()
    else:
        v=check_task() if action=='check' else progress()
        print(json.dumps(v,ensure_ascii=False))
if __name__=='__main__':main()
