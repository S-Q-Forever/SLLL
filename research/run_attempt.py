"""Run a sequential research command within the recorded campaign deadline."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
CAMPAIGN=ROOT/'research/campaign_20261214'


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--id',required=True)
    ap.add_argument('--timeout',type=float,required=True)
    ap.add_argument('command',nargs=argparse.REMAINDER)
    args=ap.parse_args()
    if not args.command or args.command[0]!='--':raise ValueError('Use -- before the actual command')
    command=args.command[1:]
    if not args.id.replace('_','').isalnum():raise ValueError('Use a simple attempt identifier')
    contract=json.loads((CAMPAIGN/'campaign.json').read_text(encoding='utf-8'))
    deadline=datetime.fromisoformat(contract['deadline_utc'].replace('Z','+00:00'))
    remaining=(deadline-datetime.now(timezone.utc)).total_seconds()
    if remaining<=0:raise TimeoutError('Campaign allowance exhausted')
    timeout=min(args.timeout,remaining)
    output=CAMPAIGN/'attempts'/args.id
    output.mkdir(parents=True,exist_ok=False)
    record={'id':args.id,'command':command,'started_at':datetime.now(timezone.utc).isoformat(),
            'timeout_seconds':timeout,'status':'running'}
    receipt=output/'receipt.json'
    receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
    start=time.monotonic()
    with (output/'stdout.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        record['pid']=process.pid
        receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
        try:
            record['exit_code']=process.wait(timeout=timeout)
            record['status']='completed' if record['exit_code']==0 else 'execution_failed'
        except subprocess.TimeoutExpired:
            process.kill();process.wait()
            record.update(status='timed_out',exit_code=process.returncode)
    record['elapsed_seconds']=time.monotonic()-start
    record['finished_at']=datetime.now(timezone.utc).isoformat()
    receipt.write_text(json.dumps(record,indent=2),encoding='utf-8')
    with (CAMPAIGN/'events.jsonl').open('a',encoding='utf-8') as events:
        events.write(json.dumps(record)+'\n')
    print(json.dumps(record),flush=True)
    if record['exit_code']!=0:raise SystemExit(record['exit_code'] or 1)


if __name__=='__main__':main()
