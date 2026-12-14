"""Publish this validation replay alone. Never publish caches or model inputs."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from filelock import FileLock

from dpti_replay import OUT, FILES, check, compute, dump, snapshot, summarize
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment


def verify(view, files):
    for name,payload in files.items():
        check(view.data(name)==payload,'Remote bytes differ: '+name)
    rows=[json.loads(line) for line in gzip.decompress(view.data('validation.jsonl.gz')).splitlines()]
    check(len(rows)==len({r['sample_id'] for r in rows})==13446,'Remote ID count')
    for r in rows:
        check([r['pred'][a] for a in ('D0','D1')]==r['reference'],'Remote historical prediction')
        for a,v in r['logp'].items():
            check(v.index(max(v))==r['pred'][a],'Remote score mismatch')
    check(summarize(rows)==view.json('summary.json'),'Remote metrics mismatch')


def main(repo,rev):
    code=Path(__file__).resolve().parents[1]
    env=lfs_environment(repo)
    os.environ['PATH']=env['PATH']
    remote=subprocess.check_output(['git','remote','get-url','origin'],cwd=repo,text=True).strip()
    parent=repo/'outputs'
    parent.mkdir(exist_ok=True)
    directory=parent/OUT
    if directory.exists() or directory.is_symlink():
        directory=Path(tempfile.mkdtemp(prefix=OUT+'_',dir=parent))
    else:
        directory.mkdir()
    receipts=directory/'publication'
    receipts.mkdir()
    def publish(stage):
        return publish_snapshot(code,repo,receipts,env,remote,stage,output_name=directory.name)
    def interrupted(sig,frame):
        raise InterruptedError('Interrupted by signal '+str(sig))
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupted)
    print('Result directory:',directory,flush=True)
    stage='replay'
    try:
        files=compute(repo,rev)
        for name in FILES:
            (directory/name).write_bytes(files[name])
        print(files['report.md'].decode(),flush=True)
        stage='snapshot'
        commit=publish(stage)
        stage='readback'
        view=snapshot(repo,'origin',commit,directory.name,FILES)
        verify(view,files)
        # Replay independently of the first process's model and in-memory mappings.
        with tempfile.TemporaryDirectory(dir=repo/'tmp') as tmp:
            out=Path(tmp)/'replay'
            subprocess.run([sys.executable,'-B',str(code/'scripts/dpti_replay.py'),str(repo),rev,str(out)],
                           check=True,env=env,stdout=subprocess.DEVNULL)
            for name in FILES:
                check(view.data(name)==(out/name).read_bytes(),'Isolated CPU replay mismatch: '+name)
        receipt='publication/github_audit.json'
        files[receipt]=dump(dict(passed=True,source_commit=rev,result_commit=commit,
                                 sha256={n:hashlib.sha256(v).hexdigest() for n,v in files.items()},
                                 recomputed=True,validation_ids=13446,model_updates=0,test_reads=0))
        (directory/receipt).write_bytes(files[receipt])
        stage='receipt'
        final=publish(stage)
        verify(snapshot(repo,'origin',final,directory.name,list(files)),files)
        print('Verified GitHub result commit:',final)
        print('Receipt:',directory/receipt)
    except (Exception,KeyboardInterrupt) as exc:
        (directory/'failure.json').write_bytes(dump(dict(stage=stage,code=rev,
            error=type(exc).__name__,passed=False,model_updates=0,test_reads=0)))
        if stage!='receipt':
            publish('failed')
        raise


if __name__=='__main__':
    repo=Path(sys.argv[1]).resolve()
    with FileLock(str(repo/'tmp'/(OUT+'.lock')),timeout=0):
        main(repo,sys.argv[2])
