"""Publish diagnosis on completion/failure/signals; independently audit Git readback."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

from filelock import FileLock
import launch_joint_transition_fusion as publisher
from launch_conditional_complement import uploaded_commit
from sync_server_outputs import lfs_environment

OUTPUT = 'representation_diagnosis_v1'


def launch(args):
    code = Path(__file__).resolve().parents[1]
    repo = args.repo.resolve()
    root = repo/'outputs'/OUTPUT
    receipts = root/'publication'
    receipts.mkdir(parents=True,exist_ok=True)
    (repo/'tmp').mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               PYTHONPATH=os.pathsep.join([str(code/'src'),str(code/'scripts'),env.get('PYTHONPATH','')]))
    child,caught,status,publication_error = None,None,1,0
    def stop(signum,frame):
        nonlocal caught
        caught = signum
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signum) if os.name=='posix' else child.terminate()
    with FileLock(str(repo/'tmp'/(OUTPUT+'.launcher.lock')),timeout=0):
        handlers = {s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
        try:
            env['PATH'] = lfs_environment(repo)['PATH']
            command = [sys.executable,'-u','-B',str(code/'scripts/run_representation_diagnosis.py'),
                       '--repo',str(repo),'--remote',args.publish_remote]
            if args.data_root:
                command += ['--data-root',str(args.data_root.resolve())]
            with (receipts/'diagnosis.log').open('ab',buffering=0) as log:
                log.write(('\n'+datetime.now(timezone.utc).isoformat()+' '+shlex.join(command)+'\n').encode())
                child = subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=os.name=='posix')
                status = child.wait()
            if caught or status < 0:
                status = 128+(caught or -status)
        except BaseException as exc:
            publisher.write(receipts/'launcher_failure.json',{'exception':repr(exc)})
        finally:
            if caught:
                status = 128+caught
            publisher.write(receipts/'diagnosis_exit.json',{'exit_code':status,'signal':caught,
                            'finished_utc':datetime.now(timezone.utc).isoformat()})
            for s in handlers:
                signal.signal(s,signal.SIG_IGN)
            try:
                exits = publisher.publish_results(code,repo,receipts,status,env,output_name=OUTPUT,
                                                  remote=args.publish_remote,exit_key='diagnosis_exit_code')
                if exits[-1]!=0:
                    raise RuntimeError('Diagnosis publication failed: '+str(exits))
                commit = uploaded_commit(receipts/'upload.log')
                if status==0:
                    audit = [sys.executable,'-B',str(code/'scripts/audit_representation_diagnosis.py'),
                             '--repo',str(repo),'--commit',commit,'--remote',args.publish_remote,
                             '--output',str(receipts/'github_audit.json')]
                    with (receipts/'audit.log').open('wb') as log:
                        subprocess.run(audit,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    exits = publisher.publish_results(code,repo,receipts,status,env,output_name=OUTPUT,
                                                      remote=args.publish_remote,exit_key='diagnosis_exit_code')
                    if exits[-1]!=0:
                        raise RuntimeError('Audit receipt upload failed')
            except BaseException as exc:
                publication_error = 1
                publisher.write(receipts/'publication_failure.json',{'exception':repr(exc),'diagnosis_exit_code':status})
                print('UPLOAD/AUDIT FAILED: '+repr(exc),flush=True)
            finally:
                for s,handler in handlers.items():
                    signal.signal(s,handler)
    publisher.write(repo/'tmp'/(OUTPUT+'.launcher_exit.json'),
                    {'exit_code':status or publication_error,'diagnosis_exit_code':status,'publication_error':publication_error})
    return status or publication_error


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    p.add_argument('--data-root',type=Path)
    p.add_argument('--publish-remote',default='origin')
    sys.exit(launch(p.parse_args()))
