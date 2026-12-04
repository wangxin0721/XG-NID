"""Run the registered screen, publish recoverable outputs, and audit Git readback."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from filelock import FileLock
from launch_joint_transition_fusion import write
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment


OUTPUT = 'interlayer_exchange_v1_r1'
REVIEW_OUTPUT = 'interlayer_exchange_200_v1'


def launch(args):
    code = Path(__file__).resolve().parents[1]
    repo = args.repo.resolve()
    output_name = REVIEW_OUTPUT if args.extend_200 else OUTPUT
    root = repo/'outputs'/output_name
    receipts = root/'publication'
    receipts.mkdir(parents=True,exist_ok=True)
    (repo/'tmp').mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=os.pathsep.join((str(code/'src'),str(code/'scripts'),env.get('PYTHONPATH',''))))
    status,publication_error,child,caught = 1,0,None,None

    def stop(signum, frame):
        nonlocal caught
        caught = signum
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signum) if os.name=='posix' else child.terminate()

    with FileLock(str(repo/'tmp'/(output_name+'.launcher.lock')),timeout=0):
        handlers = {sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            if args.publish_only:
                phase = json.loads((root/'status.json').read_text(encoding='utf-8'))['status']
                if phase not in ('completed','preflight_passed'):
                    raise ValueError('Publish-only needs a completed stage')
                status = 0
            else:
                env['PATH'] = lfs_environment(repo)['PATH']
                command = [sys.executable,'-u','-B',str(code/'scripts/run_interlayer_exchange.py'),
                           '--repo',str(repo),'--remote',args.remote]
                if args.data_root:
                    command += ['--data-root',str(args.data_root.resolve())]
                if args.preflight_only:
                    command.append('--preflight-only')
                if args.extend_200:
                    command.append('--extend-200')
                with (receipts/'training.log').open('ab',buffering=0) as log:
                    child = subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,
                                             start_new_session=os.name=='posix')
                    status = child.wait()
                if caught or status<0:
                    status = 128+(caught or -status)
        except BaseException as exc:
            write(receipts/'launcher_failure.json',{'error':repr(exc)})
            print(repr(exc),flush=True)
        finally:
            if caught:
                status = 128+caught
            for sig in handlers:
                signal.signal(sig,signal.SIG_IGN)
            if not args.publish_only:
                write(receipts/'screen_exit.json',{'exit_code':status,'signal':caught,'preflight_only':args.preflight_only,
                      'finished_utc':datetime.now(timezone.utc).isoformat()})
            phase = 'snapshot'
            try:
                if status==0 or not args.publish_only:
                    env['PATH'] = lfs_environment(repo)['PATH']
                    commit = publish_snapshot(code,repo,receipts,env,args.remote,phase,output_name=output_name)
                if status == 0:
                    phase = 'audit'
                    cmd = [sys.executable,'-B',str(code/'scripts/audit_interlayer_exchange.py'),'--repo',str(repo),
                           '--commit',commit,'--remote',args.remote,'--output',str(receipts/'github_audit.json')]
                    if args.extend_200:
                        cmd.append('--extend-200')
                    with (receipts/'audit.log').open('wb') as log:
                        subprocess.run(cmd,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    phase = 'audit_receipt'
                    publish_snapshot(code,repo,receipts,env,args.remote,phase,output_name=output_name)
            except BaseException as exc:
                publication_error = 1
                write(receipts/'publication_failure.json',{'stage':phase,'error':repr(exc),'screen_exit_code':status})
                print(f'Publication failed during {phase}: {exc!r}',flush=True)
            finally:
                for sig,handler in handlers.items():
                    signal.signal(sig,handler)
            write(repo/'tmp'/(output_name+'.launcher_exit.json'),{'exit_code':status or publication_error,
                  'screen_exit_code':status,'publication_error':publication_error})
    return status or publication_error


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--remote',default='git@github.com:wangxin0721/XG-NID.git')
    p.add_argument('--extend-200',action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--preflight-only',action='store_true')
    group.add_argument('--publish-only',action='store_true')
    args = p.parse_args()
    if args.extend_200 and args.preflight_only:
        p.error('--extend-200 resumes the audited parent, so --preflight-only is inapplicable')
    sys.exit(launch(args))
