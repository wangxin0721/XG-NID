"""Publish diagnosis on completion/failure/signals; independently audit Git readback."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile

from filelock import FileLock
import launch_joint_transition_fusion as publisher
from launch_conditional_complement import uploaded_commit
from sync_server_outputs import STAGE_KEY, audit_stage, lfs_environment, stage_identity

OUTPUT = 'representation_diagnosis_v1'


def publish_snapshot(code, repo, receipts, env, remote, stage, *, output_name=OUTPUT, verified_stages=None):
    """Read the commit from the successful attempt and keep closed logs."""
    command = [sys.executable, '-B', str(code/'scripts/sync_server_outputs.py'),
               'publish', '--repo', str(repo), '--only', output_name, '--remote', remote]
    with tempfile.TemporaryDirectory(prefix=output_name+'-', dir=repo/'tmp') as directory:
        for attempt in (1, 2):
            logfile = Path(directory)/'upload.log'
            child_env = env.copy()
            child_env.pop(STAGE_KEY, None)
            if verified_stages is not None:
                token = secrets.token_hex(16)
                child_env[STAGE_KEY] = token
            with logfile.open('wb') as log:
                result = subprocess.run(command, cwd=repo, env=child_env, stdout=log, stderr=subprocess.STDOUT)
            payload = logfile.read_bytes()
            # The publisher finished reading the directory before this write.
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            (receipts/f'{stage}_{stamp}_{attempt}.log').write_bytes(payload)
            print(payload[-6000:].decode('utf-8', errors='replace'), flush=True)
            if result.returncode == 0:
                commit = uploaded_commit(logfile)
                if verified_stages is not None:
                    try:
                        identity = stage_identity(audit_stage(repo, token))
                        verified_stages.append((token, commit, identity))
                    except (OSError, RuntimeError):
                        print("Staging identity unavailable, keeping directory", flush=True)
                return commit
    raise RuntimeError(f'{stage} upload exited {result.returncode} on the last attempt')


def completed_diagnosis(root):
    status = json.loads((root/'status.json').read_text(encoding='utf-8'))
    final = json.loads((root/'final_verification.json').read_text(encoding='utf-8'))
    if status['status'] != 'completed' or final['passed'] is not True:
        raise ValueError('Publish-only requires the completed diagnosis and its verification receipt')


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
    publish_only = getattr(args, 'publish_only', False)
    def stop(signum,frame):
        nonlocal caught
        caught = signum
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signum) if os.name=='posix' else child.terminate()
    with FileLock(str(repo/'tmp'/(OUTPUT+'.launcher.lock')),timeout=0):
        handlers = {s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
        try:
            if publish_only:
                completed_diagnosis(root)
                status = 0
            else:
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
            if publish_only:
                print('PUBLISH-ONLY CHECK FAILED: '+repr(exc), flush=True)
            else:
                publisher.write(receipts/'launcher_failure.json',{'exception':repr(exc)})
        finally:
            if caught:
                status = 128+caught
            if not publish_only:
                publisher.write(receipts/'diagnosis_exit.json',{'exit_code':status,'signal':caught,
                                'finished_utc':datetime.now(timezone.utc).isoformat()})
            for s in handlers:
                signal.signal(s,signal.SIG_IGN)
            stage = 'snapshot'
            try:
                if not publish_only or status == 0:
                    env['PATH'] = lfs_environment(repo)['PATH']
                    commit = publish_snapshot(code,repo,receipts,env,args.publish_remote,stage)
                if status==0:
                    stage = 'audit'
                    audit = [sys.executable,'-B',str(code/'scripts/audit_representation_diagnosis.py'),
                             '--repo',str(repo),'--commit',commit,'--remote',args.publish_remote,
                             '--output',str(receipts/'github_audit.json')]
                    with (receipts/'audit.log').open('wb') as log:
                        subprocess.run(audit,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    stage = 'audit_receipt'
                    publish_snapshot(code,repo,receipts,env,args.publish_remote,stage)
            except BaseException as exc:
                publication_error = 1
                publisher.write(receipts/'publication_failure.json',{'stage':stage,'exception':repr(exc),
                                'diagnosis_exit_code':status})
                print('UPLOAD/AUDIT FAILED: '+repr(exc),flush=True)
            finally:
                for s,handler in handlers.items():
                    signal.signal(s,handler)
            if not publish_only or status == 0:
                publisher.write(repo/'tmp'/(OUTPUT+'.launcher_exit.json'),
                                {'exit_code':status or publication_error,'diagnosis_exit_code':status,
                                 'publication_error':publication_error})
    return status or publication_error


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    p.add_argument('--data-root',type=Path)
    p.add_argument('--publish-remote',default='origin')
    p.add_argument('--publish-only',action='store_true',help='Publish and audit the existing verified diagnosis')
    sys.exit(launch(p.parse_args()))
