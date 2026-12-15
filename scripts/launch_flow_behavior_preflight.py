"""Run one isolated preflight, publish its files and verify the exact two snapshots."""
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from filelock import FileLock, Timeout

import flow_behavior_preflight as g
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment

RECEIPT = 'publication/github_audit.json'
RUN_NAME = g.OUT
TRAIN_SIZE = 107621


def verify(view, files, rev):
    for name, payload in files.items():
        g.check(view.data(name) == payload, 'GitHub bytes differ ' + name)
    cfg, audit, summary = (view.json(k+'.json') for k in ('config', 'audit', 'summary'))
    g.check(cfg == g.configuration(rev) and audit['source_commit']==rev and audit['protocol']==g.LOCK
            and audit['passed'] and audit['train_graph_reads']==TRAIN_SIZE and audit['group_overlap']==0
            and audit['validation_reads']==audit['test_reads']==audit['model_updates']==0
            and audit['ordered_forward_calls']==0 and not audit['automatic_training']
            and audit['files']=={k:g.sha(view.data(k)) for k in g.FILES if k!='audit.json'},
            'Audit or protocol binding')
    rows = list(map(json.loads,gzip.decompress(view.data('held_train.jsonl.gz')).splitlines()))
    stats = g.summarize(rows)
    splits = summary['plan']['splits']
    g.check(stats==summary['held'] and len(rows)==splits['C']['n']
            and splits['C']['matched']==stats['subsets']['all']['probes']['n']
            and splits['C']['ids_sha']==g.sha('|'.join(r['sample_id'] for r in rows).encode())
            and summary['plan']['group_overlap']==0
            and summary['coverage']['all']['n']==sum(s['n'] for s in splits.values())==TRAIN_SIZE
            and g.report(summary).encode()==view.data('report.md'),
            'Recomputed holdout totals differ')
    return stats['held_rows'], stats['subsets']['all']['probes']['n']


def run(repo, rev):
    code = Path(__file__).resolve().parents[1]
    env = lfs_environment(repo)
    os.environ['PATH'] = env['PATH']
    remote = subprocess.check_output(['git', 'remote', 'get-url', 'origin'], cwd=repo, text=True).strip()
    parent = repo/'outputs'
    parent.mkdir(exist_ok=True)
    out = parent/RUN_NAME
    if out.exists() or out.is_symlink():
        out = Path(tempfile.mkdtemp(dir=parent, prefix=RUN_NAME+'_'))
    else:
        out.mkdir()
    logs = out/'publication'
    logs.mkdir()
    print('Result directory', out, flush=True)

    def publish(stage):
        return publish_snapshot(code, repo, logs, env, remote, stage, output_name=out.name)

    stop_signal = None

    def interrupted(sig, _):
        nonlocal stop_signal
        stop_signal = signal.Signals(sig).name
        raise InterruptedError('Signal ' + str(sig))

    # Preserve the inherited SIGHUP ignore disposition in the worker and its children.
    signals = (signal.SIGTERM, signal.SIGINT)
    for sig in signals:
        signal.signal(sig, interrupted)
    stage, commit = 'preflight', None
    try:
        (out/'config.json').write_bytes(g.dump(g.configuration(rev)))
        files = g.compute(repo, rev)
        for k, v in files.items():
            (out/k).write_bytes(v)
        print(files['report.md'].decode(), flush=True)
        stage = 'snapshot'
        commit = publish(stage)
        stage = 'readback'
        snap = g.snapshot(repo, 'origin', commit, out.name, g.FILES)
        count, paired = verify(snap, files, rev)
        stage = 'recompute'
        print('Independent CPU preflight replay from training graphs', flush=True)
        with tempfile.TemporaryDirectory(dir=repo/'tmp') as tmp:
            fresh = Path(tmp)/'replay'
            subprocess.run([sys.executable, '-B', '-u', str(code/'scripts/flow_behavior_preflight.py'),
                            str(repo), rev, str(fresh)], env=env, check=True)
            for k in g.FILES:
                g.check((fresh/k).read_bytes() == snap.data(k), 'Isolated replay differs ' + k)
        files[RECEIPT] = g.dump(dict(passed=True, recomputed=True, source_commit=rev, protocol=g.LOCK,
                                    result_commit=commit, train_graphs_per_pass=107621, passes=2,
                                    held_training_rows=count, matched_diagnostic_rows=paired,
                                    model_updates=0, validation_reads=0, test_reads=0,
                                    formal_predictions_changed=0, automatic_training=False,
                                    sha256={k:g.sha(v) for k, v in files.items()}))
        (out/RECEIPT).write_bytes(files[RECEIPT])
        stage = 'receipt'
        final = publish(stage)
        stage = 'final_readback'
        verify(g.snapshot(repo, 'origin', final, out.name, list(files)), files, rev)
        print('Verified GitHub result commit:', final)
        print('Receipt:', out/RECEIPT)
        print('Held training rows:', count, 'Diagnostic rows:', paired, 'No formal training.')
    except (Exception, KeyboardInterrupt) as exc:
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        (out/'failure.json').write_bytes(g.dump(dict(stage=stage, error=type(exc).__name__, signal=stop_signal,
            source_commit=rev, published_snapshot=commit, passed=False, model_updates=0, test_reads=0,
            validation_reads=0, formal_predictions_changed=0, recovery='rerun preflight in fresh directory')))
        try:
            failed = publish('failed')
            names = [p.name for p in out.iterdir() if p.is_file()]
            view = g.snapshot(repo,'origin',failed,out.name,names)
            g.check(all(view.data(n)==(out/n).read_bytes() for n in names),'Failure readback')
            print('Verified failed snapshot:',failed,flush=True)
        except Exception as err:
            print('Failure not synced', type(err).__name__, out, file=sys.stderr)
        raise


if __name__ == '__main__':
    repo = Path(sys.argv[1]).resolve()
    lock = FileLock(str(repo/'tmp'/(g.OUT+'.lock')), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        sys.exit('Flow behavior preflight already running. Skipping duplicate launch.')
    try:
        print('Running preflight PID', os.getpid(), 'source', sys.argv[2], flush=True)
        run(repo, sys.argv[2])
    finally:
        lock.release()
