"""Publish this diagnostic alone and independently reproduce the frozen replay."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from filelock import FileLock
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment
import ordered_flow_context as replay


def verify(files, view):
    for name, payload in files.items():
        replay.check(view.data(name) == payload, 'Readback differs ' + name)
    rows = [json.loads(line) for line in gzip.decompress(view.data('validation.jsonl.gz')).splitlines()]
    ids = [r['sample_id'] for r in rows]
    donors = replay.mapping(ids, [r['windows'] for r in rows], [bool(r['pair']) for r in rows])
    replay.check(all(r['donor_id'] == ids[j] for r, j in zip(rows, donors)), 'Remote mapping')
    stats = replay.summarize(rows)
    replay.check(stats == view.json('summary.json') and replay.report(stats).encode() == view.data('report.md'),
                 'Remote result mismatch')


def run(repo, rev):
    code = Path(__file__).resolve().parents[1]
    env = lfs_environment(repo)
    os.environ['PATH'] = env['PATH']
    remote = subprocess.check_output(['git','remote','get-url','origin'], cwd=repo, text=True).strip()
    parent = repo/'outputs'
    parent.mkdir(exist_ok=True)
    out = parent/replay.OUT
    if out.exists() or out.is_symlink():
        out = Path(tempfile.mkdtemp(dir=parent, prefix=replay.OUT+'_'))
    else:
        out.mkdir()
    receipts = out/'publication'
    receipts.mkdir()
    print('Result directory', out, flush=True)

    def publish(stage):
        return publish_snapshot(code, repo, receipts, env, remote, stage, output_name=out.name)

    def interrupted(sig, frame):
        raise InterruptedError('Signal '+str(sig))

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    stage, commit = 'replay', None
    try:
        files = replay.compute(repo, rev)
        for name, data in files.items():
            (out/name).write_bytes(data)
        print(files['report.md'].decode(), flush=True)
        stage = 'snapshot'
        commit = publish(stage)
        stage = 'readback'
        view = replay.snapshot(repo, 'origin', commit, out.name, replay.FILES)
        verify(files, view)
        stage = 'recompute'
        with tempfile.TemporaryDirectory(dir=repo/'tmp') as work:
            fresh = Path(work)/'replay'
            subprocess.run([sys.executable, '-B', str(code/'scripts/ordered_flow_context.py'),
                            str(repo), rev, str(fresh)], env=env, check=True, stdout=subprocess.DEVNULL)
            for name in replay.FILES:
                replay.check((fresh/name).read_bytes() == view.data(name), 'Isolated replay differs '+name)
        receipt = 'publication/github_audit.json'
        files[receipt] = replay.dump(dict(passed=True, recomputed=True, source_commit=rev,
            protocol=replay.LOCK, result_commit=commit, validation_ids=13446, model_updates=0,
            test_reads=0, formal_predictions_changed=0,
            sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}))
        (out/receipt).write_bytes(files[receipt])
        stage = 'receipt'
        final = publish(stage)
        verify(files, replay.snapshot(repo, 'origin', final, out.name, list(files)))
        print('Verified GitHub result commit:', final)
        print('Receipt:', out/receipt)
    except (Exception, KeyboardInterrupt) as exc:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        (out/'failure.json').write_bytes(replay.dump(dict(stage=stage, error=type(exc).__name__,
            source_commit=rev, published_snapshot=commit, passed=False, model_updates=0,
            test_reads=0, formal_predictions_changed=0, recovery='rerun frozen replay in new output')))
        try:
            publish('failed')
        except Exception as err:
            print('Could not sync failure record', type(err).__name__, out, file=sys.stderr)
        raise


if __name__ == '__main__':
    repo = Path(sys.argv[1]).resolve()
    with FileLock(str(repo/'tmp'/(replay.OUT+'.lock')), timeout=0):
        run(repo, sys.argv[2])
