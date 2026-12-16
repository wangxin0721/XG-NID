"""Run the isolated CPU preflight with pinned publication, audit and duplicate protection."""
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from filelock import FileLock, Timeout

import flow_edge_deviation as run
from flow_edge_diagnostics import summarize, report
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment

TRAIN = 107621
HELD = 21640
MATCHED = 13432


def verify(view, files, rev):
    for k, value in files.items():
        run.check(view.data(k) == value, 'GitHub bytes differ ' + k)
    cfg, audit, summary = (view.json(k+'.json') for k in ('config', 'audit', 'summary'))
    run.check(cfg == run.configuration(rev) and audit['source_commit'] == rev and
              audit['protocol'] == run.LOCK and audit['prior_receipt_sha256'] == run.RECEIPT_SHA and
              audit['passed'] and audit['prior_reproduced'] and audit['train_graph_reads'] == TRAIN and
              audit['formal_predictions_changed'] == audit['model_updates'] == audit['group_overlap'] == 0 and
              audit['validation_reads'] == audit['test_reads'] == audit['ordered_forward_calls'] == 0 and
              not audit['automatic_training'] and
              audit['files'] == {k: run.sha(view.data(k)) for k in run.FILES if k != 'audit.json'},
              'Experiment lineage or audit')
    records = [json.loads(line) for line in gzip.decompress(view.data('held_train.jsonl.gz')).splitlines()]
    held = summarize(records)
    splits, technical = summary['splits'], summary['structure']
    run.check(held == summary['held'] and held['held_rows'] == splits['C']['n'] == HELD
              and held['split_ids'] == splits['C']['ids_sha'] and
              held['matched'] == splits['C']['matched'] == MATCHED
              and sum(s['n'] for s in splits.values()) == TRAIN and technical['global_probe_reproduced']
              and technical['first_stage_probes_matched'] == 6
              and max(technical['max_abs_error'].values()) <= technical['tolerance'] == run.edge.TOL
              and report(summary).encode() == view.data('report.md'), 'Recomputed diagnostic mismatch')
    if run.RECEIPT in files:
        receipt = view.json(run.RECEIPT)
        run.check(receipt['passed'] and receipt['recomputed'] and receipt['source_commit'] == rev
                  and receipt['protocol'] == run.LOCK and receipt['prior_results'] == run.REF
                  and receipt['sha256'] == {k:run.sha(view.data(k)) for k in run.FILES},
                  'Unexpected publication receipt')


def complete(final, out, run=run):
    print('Verified GitHub result commit:', final)
    print('Receipt:', out/run.RECEIPT)
    print('No formal training or validation/test reads.')


def execute(repo, rev, run=run, verify=verify):
    """Both position preflights share the two-pass publication and retry contract."""
    code = Path(__file__).resolve().parents[1]
    env = lfs_environment(repo)
    os.environ['PATH'] = env['PATH']
    remote = subprocess.check_output(['git', 'remote', 'get-url', 'origin'], cwd=repo, text=True).strip()
    marker = repo/'tmp'/(run.OUT+'-'+rev+'.verified.json')
    if marker.is_file():
        done = json.loads(marker.read_bytes())
        run.check(done['source_commit'] == rev and Path(done['directory']).name == done['directory']
                  and done['directory'].startswith(run.OUT), 'Invalid completion marker')
        out = repo/'outputs'/done['directory']
        final = done['commit']
        print('Prior completion found. Checking the published files without rerunning graph scans.')
        view = run.snapshot(repo, 'origin', final, out.name, run.FILES + [run.RECEIPT])
        verify(view, {k:view.data(k) for k in run.FILES+[run.RECEIPT]}, rev)
        return complete(final, out, run)
    parent = repo/'outputs'
    parent.mkdir(exist_ok=True)
    out = parent/run.OUT
    if out.exists() or out.is_symlink():
        out = Path(tempfile.mkdtemp(dir=parent, prefix=run.OUT+'_'))
    else:
        out.mkdir()
    logs = out/'publication'
    logs.mkdir()
    print('Result directory', out, flush=True)

    def publish(stage):
        return publish_snapshot(code, repo, logs, env, remote, stage, output_name=out.name)

    interrupted_by = None

    def stop(sig, _):
        nonlocal interrupted_by
        interrupted_by = signal.Signals(sig).name
        raise InterruptedError(interrupted_by)

    watched = signal.SIGINT, signal.SIGTERM
    previous_handlers = {sig: signal.signal(sig, stop) for sig in watched}
    stage, first = 'diagnose', None
    try:
        (out/'config.json').write_bytes(run.dump(run.configuration(rev)))
        files = run.compute(repo, rev)
        for k, data in files.items():
            (out/k).write_bytes(data)
        print(files['report.md'].decode(), flush=True)
        stage = 'snapshot'
        first = publish(stage)
        stage = 'readback'
        view = run.snapshot(repo, 'origin', first, out.name, run.FILES)
        verify(view, files, rev)
        stage = 'recompute'
        print('Recomputing in a fresh process from training graphs, pass 2/2', flush=True)
        with tempfile.TemporaryDirectory(dir=repo/'tmp') as d:
            fresh = Path(d)/'replay'
            subprocess.run([sys.executable, '-B', '-u', str(Path(run.__file__).resolve()),
                            str(repo), rev, str(fresh)], env=env, check=True)
            for k in run.FILES:
                run.check((fresh/k).read_bytes() == view.data(k), 'Replay differs ' + k)
        files[run.RECEIPT] = run.dump(dict(
            passed=True, recomputed=True, source_commit=rev, protocol=run.LOCK,
            prior_results=run.REF, result_commit=first, train_graphs_per_pass=TRAIN, passes=2,
            held_training_rows=HELD, matched_diagnostic_rows=MATCHED,
            model_updates=0, validation_reads=0, test_reads=0, formal_predictions_changed=0,
            automatic_training=False, sha256={k:run.sha(v) for k,v in files.items()}))
        (out/run.RECEIPT).write_bytes(files[run.RECEIPT])
        stage = 'receipt'
        final = publish(stage)
        stage = 'final_readback'
        verify(run.snapshot(repo, 'origin', final, out.name, list(files)), files, rev)
    except (Exception, KeyboardInterrupt) as exc:
        for sig in watched:
            signal.signal(sig, signal.SIG_IGN)
        (out/'failure.json').write_bytes(run.dump(dict(stage=stage, error=type(exc).__name__,
            signal=interrupted_by, source_commit=rev, published_snapshot=first, passed=False,
            model_updates=0, test_reads=0, validation_reads=0, formal_predictions_changed=0,
            recovery='Relaunch pinned preflight. Partial folders are preserved.')))
        try:
            failed = publish('failed')
            names = [p.name for p in out.iterdir() if p.is_file()]
            snapshot = run.snapshot(repo, 'origin', failed, out.name, names)
            run.check(all(snapshot.data(n) == (out/n).read_bytes() for n in names), 'Failure readback')
            print('Verified failed snapshot:', failed)
        except Exception as err:
            print('Failure not synced', type(err).__name__, out, file=sys.stderr)
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
    pending = marker.with_suffix('.partial')
    pending.write_bytes(run.dump(dict(source_commit=rev, commit=final, directory=out.name)))
    pending.replace(marker)
    complete(final, out, run)


def main(run=run, verify=verify):
    root = Path(sys.argv[1]).resolve()
    lock = FileLock(str(root/'tmp'/(run.OUT+'.lock')), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        sys.exit('Existing preflight is running. Skipped duplicate launch.')
    try:
        print('Running preflight PID', os.getpid(), 'source', sys.argv[2], flush=True)
        execute(root, sys.argv[2], run, verify)
    finally:
        lock.release()


if __name__ == '__main__':
    main()
