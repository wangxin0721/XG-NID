"""Detached train-only driver with publication receipts and per-pass recovery."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

from filelock import FileLock, Timeout

import audit_directional_loo as independent
import directional_loo_preflight as run
from directional_loo_preflight import check, dump, sha, write_atomic
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment

CODE = Path(__file__).resolve().parents[1]
RESULT = run.FILES + [run.TIMING]
FINAL = RESULT + [run.RECEIPT]


def receipt(files, rev, first):
    check(re.fullmatch('[0-9a-f]{40}', first), 'Expected a pinned calculation commit')
    return dump(dict(passed=True, recomputed=True, source_commit=rev, protocol=run.LOCK,
                     prior_results=run.REF, result_commit=first, train_graphs_per_pass=107621,
                     passes=2, replay_files=run.FILES, timing_replayed=False,
                     sha256={k:sha(files[k]) for k in RESULT}, **run.ZERO))


def validate(files, rev):
    m = json.loads(files['mechanics.json'])
    check(m['topology'] == run.TOPOLOGY and m['payload']['empty'] == 568466
          and m['payload']['packets'] == 1170720 and m['payload']['outside_nonzero'] == 0
          and m['deletion630']['perturbations'] == 630 and m['deletion630']['integer_exact']
          and m['deletion630']['max_error'] <= run.probe.TOL
          and m['synthetic']['frozen_sha256'] == m['real']['frozen_sha256']
          and all(m[k] for k in ('frozen_equal','integer_exact','adjacent_two_equal','packet_rebuild_equal',
                'one_direction_equal','inclusive_reparameterization_equal','fixed_global_controls_equal')),
          'Mechanism controls failed')
    for sample, maxima in (('real','maxima'), ('synthetic','synthetic_maxima')):
        a, high = m[sample], m[maxima]
        check(a['zero_exact'] and a['matches_original'] and high['contain_h2'] == 0
              and high['deletion'] <= run.probe.TOL and high['linear_identity'] <= run.probe.TOL
              and high['add_mixed'] < 2e-6 and all(v['attention'] == [1.,1.] and
                  v['edge_attribute_gradient'] == 0 for v in a['gat'].values())
              and all(v['total'] == 2000 for v in a['modes'].values())
              and a['paths_live'] == all(v['active'] > 0 for g in
                  (a['modes']['Z5'], a['ordered'], a['two_step']) for v in g['tensors'].values()),
              'Gradient/negative control mismatch')
    rebuilt = run.build(rev, files[run.EVIDENCE], m)
    check(all(rebuilt[k] == files[k] for k in run.FILES), 'Recount differs')
    if run.TIMING in files:
        t = json.loads(files[run.TIMING])
        medians = {k:run.probe.median(v) for k,v in t['milliseconds'].items()}
        check(t['median_ms'] == medians and medians['Z0'] > 0 and medians['Z6'] > 0
              and t['ratio'] == medians['Z6']/medians['Z0'] and t['single_thread']
              and all(len(v) == 7 for v in t['milliseconds'].values()), 'Unverified benchmark')


def readback(repo, commit, folder, files):
    check(re.fullmatch('[0-9a-f]{40}', commit), 'Unpinned output')
    view = run.snapshot(repo, 'origin', commit, folder, list(files))
    actual = {k:view.data(k) for k in files}
    check(actual == files, 'Published bytes differ')
    return actual


def verify(repo, commit, folder, files, rev, first=None):
    actual = readback(repo, commit, folder, files)
    validate(actual, rev)
    print('Independent count check:', independent.recount(actual[run.EVIDENCE],
                                                         json.loads(actual['summary.json'])), flush=True)
    if first is not None:
        check(first != commit and actual[run.RECEIPT] == receipt(actual, rev, first), 'Final receipt')
        readback(repo, first, folder, {k:actual[k] for k in RESULT})


def public_files(folder, names):
    check(not folder.is_symlink() and folder.is_dir(), 'Invalid output directory')
    inventory = list(folder.rglob('*'))
    check(not any(p.is_symlink() for p in inventory) and
          {p.relative_to(folder).as_posix() for p in inventory if p.is_file()} == set(names),
          'Unexpected publication contents')
    return {k:(folder/k).read_bytes() for k in names}


def interrupted_counts(work):
    """Recover aggregate progress only. Never publish graph identifiers or local logs."""
    result = {}
    columns = set(run.stats.COLUMNS)-set(run.stats.META)
    for number in ('1','2'):
        sums = dict.fromkeys(sorted(columns), 0)
        rows, blocks = 0, 0
        for file in sorted((work/('blocks'+number)).glob('*.json')):
            try:
                saved = json.loads(file.read_bytes())
                data = saved['value'][0]
                size = len(data['h2'])
                if not (sha(dump(saved['value'])) == saved['sha256'] and set(data) == columns
                        and 0 < size <= run.BATCH and all(len(v) == size and
                        all(type(x) is int and 0 <= x <= 20 for x in v) for v in data.values())):
                    continue
                for k in columns:
                    sums[k] += sum(data[k])
                rows += size
                blocks += 1
            except (ValueError, OSError, TypeError, IndexError, KeyError):
                continue
        result[number] = dict(rows=rows, blocks=blocks, counts=sums)
    return result


def compute_pass(repo, rev, env, work, number):
    dest = work/('pass'+number)
    names = RESULT if number == '1' else run.FILES
    checkpoint = work/('pass'+number+'.done')
    if checkpoint.is_file():
        files = public_files(dest, names)
        if json.loads(checkpoint.read_bytes()) == {k:sha(v) for k,v in files.items()}:
            validate(files, rev)
            print('Reusing completed pass', number, flush=True)
            return files
    print('Rebuilding from original training graphs, pass '+number+'/2', flush=True)
    child = subprocess.Popen([sys.executable, '-B', '-u', str(CODE/'scripts'/Path(run.__file__).name),
                              str(repo), rev, str(dest), str(work/('blocks'+number)), number],
                             cwd=repo, env=env, stdin=subprocess.DEVNULL)
    try:
        if child.wait():
            raise RuntimeError('Graph scan exited '+str(child.returncode))
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    files = public_files(dest, names)
    validate(files, rev)
    write_atomic(checkpoint, dump({k:sha(v) for k,v in files.items()}))
    return files


def execute(repo, rev):
    work = repo/'tmp'/(run.OUT+'-'+rev)
    work.mkdir(exist_ok=True)
    logs = work/'publication_logs'
    logs.mkdir(exist_ok=True)
    parent = repo/'outputs'
    parent.mkdir(exist_ok=True)
    marker = work/'state.json'
    state = dict(source_commit=rev, first=None, final=None, verified=False)
    if marker.exists():
        state = json.loads(marker.read_bytes())
        name = state['directory']
        check(state['source_commit'] == rev and re.fullmatch(run.OUT+'(_[a-zA-Z0-9_-]+)?', name),
              'Output state binding')
        out = parent/name
    else:
        out = parent/run.OUT
        if out.exists() or out.is_symlink():
            out = Path(tempfile.mkdtemp(prefix=run.OUT+'_', dir=parent))
        else:
            out.mkdir()
        state['directory'] = out.name
        write_atomic(marker, dump(state))
    check(out.is_dir() and not out.is_symlink(), 'Output folder')
    print('Result directory', out, flush=True)
    remote = subprocess.check_output(['git','remote','get-url','origin'], cwd=repo, text=True).strip()
    env = os.environ.copy()
    env.update(XGNID_RELATIVE_OUTPUTS='1', GIT_AUTHOR_NAME='XG-NID artifacts',
               GIT_AUTHOR_EMAIL='artifacts@users.noreply.github.com', GIT_COMMITTER_NAME='XG-NID artifacts',
               GIT_COMMITTER_EMAIL='artifacts@users.noreply.github.com')

    def publish(folder, stage, files):
        # Raw Git logs live under tmp, never below the selected output directory.
        check(public_files(folder, files) == files, 'Output changed before publication')
        return publish_snapshot(CODE, repo, logs, env, remote, stage, output_name=folder.name)

    def retry_failure(note):
        name = note.read_text().strip()
        check(re.fullmatch(run.OUT+'_failed_[a-zA-Z0-9_-]+', name), 'Failure path')
        folder = parent/name
        names = ['failure.json','recovery.json','config.json','partial_counts.json']
        files = public_files(folder, names)
        commit = publish(folder, 'failure', files)
        readback(repo, commit, name, files)
        note.replace(note.with_suffix('.sent'))
        print('Verified failed snapshot:', commit, flush=True)

    interrupted = None
    def interrupt(sig, _):
        nonlocal interrupted
        interrupted = signal.Signals(sig).name
        raise InterruptedError(interrupted)

    handlers = {s:signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    stage = 'prepare'
    try:
        env['PATH'] = os.environ['PATH'] = lfs_environment(repo)['PATH']
        for note in sorted(work.glob('*.pending')):
            retry_failure(note)
        if state['verified']:
            stage = 'verify_existing'
            verify(repo, state['final'], out.name, public_files(out, FINAL), rev, state['first'])
        else:
            stage = 'pass1'
            files = compute_pass(repo, rev, env, work, '1')
            print(files['report.md'].decode(), flush=True)
            if state['first'] is None:
                stage = 'snapshot'
                for k,v in files.items():
                    write_atomic(out/k, v)
                state['first'] = publish(out, stage, files)
                write_atomic(marker, dump(state))
            stage = 'readback'
            verify(repo, state['first'], out.name, files, rev)
            stage = 'pass2'
            replay = compute_pass(repo, rev, env, work, '2')
            for k in run.FILES:
                check(replay[k] == files[k], 'Independent pass mismatch '+k)
            files[run.RECEIPT] = receipt(files, rev, state['first'])
            if state['final'] is None:
                stage = 'receipt'
                write_atomic(out/run.RECEIPT, files[run.RECEIPT])
                state['final'] = publish(out, stage, files)
                write_atomic(marker, dump(state))
            stage = 'final_readback'
            verify(repo, state['final'], out.name, files, rev, state['first'])
            state['verified'] = True
            write_atomic(marker, dump(state))
        print('Verified GitHub result commit:', state['final'], flush=True)
        print('Receipt:', out/run.RECEIPT, flush=True)
    except (Exception, KeyboardInterrupt) as error:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        failed = Path(tempfile.mkdtemp(prefix=run.OUT+'_failed_', dir=parent))
        failure = dict(stage=stage, error=type(error).__name__, signal=interrupted,
                       source_commit=rev, passed=False, **run.ZERO)
        recovery = dict(state, completed_blocks={str(j):len(list((work/('blocks'+str(j))).glob('*.json')))
                        for j in (1,2)}, restart='Repeat pinned launcher. Local counts require matching inputs.')
        write_atomic(failed/'partial_counts.json', dump(interrupted_counts(work)))
        write_atomic(failed/'config.json', dump(run.configuration(rev)))
        write_atomic(failed/'failure.json', dump(failure))
        write_atomic(failed/'recovery.json', dump(recovery))
        note = work/(failed.name+'.pending')
        write_atomic(note, failed.name.encode())
        try:
            retry_failure(note)
        except Exception as err:
            print('Failure sync pending. Relaunch same revision.', type(err).__name__, flush=True)
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main(repo, rev):
    check(re.fullmatch('[0-9a-f]{40}', rev), 'Full source commit required')
    lock = FileLock(str(repo/'tmp'/(run.OUT+'.lock')), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print('Existing Z preflight running. Skipped duplicate launch.', flush=True)
        return
    try:
        print('Running Z preflight PID', os.getpid(), 'source', rev, flush=True)
        execute(repo, rev)
    finally:
        lock.release()


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
