"""Local transactional recovery, allowlisted publication and two GitHub readbacks."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

from filelock import FileLock, Timeout

import run_directional_joint as run
from directional_joint_report import RESULT, sha
from directional_joint_train import atomic, write
from dpti_replay import check, dump
from launch_directional_loo import public_files, readback
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import cleanup_verified, lfs_environment

CODE = Path(__file__).resolve().parents[1]
FINAL = RESULT+[run.RECEIPT]
FAIL = ["failure.json", "recovery.json", "config.json"]


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Unpinned calculation commit")
    return dump(dict(passed=True, source_commit=rev, protocol=run.LOCK, prior_results=run.FINAL,
                     result_commit=first, test_reads=0, verified_raw_replay=True,
                     recomputed_selection_and_paired_metrics=True, repeated_training=False,
                     sha256={k: sha(files[k]) for k in RESULT}))


def training_progress(work):
    checkpoint = {}
    try:
        x = json.loads((work/"checkpoint.json").read_bytes())
        checkpoint = {k: int(x[k]) for k in ("epoch", "cursor", "updates")}
        checkpoint["partial_validation_best"] = {
            k: [int(x["best"][k]["epoch"]), float(x["best"][k]["macro_f1"])]
            for k in run.ARMS if k in x["best"]}
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return checkpoint


def execute(repo, rev):
    return publish_run(repo, rev, run, run.train, RESULT, receipt, training_progress)


def publish_run(repo, rev, job, compute, result_names, make_receipt, progress):
    """Share recovery and two-commit publication without sharing a compute entrypoint."""
    final_names = result_names+[job.RECEIPT]
    work = repo/"tmp"/(job.OUT+"-"+rev)
    work.mkdir(exist_ok=True, parents=True)
    parent = repo/"outputs"
    parent.mkdir(exist_ok=True)
    logs = work/"publication_logs"
    logs.mkdir(exist_ok=True)
    marker = work/"state.json"
    if marker.exists():
        state = json.loads(marker.read_bytes())
        check(state["source_commit"] == rev and re.fullmatch(job.OUT+"(_[a-zA-Z0-9_-]+)?", state["directory"]),
              "Output binding")
        out = parent/state["directory"]
    else:
        out = parent/job.OUT
        if out.exists() or out.is_symlink():
            out = Path(tempfile.mkdtemp(prefix=job.OUT+"_", dir=parent))
        else:
            out.mkdir()
        state = dict(source_commit=rev, directory=out.name, ready=None, first=None, final=None, verified=False)
        write(marker, state)
    check(out.is_dir() and not out.is_symlink(), "Invalid output directory")
    print("Result directory", out, flush=True)
    env = os.environ.copy()
    env.update(XGNID_RELATIVE_OUTPUTS="1", GIT_AUTHOR_NAME="XG-NID artifacts",
               GIT_AUTHOR_EMAIL="artifacts@users.noreply.github.com", GIT_COMMITTER_NAME="XG-NID artifacts",
               GIT_COMMITTER_EMAIL="artifacts@users.noreply.github.com", GIT_TERMINAL_PROMPT="0")
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=repo, text=True).strip()
    interrupted, stage = None, "prepare"
    stages = []  # Never recover cleanup targets from state, logs or directory scans.

    def mark(name):
        nonlocal stage
        stage = name
        print("Stage", name, flush=True)

    def request(sig, _):
        nonlocal interrupted
        interrupted = signal.Signals(sig).name

    def stop():
        if interrupted:
            raise InterruptedError(interrupted)

    def retry(call):
        for delay in (0, 15, 60):
            if delay:
                print("Retrying", stage, "after", delay, "seconds", flush=True)
                time.sleep(delay)
            try:
                return call()
            except (RuntimeError, OSError, subprocess.SubprocessError):
                if delay == 60:
                    raise

    def send(folder, name, files):
        def upload():
            check(public_files(folder, files) == files, "Unexpected public output")
            result = publish_snapshot(CODE, repo, logs, env, remote, name, output_name=folder.name,
                                      verified_stages=stages if name in ("calculation_upload", "receipt_upload") else None)
            check(re.fullmatch("[0-9a-f]{40}", result), "Invalid upload commit")
            return result
        return retry(upload)

    def retry_failure(note):
        name = note.read_text().strip()
        check(re.fullmatch(job.OUT+"_failed_[a-zA-Z0-9_-]+", name), "Failure path")
        folder = parent/name
        files = public_files(folder, FAIL)
        commit = send(folder, "failure", files)
        retry(lambda: readback(repo, commit, name, files))
        note.replace(note.with_suffix(".sent"))
        print("Verified failure archive", commit, flush=True)

    handlers = {s: signal.signal(s, request) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        env["PATH"] = os.environ["PATH"] = lfs_environment(repo)["PATH"]
        for note in sorted(work.glob("*.pending")):
            retry_failure(note)
        stop()
        if state["ready"] is None:
            files = compute(repo, work, rev, stop, mark)
            check(set(files) == set(result_names), "Invalid artifact set")
            for name, data in files.items():
                atomic(out/name, lambda f: f.write(data))
            state["ready"] = {k: sha(data) for k, data in files.items()}
            write(marker, state)
        else:
            mark("reuse_complete_calculation")
            files = {k: (out/k).read_bytes() for k in result_names}
            check(state["ready"] == {k: sha(data) for k, data in files.items()}, "Ready output drift")
            job.audit(files, rev)
        stop()
        if state["first"] is None:
            mark("calculation_upload")
            state["first"] = send(out, stage, files)
            write(marker, state)
        mark("calculation_readback")
        actual = retry(lambda: readback(repo, state["first"], out.name, files))
        job.audit(actual, rev)
        stop()
        files[job.RECEIPT] = make_receipt(actual, rev, state["first"])
        if state["final"] is None:
            mark("receipt_upload")
            atomic(out/job.RECEIPT, lambda f: f.write(files[job.RECEIPT]))
            state["final"] = send(out, stage, files)
            write(marker, state)
        mark("final_readback")
        check(state["final"] != state["first"] and public_files(out, final_names) == files, "Local receipt drift")
        final = retry(lambda: readback(repo, state["final"], out.name, files))
        check(final.pop(job.RECEIPT) == make_receipt(actual, rev, state["first"]) and final == actual,
              "Final GitHub receipt mismatch")
        job.audit(final, rev)
        stop()
        state["verified"] = True
        write(marker, state)
        print(files["report.md"].decode(), flush=True)
        print("Verified GitHub result commit:", state["final"], flush=True)
        cleanup_verified(repo, stages, {state["first"], state["final"]}, lambda: interrupted is not None)
    except (Exception, KeyboardInterrupt) as error:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        failed = Path(tempfile.mkdtemp(prefix=job.OUT+"_failed_", dir=parent))
        checkpoint = progress(work)
        write(failed/"failure.json", dict(stage=stage, error=type(error).__name__, signal=interrupted,
                                         source_commit=rev, passed=False, test_reads=0))
        write(failed/"config.json", job.protocol(rev))
        write(failed/"recovery.json", dict(**state, checkpoint=checkpoint,
                                         restart="Relaunch the identical pinned revision on the original host."))
        note = work/(failed.name+".pending")
        note.write_text(failed.name)
        try:
            retry_failure(note)
        except Exception as exc:
            print("Failure publication pending", type(exc).__name__, flush=True)
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision")
    lock = FileLock(str(repo/"tmp"/(run.OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 18 run detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Stage 18 PID", os.getpid(), "revision", rev, flush=True)
        execute(repo, rev)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
