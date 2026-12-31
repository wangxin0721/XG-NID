"""Dedicated non-force Git result branch. Never use the training checkout as a publication index."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time
import uuid

from directional_joint_report import sha
from directional_joint_train import atomic, write
from dpti_replay import check, dump
from ema_swa_report import RESULT

OUT = "ema_swa_s42_v1"
REF = "refs/heads/codex/ema-swa-s42-outputs"
RECEIPT = "publication/github_audit.json"
FAIL = ("config.json", "failure.json", "recovery.json")
FINAL = (*RESULT, RECEIPT)


def hashes(files):
    return {k: sha(v) for k, v in files.items()}


def receipt(files, first):
    check(re.fullmatch("[0-9a-f]{40}", first) and set(files) == set(RESULT), "Calculation identity")
    cfg = json.loads(files["config.json"])
    record = json.loads(files["audit.json"])
    check(record["passed"] and record["source_commit"] == cfg["source_commit"]
          and record["protocol"] == cfg["protocol"] and record["test_reads"] == 0
          and record["sha256"] == {k: sha(files[k]) for k in RESULT if k != "audit.json"}, "Unsealed result")
    return dump(dict(passed=True, result_commit=first, branch=REF, source_commit=cfg["source_commit"],
                     protocol=cfg["protocol"], total_updates=record["total_updates"], test_reads=0,
                     recomputed_from_evidence=True, repeated_training=False, final_model=None,
                     sha256={k: sha(files[k]) for k in RESULT}))


def exchange(repo, work, name, files, read=None):
    """Fresh object store on every transfer, no LFS, checkout, shared refs, hooks or force push."""
    if name == OUT:
        check(set(files) in (set(RESULT), set(FINAL)), "Unlisted publication files")
    else:
        check(re.fullmatch(OUT+"_failed_[a-f0-9]{32}", name) and set(files) == set(FAIL), "Failure path")
    if read is not None:
        check(re.fullmatch("[0-9a-f]{40}", read), "Unpinned readback")
    root = "outputs/"+name+"/"
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                "GIT_COMMON_DIR", "GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        env.pop(key, None)
    env.update(GIT_TERMINAL_PROMPT="0", GIT_AUTHOR_NAME="XG-NID experiment",
               GIT_AUTHOR_EMAIL="artifacts@users.noreply.github.com",
               GIT_COMMITTER_NAME="XG-NID experiment", GIT_COMMITTER_EMAIL="artifacts@users.noreply.github.com")
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=repo, env=env,
                                     text=True, timeout=30).strip()
    with tempfile.TemporaryDirectory(prefix="git-", dir=work) as tmp:
        def git(*args, data=None, missing_ok=False):
            proc = subprocess.run(["git", "-c", "core.hooksPath="+str(Path(tmp)/"empty-hooks"),
                                   "-c", "gc.auto=0", *args], cwd=tmp, env=env, input=data,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=240)
            if missing_ok and proc.returncode == 2:
                return None
            if proc.returncode:
                raise RuntimeError(f"Isolated Git {args[0]} failed ({proc.returncode})")
            return proc.stdout

        git("init", "-q")
        git("remote", "add", "origin", remote)
        parent = None
        if git("ls-remote", "--exit-code", "--heads", "origin", REF, missing_ok=True) is not None:
            git("fetch", "--no-tags", "origin", REF)
            parent = git("rev-parse", "FETCH_HEAD").decode().strip()
            git("read-tree", parent)

        def folder(rev):
            paths = git("ls-tree", "-rz", "--name-only", rev, "--", root).decode().split("\0")
            return {p[len(root):]: git("show", rev+":"+p) for p in paths if p}

        if read is not None:
            check(parent is not None, "Missing result branch")
            git("merge-base", "--is-ancestor", read, parent)
            actual = folder(read)
            check(actual == files, "Pinned Git readback drift")
            return actual
        existing = folder(parent) if parent else {}
        if existing == files:
            return parent
        if RECEIPT in files:
            check(existing == {k: files[k] for k in RESULT}, "Calculation changed before receipt")
        else:
            check(not existing, "Refusing to replace another archived run")
        for key, data in files.items():
            if key not in existing:
                blob = git("hash-object", "-w", "--stdin", data=data).decode().strip()
                git("update-index", "--add", "--cacheinfo", "100644", blob, root+key)
        tree = git("write-tree").decode().strip()
        args = ("-p", parent) if parent else ()
        rev = git("commit-tree", tree, *args, "-m", "Archive "+name+
                  (" verification" if RECEIPT in files else "")).decode().strip()
        git("push", "origin", rev+":"+REF)
        return rev


def retry(call):
    for delay in (0, 15, 60):
        if delay:
            print("Retry Git exchange after", delay, "seconds", flush=True)
            time.sleep(delay)
        try:
            return call()
        except (OSError, RuntimeError, subprocess.SubprocessError):
            if delay == 60:
                raise


def progress(work):
    try:
        obj = json.loads((work/"seed42"/"checkpoint.json").read_bytes())
        return {k: int(obj[k]) for k in ("epoch", "cursor", "slot", "updates")}
    except (KeyError, ValueError, TypeError, OSError):
        return None


def execute(repo, rev, job):
    work = repo/"tmp"/(OUT+"-"+rev)
    work.mkdir(exist_ok=True, parents=True)
    out = repo/"outputs"/OUT
    marker = work/"state.json"
    if marker.exists():
        state = json.loads(marker.read_bytes())
        check(state["source_commit"] == rev and state["branch"] == REF, "Publication binding")
    else:
        check(not out.exists(), "Unbound stability output already exists")
        state = dict(source_commit=rev, branch=REF, ready=None, first=None, final=None, verified=False)
        write(marker, state)
    out.mkdir(exist_ok=True, parents=True)
    check(not out.is_symlink() and not work.is_symlink(), "Invalid stability directories")
    interrupted, stage = None, "prepare"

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

    def send_failure(note):
        check(re.fullmatch(OUT+"_failed_[a-f0-9]{32}", note.stem), "Failure note")
        folder = out.parent/note.stem
        files = {k: (folder/k).read_bytes() for k in FAIL}
        check(hashes(files) == json.loads(note.read_bytes()), "Pending failure evidence changed")
        commit = retry(lambda: exchange(repo, work, folder.name, files))
        retry(lambda: exchange(repo, work, folder.name, files, commit))
        note.replace(note.with_suffix(".sent"))
        print("Verified failure archive", commit, flush=True)

    handlers = {s: signal.signal(s, request) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        for pending in sorted(work.glob("*.pending")):
            send_failure(pending)
        stop()
        if state["ready"] is None:
            files = job.compute(repo, work, rev, stop, mark)
            check(set(files) == set(RESULT), "Output file list")
            for k, data in files.items():
                atomic(out/k, lambda f: f.write(data))
            state["ready"] = hashes(files)
            write(marker, state)
        else:
            mark("reuse_complete_calculation")
            files = {k: (out/k).read_bytes() for k in RESULT}
            check(hashes(files) == state["ready"], "Local calculation drift")
        job.audit(files, rev)
        stop()
        if state["first"] is None:
            mark("calculation_upload")
            state["first"] = retry(lambda: exchange(repo, work, OUT, files))
            write(marker, state)
        mark("calculation_readback")
        raw = retry(lambda: exchange(repo, work, OUT, files, state["first"]))
        job.audit(raw, rev)
        stop()
        files[RECEIPT] = receipt(raw, state["first"])
        if state["final"] is None:
            mark("receipt_upload")
            atomic(out/RECEIPT, lambda f: f.write(files[RECEIPT]))
            state["final"] = retry(lambda: exchange(repo, work, OUT, files))
            write(marker, state)
        mark("receipt_readback")
        check(state["first"] != state["final"] and all((out/k).read_bytes() == files[k] for k in FINAL),
              "Local receipt drift")
        final = retry(lambda: exchange(repo, work, OUT, files, state["final"]))
        check(final.pop(RECEIPT) == receipt(raw, state["first"]) and final == raw, "Final receipt mismatch")
        job.audit(final, rev)
        stop()
        state["verified"] = True
        write(marker, state)
        print(files["report.md"].decode(), flush=True)
        print("Verified GitHub result commit", state["final"], flush=True)
        return state
    except (Exception, KeyboardInterrupt) as error:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            folder = out.parent/(OUT+"_failed_"+uuid.uuid4().hex)
            folder.mkdir()
            write(folder/"config.json", job.protocol(rev))
            write(folder/"failure.json", dict(stage=stage, error=type(error).__name__, signal=interrupted,
                                              source_commit=rev, passed=False, test_reads=0))
            write(folder/"recovery.json", dict(**state, checkpoint=progress(work),
                                               restart="Relaunch identical source on original host."))
            note = work/(folder.name+".pending")
            write(note, hashes({k: (folder/k).read_bytes() for k in FAIL}))
            send_failure(note)
        except Exception as exc:
            print("Failure publication pending", type(exc).__name__, flush=True)
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
