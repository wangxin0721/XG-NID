"""Read-only server task for the previous five-arm fusion screen."""
import os
from pathlib import Path
import re
import sys

from filelock import FileLock, Timeout
from directional_joint_report import sha
from directional_joint_train import EVAL
from dpti_replay import check, dump, LABELS
import fusion_replay_inputs as data
from fusion_replay_probe import ARMS, EPOCH, STATS, VIEWS, EPS
import fusion_replay_report as report
from launch_directional_joint import publish_run

LOCK = "09013fdb6caf27ee8c73aeed18a6249ebc25d34e"
OUT = "fusion_replay_v1"
RECEIPT = "publication/github_audit.json"


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=data.SOURCE,
                prior_protocol=data.prior.LOCK, prior_results=data.FINAL, prior_snapshot=data.FIRST,
                prior_receipt_sha256=data.SEAL, manifest=data.prior.MANIFEST, split=data.prior.SPLIT,
                validation_index_sha256=data.INDEX, partitions=["val"], validation=13446, class_order=LABELS,
                weights=list(ARMS), endpoints=EPOCH, seed=42, batch=EVAL, views=list(VIEWS), stats=list(STATS),
                tail=[31,40], norm_floor=EPS, sparse_below=30, overlap_min=20,
                low_margin=.1, bootstrap=2000, bootstrap_seed=42, model_updates=0,
                train_graph_reads=0, test_reads=0, automatic_followup=False)


def progress(work):
    return {tag:{k:len(list((work/"blocks"/tag/k).glob("*.block"))) for k in ARMS} for tag in EPOCH}


def compute(repo, work, rev, stop, mark):
    mark("verify_five_arm_receipt")
    files = data.upstream(repo)
    stop()
    cfg = protocol(rev)
    files["config.json"] = dump(cfg)
    mark("load_original_weights")
    data.calculate(repo,work,cfg,files,stop,mark)
    stop()
    mark("frozen_recount")
    return report.rebuild(files,cfg)


def audit(files, rev):
    check(report.rebuild(files,protocol(rev)) == files, "Frozen validation recount mismatch")


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Calculation commit required")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, result_commit=first,
                     prior_results=data.FINAL, prior_source=data.SOURCE, validation=13446,
                     model_updates=0, train_graph_reads=0, test_reads=0, checkpoints=4,
                     recomputed_from_evidence=True, sha256={k:sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing fusion replay detected. Duplicate skipped.",flush=True)
        return
    try:
        print("Frozen Row and Pair replay PID",os.getpid(),"revision",rev,flush=True)
        publish_run(repo,rev,sys.modules[__name__],compute,report.RESULT,receipt,progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
