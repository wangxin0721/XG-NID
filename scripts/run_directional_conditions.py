"""Stage 21 frozen validation job. The launcher supplies a clean archive and a pinned parent."""
import json
import os
from pathlib import Path
import platform
import re
import sys

from filelock import FileLock, Timeout
import numpy as np
import torch
import torch_geometric

import directional_conditions_data as data
import directional_conditions_report as report
import directional_conditions_stats as stats
from directional_cf_report import pack
from directional_joint_report import sha
from directional_replication import ARMS, SEEDS, TAGS
from dpti_replay import check, dump, LABELS
from launch_directional_joint import publish_run

LOCK = "ea72ec40057a4cf0572b355b07ec3b2638cbb433"
OUT = "directional_conditions_v1"
RECEIPT = "publication/github_audit.json"


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=data.SOURCE,
                prior_protocol=data.prior.LOCK, prior_snapshot=data.FIRST, prior_results=data.FINAL,
                prior_receipt_sha256=data.SEAL, validation_index_sha256=data.INDEX,
                split=data.prior.SPLIT, manifest=data.prior.MANIFEST, class_order=LABELS,
                arms=list(ARMS), seeds=list(SEEDS), endpoints=list(TAGS),
                best={str(k): v for k, v in data.BEST.items()}, last=150, eval_batch=data.EVAL,
                graph_partitions=["val"], rows=13446, groups=13444, updates=0, test_reads=0,
                automatic_followup=False, pairs=stats.PAIRS, intervals=stats.INTERVALS,
                group_seed=42, bootstrap=stats.REPEATS, sparse_groups_below=30,
                length=stats.LENGTH, direction=stats.DIRECTION, payload=stats.PAYLOAD,
                draw_seeds=list(range(2100, 2100+data.DRAWS)), threshold=data.EPS,
                intervention_columns=["free", "keep"], response_order=["free", "keep"],
                prediction_columns=list(ARMS)+[f"{k}{i}" for k in ("free", "keep")
                                               for i in range(data.DRAWS)])


def verify_config(cfg, rev):
    base = protocol(rev)
    env = cfg["environment"]
    check(set(cfg) == set(base) | {"environment", "plan_sha256"} and
          all(cfg[k] == v for k, v in base.items()) and
          re.fullmatch("[0-9a-f]{64}", cfg["plan_sha256"]) and
          set(env) == {"torch", "cuda", "pyg", "numpy", "python", "gpu", "tf32", "deterministic_warn_only"}
          and env["tf32"] is False and env["deterministic_warn_only"] is True and env["cuda"] != "None",
          "Stage 21 protocol, plan or device drift")


def progress(work):
    return {str(s): {t: {a: len(list((work/"blocks"/str(s)/t/a).glob("*.block"))) for a in ARMS}
                     for t in TAGS} for s in SEEDS}


def compute(repo, work, rev, stop, mark):
    mark("stage20_readback")
    reference = data.upstream(repo)
    old, rows, flags, refs, _ = data.reference(reference)
    stop()
    folder = repo/"tmp"/(data.prior.OUT+"-"+data.SOURCE)
    mark("check_original_endpoints")
    for s in SEEDS:
        for arm in ARMS:
            for tag in TAGS:
                src = folder/f"seed{s}"/"models"/arm/(tag+".pt")
                check(src.is_file() and not src.is_symlink(), f"Missing stage 20 weight {s}/{arm}/{tag}")
    check(torch.cuda.is_available(), "Stage 21 requires the original CUDA environment")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    environment = dict(torch=str(torch.__version__), cuda=str(torch.version.cuda),
                       pyg=str(torch_geometric.__version__), numpy=str(np.__version__),
                       python=platform.python_version(), gpu=torch.cuda.get_device_name(device),
                       deterministic_warn_only=True, tf32=False)
    mark("validation_and_paired_draws")
    val, index, plan = data.prepare(repo, old, rows, flags, stop)
    cfg = dict(protocol(rev), environment=environment, plan_sha256=sha(plan.astype("u1").tobytes()))
    verify_config(cfg, rev)
    files = {"config.json": dump(cfg), "reference.npz": reference, "index.npz": pack(index)}
    token = sha(dump([cfg, {k: sha(v) for k, v in files.items()}]))
    files.update(data.sweep(folder, work, old, token, val, rows, refs, index, plan, device, stop, mark))
    stop()
    mark("condition_and_class_recount")
    return report.rebuild(files, cfg)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    check(report.rebuild(files, cfg) == files, "Anonymous stage 21 recount mismatch")


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Full calculation revision required")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, prior_results=data.FINAL,
                     result_commit=first, seeds=list(SEEDS), arms=list(ARMS), test_reads=0,
                     frozen_endpoints=24, updates=0, recomputed_from_evidence=True,
                     sha256={k: sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 21 run detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Stage 21 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
