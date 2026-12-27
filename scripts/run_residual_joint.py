"""User-launched stage 23. Fixed train/validation partition and no automatic follow-up."""
import gzip
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time

from filelock import FileLock, Timeout
import numpy as np
import torch
import torch_geometric

import residual_joint_report as report
from directional_cf_inputs import INDEX
from directional_joint_data import Inputs, load_packed, MANIFEST, SPLIT
from directional_joint_report import sha
from directional_joint_train import Race, write, EPOCHS, BATCH, EVAL
from dpti_replay import check, dump, snapshot, LABELS
from launch_directional_joint import publish_run
from residual_joint_replay import (SEEDS, PAIRS, VIEWS, SUPPORT, EPS, structure, frozen, validate_flags)
from run_directional_replication import INPUT_BINDING, progress
from xgnid.residual_joint import ARMS, GAINS, ResidualOrdered

LOCK = "40db18b0ec46ad07f41a90e51c6f83dd4898a7e1"
SOURCE = "b00143c82f61999409583ddbe853cdae3fb07baa"
PRIOR_LOCK = "7a20cfd245b5152563e90a1539047fc9933752f8"
FIRST = "70aee8adf8aaa98684a2891e4b01175ae7118dd1"
FINAL = "192aaadd496bbde759ac4b1a770217b123812756"
SEAL = "6db6e62462aea3dfc7eb7b71f96d60775d573e8fa61ae64bf8e2e3c6d4cc887a"
OUT = "residual_joint_v1"
RECEIPT = "publication/github_audit.json"


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=SOURCE, prior_protocol=PRIOR_LOCK,
                prior_results=FINAL, prior_snapshot=FIRST, prior_receipt_sha256=SEAL,
                split=SPLIT, manifest=MANIFEST, inputs_sha256=INPUT_BINDING,
                validation_index_sha256=INDEX, partitions=["train", "val"], class_order=LABELS,
                arms=ARMS, gains=GAINS, seeds=list(SEEDS), epochs=EPOCHS, batch=BATCH,
                eval_batch=EVAL, loss="mean NLL", optimizer="Adam", lr=.001, betas=[.9, .999],
                weight_decay=0, eps=1e-8, train_bn=True, from_scratch=True,
                selection="max validation macro-F1 epochs 1..150, earliest tie",
                pairs=[a+"-"+b for a, b in PAIRS], primary="B", tail=30, bootstrap=2000, group_seed=42,
                support_columns=list(SUPPORT), threshold=EPS, replay_views={k: list(v) for k, v in VIEWS.items()},
                test_reads=0, automatic_followup=False)


def upstream(repo):
    names = ["config.json", "audit.json"]
    folder = "directional_residual_v1"
    a = snapshot(repo, "origin", FIRST, folder, names)
    b = snapshot(repo, "origin", FINAL, folder, names+[RECEIPT])
    raw = b.data(RECEIPT)
    check(sha(raw) == SEAL, "Stage 22 receipt digest")
    seal = json.loads(raw)
    check(seal["passed"] and seal["result_commit"] == FIRST and seal["recomputed_from_evidence"]
          and seal["synthetic_repeated"] and len(seal["sha256"]) == 14, "Stage 22 receipt binding")
    data = {k: a.data(k) for k in names}
    check(all(b.data(k) == v and sha(v) == seal["sha256"][k] for k, v in data.items()),
          "Stage 22 archived bytes changed")
    cfg, audit = (json.loads(data[k]) for k in names)
    check(audit["passed"] and audit["sha256"] == {k: v for k, v in seal["sha256"].items()
                                                   if k != "audit.json"}
          and audit["interpretation"] == "structural_response_only" and audit["oracle_batches"] == 841
          and cfg["rows"] == audit["train_rows"] == seal["train_rows"] == 107621
          and cfg["manifest"] == MANIFEST and cfg["split"] == SPLIT
          and all(x["source_commit"] == SOURCE and x["protocol"] == PRIOR_LOCK
                  and x["updates"] == x["validation_reads"] == x["test_reads"] == 0
                  for x in (cfg, audit, seal)), "Stage 22 computation audit")


def verify_config(cfg, rev):
    lock = protocol(rev)
    check(set(cfg) == set(lock) | {"inputs", "environment", "support", "preparation_seconds"}
          and all(cfg[k] == v for k, v in lock.items())
          and sha(json.dumps(cfg["inputs"], sort_keys=True).encode()) == INPUT_BINDING
          and cfg["environment"]["tf32"] is False and cfg["environment"]["cuda"] != "None"
          and math.isfinite(cfg["preparation_seconds"]) and cfg["preparation_seconds"] >= 0,
          "Formal source, cohort or budget drift")
    for part, packets in (("train", 1170720), ("val", 147485)):
        desc = cfg["support"][part]
        check(desc["flows"] == cfg["inputs"][part]["size"] and desc["packets"] == packets
              and re.fullmatch("[0-9a-f]{64}", desc["sha256"])
              and set(desc["counts"]) == set(SUPPORT)
              and all(0 <= n <= desc["flows"] for n in desc["counts"].values()), "Support drift")
    counts = cfg["support"]["train"]["counts"]
    check((counts["A"], counts["B"], counts["partial_both"]) == (18082, 8550, 10830),
          "Training opportunity differs from stage 22")


def paired_runs(work, cfg, train, val, conditions, flags, fresh_validation, device, stop, mark):
    files = {"config.json": dump(cfg), report.FLAGS: gzip.compress(flags.tobytes(), mtime=0)}
    common, message = set(), set()
    for seed in SEEDS:
        stop()
        mark(f"paired_seed_{seed}")
        race = Race(work/f"seed{seed}", dict(cfg, seed=seed), train, val, device, stop,
                    cfg["epochs"], cfg["batch"], seed_value=seed, arms=ARMS, model_factory=ResidualOrdered)
        signature = race.init["common"], race.init["message"]
        check(signature[0] not in common and signature[1] not in message
              and (seed != 42 or signature == report.BASE42)
              and race.init["parameters"] == report.PARAMETERS, "Seed, capacity or initial state drift")
        common.add(signature[0])
        message.add(signature[1])
        race.fit()
        stop()
        mark(f"raw_and_frozen_replay_{seed}")
        fresh = fresh_validation()
        replay = race.replay(fresh)
        blob = frozen(race, fresh, replay, flags)
        rows, bundle = report.seed_files(race, replay, conditions, blob)
        check(files.setdefault(report.ROWS, rows) == rows, "Cohort changed across seeds")
        files.update(bundle)
        del race, fresh
        stop()
    mark("paired_recount")
    return report.rebuild(files, cfg)


def compute(repo, work, rev, stop, mark):
    mark("stage22_readback")
    upstream(repo)
    stop()
    check(torch.cuda.is_available(), "This run requires CUDA")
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
    mark("graphs_and_structural_support")
    start = time.perf_counter()
    source = Inputs(repo)
    train, val = (load_packed(source, part, stop) for part in ("train", "val"))
    conditions = val.conditions(train)
    check(sha(np.asarray(conditions, dtype="<i8").tobytes()) == INDEX, "Validation index drift")
    _, tr = structure(train, stop)
    flags, va = structure(val, stop)
    metadata = work/"preparation.json"
    if not metadata.exists():
        write(metadata, dict(seconds=time.perf_counter()-start))
    cfg = dict(protocol(rev), inputs=source.binding, environment=environment,
               preparation_seconds=json.loads(metadata.read_bytes())["seconds"],
               support=dict(train=tr, val=va))
    verify_config(cfg, rev)
    validate_flags(cfg, np.asarray(conditions), flags)
    print("Locked comparison", cfg, flush=True)

    def fresh_validation():
        clean = Inputs(repo)
        check(clean.binding == source.binding, "Manifest drift")
        fresh = load_packed(clean, "val", stop)
        check(fresh.conditions(train) == conditions, "Fresh validation order drift")
        flags2, desc = structure(fresh, stop)
        check(desc == va and np.array_equal(flags2, flags), "Structural support drift")
        return fresh

    return paired_runs(work, cfg, train, val, conditions, flags, fresh_validation, device, stop, mark)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    check(report.rebuild(files, cfg) == files, "Anonymous recount mismatch")


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Full calculation revision required")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, prior_results=FINAL,
                     result_commit=first, seeds=list(SEEDS), arms=list(ARMS), test_reads=0,
                     verified_endpoints=report.ENDPOINTS, updates_per_arm=31650,
                     recomputed_from_evidence=True, repeated_training=False,
                     sha256={k: sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 23 run detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Stage 23 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
