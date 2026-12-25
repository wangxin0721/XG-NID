"""User-launched CUDA replication of four paired arms. No test partition or follow-up."""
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

import run_directional_counterfactual as prior
import directional_replication_report as report
from directional_replication import (ARMS, SEEDS, PAIRS, CONTROL_SEED, VIEWS, attach, cross_replay)
from directional_joint_data import Inputs, load_packed, MANIFEST, SPLIT
from directional_joint_report import sha
from directional_joint_train import Race, write, EPOCHS, BATCH, EVAL
from dpti_replay import check, dump, snapshot, LABELS
from launch_directional_joint import publish_run

LOCK = "fb96eef2ef5bd738d966555ebf4ddbf9d9ca4c34"
SOURCE = "b54350438e36ea4ffabda84c0115f37115e23c9a"
FIRST = "1e8dd74de0ffc8a9c7a8f33dfd651866c970a694"
FINAL = "4a4db828e17be33666e76a835bb44b085da1199b"
SEAL = "f58bf4616111f4236f9b4df476253f9382ae7029a130f60b7233e36ac8d97bfe"
INPUT_BINDING = "0bdf5ec78b2a53dea26b8224c29dfa8d4923b6f9f263fa173291a04125bf58bb"
OUT = "directional_replication_v1"
RECEIPT = "publication/github_audit.json"


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=SOURCE, prior_protocol=prior.LOCK,
                prior_results=FINAL, prior_snapshot=FIRST, prior_receipt_sha256=SEAL,
                split=SPLIT, manifest=MANIFEST, inputs_sha256=INPUT_BINDING,
                validation_index_sha256=prior.inputs.INDEX, partitions=["train", "val"],
                class_order=LABELS, arms=ARMS, seeds=list(SEEDS), epochs=EPOCHS, batch=BATCH,
                eval_batch=EVAL, loss="mean NLL", optimizer="Adam", lr=.001, betas=[.9, .999],
                weight_decay=0, eps=1e-8, train_bn=True, from_scratch=True,
                selection="max validation macro-F1 epochs 1..150, earliest tie",
                pairs=[a+"-"+b for a, b in PAIRS], tail=30, bootstrap=2000, group_seed=42,
                control_seed=CONTROL_SEED, partition_codes=["same", "complement", "changed"],
                replay_views=list(VIEWS), test_reads=0, automatic_followup=False)


def upstream(repo):
    keys = prior.report.RESULT
    a = snapshot(repo, "origin", FIRST, prior.OUT, keys)
    b = snapshot(repo, "origin", FINAL, prior.OUT, keys+[prior.RECEIPT])
    seal = b.data(prior.RECEIPT)
    check(sha(seal) == SEAL, "Stage 19 receipt digest")
    raw = {k: a.data(k) for k in keys}
    check(all(b.data(k) == v for k, v in raw.items()) and seal == prior.receipt(raw, SOURCE, FIRST),
          "Stage 19 snapshot or receipt drift")
    prior.audit(raw, SOURCE)


def verify_config(cfg, rev):
    lock = protocol(rev)
    check(set(cfg) == set(lock) | {"inputs", "environment", "grouping", "preparation_seconds"}
          and all(cfg[k] == v for k, v in lock.items())
          and sha(json.dumps(cfg["inputs"], sort_keys=True).encode()) == INPUT_BINDING
          and cfg["environment"]["tf32"] is False and cfg["environment"]["cuda"] != "None"
          and cfg["grouping"]["train"]["packets"] == 1170720
          and cfg["grouping"]["val"]["packets"] == 147485
          and cfg["grouping"]["train"]["eligible"] == 24466
          and cfg["grouping"]["val"]["eligible"] == 3084
          and math.isfinite(cfg["preparation_seconds"]) and cfg["preparation_seconds"] >= 0,
          "Formal stage 20 source, cohort or budget drift")


def progress(work):
    seeds = {}
    for seed in SEEDS:
        try:
            c = json.loads((work/f"seed{seed}"/"checkpoint.json").read_bytes())
            seeds[str(seed)] = {k: int(c[k]) for k in ("epoch", "cursor", "updates")}
        except (KeyError, ValueError, TypeError, OSError):
            seeds[str(seed)] = None
    return seeds


def paired_runs(work, cfg, train, val, conditions, flags, fresh_validation, device, stop, mark):
    files = {"config.json": dump(cfg), report.FLAGS: gzip.compress(flags.tobytes(), mtime=0)}
    common, message = set(), set()
    for seed in SEEDS:
        stop()
        mark(f"paired_seed_{seed}")
        race = Race(work/f"seed{seed}", dict(cfg, seed=seed), train, val, device, stop,
                    cfg["epochs"], cfg["batch"], seed_value=seed, arms=ARMS)
        signature = race.init["common"], race.init["message"]
        check(signature[0] not in common and signature[1] not in message and
              (seed != 42 or signature == report.BASE42), "Seed reuse or baseline initialization drift")
        common.add(signature[0])
        message.add(signature[1])
        race.fit()
        stop()
        mark(f"raw_and_frozen_replay_{seed}")
        fresh = fresh_validation()
        replay = race.replay(fresh)
        frozen = cross_replay(race, fresh, replay, flags)
        rows, bundle = report.seed_files(race, replay, conditions, frozen)
        check(files.setdefault(report.ROWS, rows) == rows, "Cohort changed across seeds")
        files.update(bundle)
        del race, fresh
        stop()
    mark("paired_recount")
    return report.rebuild(files, cfg)


def compute(repo, work, rev, stop, mark):
    mark("stage19_readback")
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
    mark("graphs_and_partition")
    start = time.perf_counter()
    source = Inputs(repo)
    train, val = (load_packed(source, part, stop) for part in ("train", "val"))
    conditions = val.conditions(train)
    check(sha(np.asarray(conditions, dtype="<i8").tobytes()) == prior.inputs.INDEX,
          "Stage 18 validation index drift")
    _, train_summary = attach(train, "train")
    flags, val_summary = attach(val, "val")
    # Keep the first preparation cost when resuming, never bind to a new wall time.
    metadata = work/"preparation.json"
    if not metadata.exists():
        write(metadata, dict(seconds=time.perf_counter()-start))
    cfg = dict(protocol(rev), inputs=source.binding, environment=environment,
               preparation_seconds=json.loads(metadata.read_bytes())["seconds"],
               grouping=dict(train=train_summary, val=val_summary))
    verify_config(cfg, rev)
    report.validate_flags(cfg, flags, np.asarray(conditions))
    print("Locked comparison", cfg, flush=True)

    def fresh_validation():
        clean = Inputs(repo)
        check(clean.binding == source.binding, "Manifest drift")
        fresh = load_packed(clean, "val", stop)
        check(fresh.conditions(train) == conditions, "Validation replay conditions drift")
        reproduced, desc = attach(fresh, "val")
        check(desc == val_summary and np.array_equal(flags, reproduced), "Random control drift")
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
                     verified_endpoints=24, updates_per_arm=31650, recomputed_from_evidence=True,
                     sha256={k: sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 20 run detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Stage 20 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
