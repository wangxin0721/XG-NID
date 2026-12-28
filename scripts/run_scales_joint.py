"""User-launched stage 26. Fixed train/validation partition and no automatic follow-up."""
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

import scales_joint_report as report
from directional_cf_inputs import INDEX
from directional_joint_data import Inputs, load_packed, MANIFEST, SPLIT
from directional_joint_report import sha
from directional_joint_train import Race, write, EPOCHS, BATCH, EVAL
from dpti_replay import check, dump, snapshot, LABELS
from launch_directional_joint import publish_run
from scales_joint_replay import SEEDS, PAIRS, VIEWS, PEAKS, EPS, frozen
from scales_joint_support import COLUMNS, SUPPORT, structure, validate_flags
import run_evidence_scales as parent
from run_directional_replication import INPUT_BINDING, progress
from xgnid.scales_joint import ARMS, DEPTH, ScaleOrdered

LOCK = "0c74ffc5f0887aa8759d20ef91a33171a9ec8324"
SOURCE = "18e009548b892c25974b6ce9fab2aef31e2dce64"
PRIOR_LOCK = "22cec82a5da7a36176ad07693b26b120a303a747"
FIRST = "82f8377be90f130f744930b315de3d95905e8e44"
FINAL = "f7c2254526355017cee8d331fc24319ee4ccaf91"
SEAL = "da05eb9b71c82e6f355be90d16d0d5ad61e3a5f65008d66fa5d8315f54c78070"
OUT = "scales_joint_v1"
RECEIPT = "publication/github_audit.json"


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=SOURCE, prior_protocol=PRIOR_LOCK,
                prior_results=FINAL, prior_snapshot=FIRST, prior_receipt_sha256=SEAL,
                split=SPLIT, manifest=MANIFEST, inputs_sha256=INPUT_BINDING,
                validation_index_sha256=INDEX, partitions=["train", "val"], class_order=LABELS,
                arms=ARMS, depths=DEPTH, added_parameters=0, ramp_epochs=1, seeds=list(SEEDS), epochs=EPOCHS, batch=BATCH,
                eval_batch=EVAL, loss="mean NLL", optimizer="Adam", lr=.001, betas=[.9, .999],
                weight_decay=0, eps=1e-8, train_bn=True, from_scratch=True,
                selection="max validation macro-F1 epochs 1..150, earliest tie",
                pairs=[a+"-"+b for a, b in PAIRS], primary="S2", tail=30, bootstrap=2000, group_seed=42,
                support_columns=list(COLUMNS), peak_columns=list(PEAKS), threshold=EPS, replay_views={k: list(v) for k, v in VIEWS.items()},
                test_reads=0, automatic_followup=False)


def upstream(repo):
    names = ["config.json", "audit.json"]
    folder = parent.OUT
    a = snapshot(repo, "origin", FIRST, folder, names)
    b = snapshot(repo, "origin", FINAL, folder, names+[RECEIPT])
    raw = b.data(RECEIPT)
    check(sha(raw) == SEAL, "Stage 25 receipt digest")
    seal = json.loads(raw)
    check(seal["passed"] and seal["result_commit"] == FIRST and seal["recomputed_from_evidence"]
          and seal["synthetic_repeated"] and set(seal["sha256"]) == set(parent.report.RESULT), "Stage 25 receipt binding")
    data = {k: a.data(k) for k in names}
    check(all(b.data(k) == v and sha(v) == seal["sha256"][k] for k, v in data.items()),
          "Stage 25 archived bytes changed")
    cfg, audit = (json.loads(data[k]) for k in names)
    check(audit["passed"] and audit["sha256"] == {k: v for k, v in seal["sha256"].items()
                                                   if k != "audit.json"}
          and all(cfg[k]==v for k,v in parent.protocol(SOURCE).items())
          and audit["interpretation"] == {f:["pointwise_only","structural_clue_only","structural_clue_only"]
                                          for f in "ABC"}
          and cfg["rows"] == audit["train_rows"] == seal["train_rows"] == 107621
          and cfg["manifest"] == MANIFEST and cfg["split"] == SPLIT
          and all(x["source_commit"] == SOURCE and x["protocol"] == PRIOR_LOCK
                  and x["updates"] == x["validation_reads"] == x["test_reads"] == 0
                  for x in (cfg, audit, seal)), "Stage 25 computation audit")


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
    check(tuple(counts[k] for k in SUPPORT[:3]) == (60222,54312,42478),
          "Training support differs from stage 25")


class ScaleRace(Race):
    """Derive the fixed first-epoch ramp solely from complete paired updates."""
    def validate(self, epoch):
        for net in self.nets.values():
            net.strength = float(epoch>0)
        super().validate(epoch)

    def step(self, k, args, y):
        self.nets[k].strength = min(1.,self.updates/self.batches)
        super().step(k,args,y)


def paired_runs(work, cfg, train, val, conditions, plan, fresh_validation, device, stop, mark):
    files = {"config.json": dump(cfg), report.FLAGS: gzip.compress(plan.table.tobytes(), mtime=0)}
    common, message = set(), set()
    for seed in SEEDS:
        stop()
        mark(f"paired_seed_{seed}")
        race = ScaleRace(work/f"seed{seed}", dict(cfg, seed=seed), train, val, device, stop,
                    cfg["epochs"], cfg["batch"], seed_value=seed, arms=ARMS, model_factory=ScaleOrdered)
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
        blob = frozen(race, fresh, replay, plan)
        rows, bundle = report.seed_files(race, replay, conditions, blob)
        check(files.setdefault(report.ROWS, rows) == rows, "Cohort changed across seeds")
        files.update(bundle)
        del race, fresh
        stop()
    mark("paired_recount")
    return report.rebuild(files, cfg)


def compute(repo, work, rev, stop, mark):
    mark("stage25_readback")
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
    plan, va = structure(val, stop, validation=True)
    metadata = work/"preparation.json"
    if not metadata.exists():
        write(metadata, dict(seconds=time.perf_counter()-start))
    cfg = dict(protocol(rev), inputs=source.binding, environment=environment,
               preparation_seconds=json.loads(metadata.read_bytes())["seconds"],
               support=dict(train=tr, val=va))
    verify_config(cfg, rev)
    validate_flags(cfg, np.asarray(conditions), plan.table)
    print("Locked comparison", cfg, flush=True)

    def fresh_validation():
        clean = Inputs(repo)
        check(clean.binding == source.binding, "Manifest drift")
        fresh = load_packed(clean, "val", stop)
        check(fresh.conditions(train) == conditions, "Fresh validation order drift")
        new_plan, desc = structure(fresh, stop, validation=True)
        check(desc == va and all(np.array_equal(a,b) for a,b in zip(new_plan,plan)), "Structural support drift")
        return fresh

    return paired_runs(work, cfg, train, val, conditions, plan, fresh_validation, device, stop, mark)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    check(report.rebuild(files, cfg) == files, "Anonymous recount mismatch")


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Full calculation revision required")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, prior_results=FINAL,
                     result_commit=first, seeds=list(SEEDS), arms=list(ARMS), test_reads=0,
                     verified_endpoints=report.ENDPOINTS, frozen_endpoints=len(VIEWS)*2*len(SEEDS), updates_per_arm=31650,
                     recomputed_from_evidence=True, repeated_training=False,
                     sha256={k: sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 26 run detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Stage 26 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
