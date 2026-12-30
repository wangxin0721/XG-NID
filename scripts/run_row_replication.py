"""User-launched Row training. Four existing arms, three seeds, no test graphs."""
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

import row_replication_report as report
from directional_cf_inputs import INDEX
from directional_joint_data import Inputs, load_packed, MANIFEST, SPLIT
from directional_joint_report import sha
from directional_joint_train import Race, write, BATCH, EVAL, EPOCHS
from dpti_replay import check, dump, LABELS, snapshot
from launch_directional_joint import publish_run
from row_replication_replay import ARMS, SEEDS, PAIRS, TAGS, VIEWS, NORM, export
from run_directional_replication import INPUT_BINDING
import run_fusion_replay as previous
from scales_joint_support import COLUMNS, SUPPORT, structure, validate_flags
from xgnid.paired_fusion import EXTRA, PairedOrdered

LOCK = "2204a5b80fe81ef3193d5f1caca612cab0454c59"
SOURCE = "b8c0a1a03b49cba391ec79e02c98e1efd92003f9"
FIRST = "7cc2ea97b53617a161a6b1a2b648d67b55fb5e46"
FINAL = "d1bbcc4937ba9da110a3765e177a466d945d41c3"
SEAL = "ddf79cc6e3c5caefb2f889eb67e14478aec80852cf098c03ec3c34ef1a58dafb"
OUT = "row_replication_v1"
RECEIPT = "publication/github_audit.json"
UPDATES = EPOCHS*math.ceil(107621/BATCH)


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=SOURCE, prior_protocol=previous.LOCK,
                prior_snapshot=FIRST, prior_results=FINAL, prior_receipt_sha256=SEAL,
                split=SPLIT, manifest=MANIFEST, inputs_sha256=INPUT_BINDING,
                validation_index_sha256=INDEX, partitions=["train","val"], class_order=LABELS,
                arms=ARMS, added_parameters={k:0 if k=="M2" else EXTRA for k in ARMS},
                seeds=list(SEEDS), epochs=EPOCHS, batch=BATCH, eval_batch=EVAL, loss="mean NLL",
                optimizer="Adam", lr=.001, betas=[.9,.999], weight_decay=0, eps=1.e-8, foreach=False,
                train_bn=True, from_scratch=True, primary="Row-Add@150",
                selection="fixed 150, secondary max validation Macro-F1 1..150 earliest tie",
                pairs=[a+"-"+b for a,b in PAIRS], tail=30, bootstrap=2000, group_seed=42,
                support_columns=list(COLUMNS), norm_columns=list(NORM), threshold=1.e-6,
                replay_views={k:list(v) for k,v in VIEWS.items()},
                test_reads=0, automatic_followup=False)


def verify_prior(old, new, seal):
    check(sha(seal)==SEAL and old==new and set(old)=={"config.json","audit.json"}, "Prior snapshot drift")
    cfg, audit, receipt = (json.loads(s) for s in (old["config.json"],old["audit.json"],seal))
    hashes = receipt["sha256"]
    check(cfg==previous.protocol(SOURCE) and receipt["result_commit"]==FIRST
          and receipt["recomputed_from_evidence"] and audit["native_verified"]
          and set(hashes)==set(previous.report.RESULT)
          and all(sha(v)==hashes[k] for k,v in old.items())
          and audit["sha256"]=={k:v for k,v in hashes.items() if k!="audit.json"}
          and all(x["passed"] and x["source_commit"]==SOURCE and x["protocol"]==previous.LOCK
                  and x["test_reads"]==x["model_updates"]==x["train_graph_reads"]==0
                  and x["checkpoints"]==4 and x["validation"]==13446 for x in (receipt,audit)),
          "Prior frozen replay receipt or computation audit mismatch")


def upstream(repo):
    names = ["config.json","audit.json"]
    first = snapshot(repo,"origin",FIRST,previous.OUT,names)
    final = snapshot(repo,"origin",FINAL,previous.OUT,names+[RECEIPT])
    verify_prior({k:first.data(k) for k in names},{k:final.data(k) for k in names},final.data(RECEIPT))


def verify_config(cfg, rev):
    verify_setup(cfg, protocol(rev))


def verify_setup(cfg, lock):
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


class RowRace(Race):
    """Preserve the original joint optimizer, verify all four paths independently."""
    def step(self, k, args, y):
        super().step(k,args,y)
        if self.updates < 3:
            module = self.nets[k].fusion.residual
            with torch.no_grad():
                counts = [int(x.count_nonzero()) for x in (module.write, *(module.scale-1), *module.offset)]
            self.s["probes"][k][-1]["fusion_update"] = counts
            check(all((p in self.opts[k].state)==(k!="M2") for p in module.parameters()),
                  "Wrong Adam participation")
            if self.updates==2:
                report.verify_updates(k,self.s["probes"][k])


def race_for(work, cfg, train, val, device, stop, seed):
    check(seed in SEEDS, "Unexpected seed")
    race = RowRace(work/f"seed{seed}", dict(cfg,seed=seed), train, val, device, stop,
                   cfg["epochs"], cfg["batch"], seed_value=seed, arms=ARMS, model_factory=PairedOrdered)
    report.verify_init(seed,race.init)
    return race


def paired_runs(work, cfg, train, val, conditions, plan, fresh_validation, device, stop, mark):
    files = {"config.json":dump(cfg), report.FLAGS:gzip.compress(plan.table.astype("<i4").tobytes(),mtime=0)}
    for seed in SEEDS:
        stop()
        mark(f"paired_seed_{seed}")
        race = race_for(work,cfg,train,val,device,stop,seed)
        race.fit()
        stop()
        mark(f"native_replay_{seed}")
        fresh = fresh_validation()
        replay = race.replay(fresh)
        stop()
        mark(f"frozen_replay_{seed}")
        bundle = export(race,fresh,replay,plan.table)
        report.collect(files,race,replay,conditions,bundle)
        del race, fresh, replay, bundle
    stop()
    mark("recount_validation")
    return report.rebuild(files,cfg)


def compute(repo, work, rev, stop, mark):
    mark("verify_frozen_replay_receipt")
    upstream(repo)
    inputs = prepare_joint(repo, work, rev, stop, mark, protocol, verify_config)
    return paired_runs(work, *inputs, stop, mark)


def prepare_joint(repo, work, rev, stop, mark, make_protocol, verify):
    """Bind a caller's fixed protocol to the same training and validation graphs."""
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
    cfg = dict(make_protocol(rev), inputs=source.binding, environment=environment,
               preparation_seconds=json.loads(metadata.read_bytes())["seconds"],
               support=dict(train=tr, val=va))
    verify(cfg, rev)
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

    return cfg, train, val, conditions, plan, fresh_validation, device


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    check(report.rebuild(files, cfg) == files, "Anonymous recount mismatch")


def progress(work):
    status = {}
    for seed in SEEDS:
        try:
            c = json.loads((work/f"seed{seed}"/"checkpoint.json").read_bytes())
            status[str(seed)] = {k:int(c[k]) for k in ("epoch","cursor","updates")}
        except (KeyError,ValueError,TypeError,OSError):
            status[str(seed)] = None
    return status


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}",first), "Full calculation revision required")
    return dump(dict(passed=True,source_commit=rev,protocol=LOCK,prior_results=FINAL,result_commit=first,
                     seeds=list(SEEDS),arms=list(ARMS),test_reads=0,
                     verified_endpoints=len(ARMS)*len(TAGS)*len(SEEDS), updates_per_seed_arm=UPDATES,
                     total_updates=UPDATES*len(SEEDS)*len(ARMS),
                     recomputed_from_evidence=True,repeated_training=False,
                     sha256={k:sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing Row replication detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Row replication PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
