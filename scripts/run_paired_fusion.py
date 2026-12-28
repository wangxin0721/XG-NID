"""User-launched, single-seed formal comparison of Flow/Packet fusion."""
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

import paired_fusion_report as report
from directional_cf_inputs import INDEX
from directional_joint_data import Inputs, load_packed, MANIFEST, SPLIT
from directional_joint_report import sha
from directional_joint_train import Race, write, BATCH, EVAL, digest
from directional_replication_report import BASE42
from dpti_replay import check, dump, LABELS
from launch_directional_joint import publish_run
from paired_fusion_replay import TAGS, VIEWS, PAIRS, STATS, EPS, frozen
from run_directional_replication import INPUT_BINDING
from scales_joint_support import COLUMNS, SUPPORT, structure, validate_flags
from xgnid.paired_fusion import ARMS, EXTRA, PairedOrdered

LOCK = "440ae29c0704112ee1569793b10e87925432eb3f"
SOURCE = "ffd202b94e018f389e64dfdf8fd4718d95e902b6"
OUT = "paired_fusion_v1"
RECEIPT = "publication/github_audit.json"
EPOCHS = 40
UPDATES = EPOCHS*math.ceil(107621/BATCH)


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=SOURCE,
                split=SPLIT, manifest=MANIFEST, inputs_sha256=INPUT_BINDING,
                validation_index_sha256=INDEX, partitions=["train", "val"], class_order=LABELS,
                arms=ARMS, added_parameters={k:0 if k == "M2" else EXTRA for k in ARMS},
                seed=42, epochs=EPOCHS, batch=BATCH, eval_batch=EVAL, loss="mean NLL",
                optimizer="Adam", lr=.001, betas=[.9, .999], weight_decay=0, eps=1.e-8,
                train_bn=True, from_scratch=True, primary="Pair-Row@last",
                selection="fixed last, secondary max validation Macro-F1 1..40 earliest tie",
                pairs=[a+"-"+b for a, b in PAIRS], tail=10, bootstrap=2000, group_seed=42,
                support_columns=list(COLUMNS), statistics=list(STATS), threshold=EPS,
                replay_views={k:list(v) for k, v in VIEWS.items()},
                test_reads=0, automatic_followup=False)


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


class FusionRace(Race):
    """Record actual updates, including zero-init delay and inactive M2 storage."""
    def step(self, k, args, y):
        super().step(k, args, y)
        if self.updates < 3:
            module = self.nets[k].fusion.residual
            with torch.no_grad():
                count = [int(x.count_nonzero()) for x in (module.write, *(module.scale-1), *module.offset)]
            self.s["probes"][k][-1]["fusion_update"] = count
            check(all((p in self.opts[k].state) == (k != "M2") for p in module.parameters()),
                  "Wrong Adam participation")
            if self.updates == 2 and k == list(ARMS)[-1]:
                report.check_updates(self.s["probes"])


def paired_runs(work, cfg, train, val, conditions, plan, fresh_validation, device, stop, mark):
    mark("paired_seed42")
    race = FusionRace(work, cfg, train, val, device, stop, cfg["epochs"], cfg["batch"],
                      seed_value=cfg["seed"], arms=ARMS, model_factory=PairedOrdered)
    report.check_init(race.init)
    # The restored model may have learned already. Verify an untouched reference.
    ref = PairedOrdered("M2", cfg["seed"])
    base = {k:v for k, v in ref.state_dict().items() if not k.startswith(("fusion.residual.", "message."))}
    check((digest(base), digest(ref.message.state_dict())) == BASE42, "Original M2 changed")
    race.fit()
    stop()
    mark("raw_checkpoint_replay")
    fresh = fresh_validation()
    replay = race.replay(fresh)
    stop()
    mark("paired_interventions")
    bundle = frozen(race, fresh, replay, plan.table)
    stop()
    mark("anonymous_recount")
    return report.rebuild(report.export(race, replay, conditions, plan.table, bundle), cfg)


def compute(repo, work, rev, stop, mark):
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


def progress(work):
    try:
        state = json.loads((work/"checkpoint.json").read_bytes())
        return {k:int(state[k]) for k in ("epoch", "cursor", "updates")}
    except (KeyError, TypeError, OSError, ValueError):
        return None


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Full calculation revision required")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, result_commit=first,
                     seed=42, arms=list(ARMS), test_reads=0, verified_endpoints=len(ARMS)*len(TAGS),
                     frozen_endpoints=len(VIEWS)*len(TAGS), updates_per_arm=UPDATES,
                     recomputed_from_evidence=True, repeated_training=False,
                     sha256={k:sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing fusion run detected. Duplicate skipped.", flush=True)
        return
    try:
        print("D32 paired fusion PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
