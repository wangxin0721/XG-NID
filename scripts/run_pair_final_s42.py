"""Manual seed42 experiment. No other initialization or test partition."""
import gzip
import json
import os
from pathlib import Path
import re
import sys

from filelock import FileLock, Timeout

import pair_final_report as report
from pair_final_design import (ARMS, CORE, PAIRS, INTERACTION, SEED, FinalRace, build_model,
                               participation, verify_init)
from pair_final_replay import PARTS, VIEWS, SWITCHES, switch_replay
from row_replication_stats import USAGE
from directional_joint_report import sha
from dpti_replay import check, dump, snapshot
from launch_directional_joint import publish_run
from row_replication_replay import export
from row_replication_report import collect
import run_add_pair_s42 as previous
from run_pair_confirmation import SUPPORT
from run_row_replication import prepare_joint, verify_setup, protocol as common_protocol

LOCK = "457e217990ad9016aa78216a5e235b681f31e378"
BASE = "30224bbbebe87e81955c68b7c9aa5fbe16021599"
SOURCE = "cd7b71f72fd3f8471d53b3bc0900db65cb61c1a9"
FIRST = "3af49dd17cd41f7acf7da5475bc4a68c11cc892e"
FINAL = "4e25186bde9f309b0e6dd9b02df9fa586be06754"
SEAL = "bf9869605e6701de095fed1a8613092d8d9bcbe9e01725c410b2a4c164f61af7"
OUT = "pair_final_s42_v1"
RECEIPT = previous.RECEIPT
UPDATES = previous.UPDATES


def protocol(rev):
    return dict(common_protocol(rev), protocol=LOCK, implementation_base=BASE, prior_source=SOURCE,
                prior_protocol=previous.LOCK, prior_snapshot=FIRST, prior_results=FINAL,
                prior_receipt_sha256=SEAL, arms=ARMS, seed=SEED, seeds=[SEED],
                added_parameters={k: v["residual"] for k, v in report.ADAM.items()},
                expected_adam_parameters=report.ADAM, expected_support_sha256=SUPPORT,
                primary="Pair-M2@150", capacity_control="Pair-Add@150", interaction=INTERACTION,
                required_comparisons=["Pair-"+k for k in CORE], pairs=[a+"-"+b for a, b in PAIRS],
                required_views=list(USAGE), fixed_switches=list(SWITCHES),
                replay_views={k: list(v) for k, v in VIEWS.items()})


def verify_prior(old, new, seal):
    check(sha(seal) == SEAL and old == new and set(old) == {"config.json", "audit.json"},
          "Prior AddPair snapshot changed")
    cfg, audit, receipt = (json.loads(v) for v in (old["config.json"], old["audit.json"], seal))
    previous.verify_config(cfg, SOURCE)
    hashes = receipt["sha256"]
    check(receipt["result_commit"] == FIRST and receipt["recomputed_from_evidence"]
          and receipt["total_updates"] == 126600 and not receipt["repeated_training"]
          and audit["paired_order"] and audit["frozen_replay"]
          and set(hashes) == set(previous.report.RESULT) and len(hashes) == 47
          and all(sha(data) == hashes[k] for k, data in old.items())
          and audit["sha256"] == {k: v for k, v in hashes.items() if k != "audit.json"}
          and all(cfg["support"][k]["sha256"] == digest for k, digest in SUPPORT.items())
          and all(x["passed"] and x["test_reads"] == 0 and x["source_commit"] == SOURCE
                  and x["protocol"] == previous.LOCK and x["prior_results"] == previous.FINAL
                  and x["seeds"] == [42] and x["arms"] == ["M2", "Add", "Pair", "AddPair"]
                  and x["updates_per_seed_arm"] == 31650 and x["verified_endpoints"] == 8
                  for x in (receipt, audit)), "Prior AddPair audit or receipt mismatch")


def upstream(repo):
    names = ["config.json", "audit.json"]
    old = snapshot(repo, "origin", FIRST, previous.OUT, names)
    new = snapshot(repo, "origin", FINAL, previous.OUT, names + [RECEIPT])
    verify_prior({k: old.data(k) for k in names}, {k: new.data(k) for k in names}, new.data(RECEIPT))


def verify_config(cfg, rev):
    verify_setup(cfg, protocol(rev))
    check(list(cfg["arms"].items()) == list(ARMS.items()) and len(ARMS) == 12 and len(PAIRS) == 21
          and cfg["seed"] == 42 and cfg["seeds"] == [42] and cfg["epochs"] == 150
          and cfg["batch"] == 512 and cfg["eval_batch"] == 256 and cfg["primary"] == "Pair-M2@150"
          and cfg["partitions"] == ["train", "val"] and cfg["test_reads"] == 0
          and all(cfg["support"][k]["sha256"] == v for k, v in SUPPORT.items()),
          "Final S42 cohort or budget drift")


def race_for(work, cfg, train, val, device, stop):
    check(cfg["seed"] == SEED and cfg["seeds"] == [SEED] and list(cfg["arms"].items()) == list(ARMS.items()),
          "Unregistered final seed or arm")
    race = FinalRace(work / "seed42", cfg, train, val, device, stop,
                     cfg["epochs"], cfg["batch"], seed_value=SEED, arms=ARMS, model_factory=build_model)
    verify_init(race.init)
    return race


def paired_runs(work, cfg, train, val, conditions, plan, fresh_validation, device, stop, mark):
    mark("paired_seed42")
    race = race_for(work, cfg, train, val, device, stop)
    race.fit()
    stop()
    # State membership excludes unused destinations in the last GNN layer
    # and all bypassed M2 fusion tensors. It does not assert dense gradients.
    active = {k: participation(net, race.opts[k]) for k, net in race.nets.items()}
    check(active == report.ADAM, "Adam parameter count drift")
    mark("native_replay")
    fresh = fresh_validation()
    refs = race.replay(fresh)
    stop()
    mark("frozen_interventions")
    bundle = export(race, fresh, refs, plan.table, parts=PARTS, view_names=VIEWS)
    mark("pair_fixed_switches")
    bundle.update(switch_replay(race, fresh, refs))
    files = {"config.json": dump(cfg),
             report.FLAGS: gzip.compress(plan.table.astype("<i4").tobytes(), mtime=0)}
    collect(files, race, refs, conditions, bundle, traces=report.TRACES, members=report.MEMBERS)
    checks = json.loads(files["seed42/checks.json"])
    checks["adam_parameters"] = active
    files["seed42/checks.json"] = dump(checks)
    stop()
    mark("anonymous_recount")
    return report.rebuild(files, cfg)


def compute(repo, work, rev, stop, mark):
    mark("verify_add_pair_receipt")
    upstream(repo)
    inputs = prepare_joint(repo, work, rev, stop, mark, protocol, verify_config)
    return paired_runs(work, *inputs, stop, mark)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    check(report.rebuild(files, cfg) == files, "Anonymous final S42 recount mismatch")
    summary = json.loads(files["summary.json"])
    strata = summary["pair_replay"]["strata"]
    check(summary["total_updates"] == 379800 and summary["updates_per_seed_arm"] == 31650
          and strata["matched"]["n"] == 5585 and strata["unique"]["n"] == 3457
          and strata["twenty"]["n"] == 2597 and strata["other"]["n"] == 2619,
          "Final Pair budget or donor support drift")


def progress(work):
    try:
        info = json.loads((work / "seed42" / "checkpoint.json").read_bytes())
        return {"42": {k: int(info[k]) for k in ("epoch", "cursor", "updates")}}
    except (KeyError, ValueError, TypeError, OSError):
        return {"42": None}


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first) and set(files) == set(report.RESULT),
          "Unpinned calculation commit or incomplete artifact set")
    record = json.loads(files["audit.json"])
    hashes = {k: sha(files[k]) for k in report.RESULT}
    check(record["passed"] and record["source_commit"] == rev and record["protocol"] == LOCK
          and record["prior_results"] == FINAL and record["test_reads"] == 0
          and record["verified_endpoints"] == len(PARTS)
          and record["seeds"] == [SEED] and record["arms"] == list(ARMS)
          and record["total_updates"] == record["updates_per_seed_arm"]*len(ARMS)
          and record["sha256"] == {k: v for k, v in hashes.items() if k != "audit.json"},
          "Computation audit differs from the files being sealed")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, prior_results=FINAL, result_commit=first,
                     seeds=[SEED], arms=list(ARMS), test_reads=0, verified_endpoints=record["verified_endpoints"],
                     updates_per_seed_arm=record["updates_per_seed_arm"], total_updates=record["total_updates"],
                     recomputed_from_evidence=True, repeated_training=False,
                     sha256=hashes))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Pair final seed42 already running. Duplicate skipped.", flush=True)
        return
    try:
        print("Pair final seed42 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
