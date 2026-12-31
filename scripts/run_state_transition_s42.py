"""Manual seed42 experiment. No other initialization or test partition."""
import gzip
import json
import os
from pathlib import Path
import re
import sys

from filelock import FileLock, Timeout

import directional_joint_report as joint
import state_transition_report as report
from directional_joint_report import sha
from dpti_replay import check, dump
from launch_directional_joint import publish_run
from run_pair_confirmation import SUPPORT
from run_row_replication import RECEIPT, UPDATES, prepare_joint, verify_setup, protocol as common_protocol
from state_transition_replay import (ARMS, ADDED, ADAM, INITIAL, SEED, VIEWS, StateRace, build_model,
                                     export, participation)

LOCK = "c396041fad44b409b31a13ab932b48809d2e548b"
BASE = "4f0d09c0cd6d08c8ed846aef2ca734c87ebf2f3e"
FINAL = "4e25186bde9f309b0e6dd9b02df9fa586be06754"
OUT = "state_transition_s42_v1"


def protocol(rev):
    # Inherit only the paired training, input and support definitions. No prior weights.
    cfg = common_protocol(rev)
    for field in ("prior_source", "prior_protocol", "prior_snapshot", "prior_receipt_sha256", "norm_columns"):
        del cfg[field]
    return dict(cfg, protocol=LOCK, implementation_base=BASE, prior_results=FINAL,
                arms=ARMS, seed=SEED, seeds=[SEED], added_parameters=ADDED, expected_initial=INITIAL,
                expected_adam_parameters=ADAM, expected_support_sha256=SUPPORT,
                primary="B4 vs B0,B2,B3 at 150 and tail", pairs=["B4-"+k for k in report.CONTROLS],
                required_comparisons=["B4-"+k for k in report.CORE], replay_views=list(VIEWS),
                condition_checks=["identity@edges", "B5@matched", "cycle@multi"],
                local_checks=["B4-B6@multi", "global@multi"])


def verify_config(cfg, rev):
    verify_setup(cfg, protocol(rev))
    check(list(cfg["arms"].items()) == list(ARMS.items()) and len(ARMS) == 6
          and cfg["seed"] == 42 and cfg["seeds"] == [42] and cfg["epochs"] == 150
          and cfg["batch"] == 512 and cfg["eval_batch"] == 256 and cfg["tail"] == 30
          and cfg["partitions"] == ["train", "val"] and cfg["test_reads"] == 0
          and all(cfg["support"][k]["sha256"] == v for k, v in SUPPORT.items()),
          "State S42 cohort or budget drift")


def race_for(work, cfg, train, val, device, stop):
    check(cfg["seed"] == SEED and cfg["seeds"] == [SEED] and list(cfg["arms"].items()) == list(ARMS.items()),
          "Unregistered seed or arm")
    race = StateRace(work / "seed42", cfg, train, val, device, stop,
                     cfg["epochs"], cfg["batch"], seed_value=SEED, arms=ARMS, model_factory=build_model)
    check(race.init == INITIAL, "State initialization drift")
    return race


def paired_runs(work, cfg, train, val, conditions, plan, fresh_validation, device, stop, mark):
    mark("paired_seed42")
    race = race_for(work, cfg, train, val, device, stop)
    race.fit()
    stop()
    active = {k: participation(net, race.opts[k]) for k, net in race.nets.items()}
    check(active == ADAM, "Adam parameter count drift")
    mark("native_replay")
    fresh = fresh_validation()
    refs = race.replay(fresh)
    stop()
    mark("frozen_angle_interventions")
    replay = export(race, fresh, refs, plan.table)
    files = joint.evidence(race, refs, conditions, cfg["preparation_seconds"], traces=report.TRACES)
    files.update(replay)
    files[report.FLAGS] = gzip.compress(plan.table.astype("<i4").tobytes(), mtime=0)
    checks = json.loads(files["checks.json"])
    checks.update(adam_parameters=active, replay_hashes={k: sha(v) for k, v in replay.items()})
    files["checks.json"] = dump(checks)
    stop()
    mark("anonymous_recount")
    return report.rebuild(files, cfg)


def compute(repo, work, rev, stop, mark):
    inputs = prepare_joint(repo, work, rev, stop, mark, protocol, verify_config)
    return paired_runs(work, *inputs, stop, mark)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    check(report.rebuild(files, cfg) == files, "State S42 recount mismatch")
    summary = json.loads(files["summary.json"])
    check(summary["total_updates"] == 189900 and summary["updates_per_seed_arm"] == UPDATES == 31650
          and summary["endpoints"]["last"]["strata"]["all"]["n"] == 13446,
          "State S42 budget or support drift")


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
          and record["verified_endpoints"] == 2*len(ARMS)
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
        print("State transition seed42 already running. Duplicate skipped.", flush=True)
        return
    try:
        print("State transition seed42 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
