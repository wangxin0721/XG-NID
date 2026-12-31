"""Manual seed42 experiment. No other initialization or test partition."""
import gzip
import json
import os
from pathlib import Path
import re
import sys

from filelock import FileLock, Timeout

import add_pair_report as report
from add_pair_replay import PARTS, VIEWS, compare
from add_pair_stats import PAIRS, REQUIRED, SEED
from directional_joint_report import sha
from dpti_replay import check, dump, snapshot
from launch_directional_joint import publish_run
from row_replication_replay import export
from row_replication_report import collect
import run_pair_confirmation as previous
from run_row_replication import RowRace, prepare_joint, verify_setup
from xgnid.add_pair import ARMS, CANDIDATE, PAIR_WEIGHT, build_model
from xgnid.paired_fusion import EXTRA

LOCK = "73d2d957a6a6096096485b52b1b5fbd7073d12c6"
DESIGN = "4721a76fa7aa23f256ce7d8e8f97a5bf7e851aac"
SOURCE = "b92f6899f5b74fa57e9917a46e7850c4805bde5b"
FIRST = "24cb4ad146cfe165c837fa624fdff85aea110316"
FINAL = "e4bac305d580f3dd7f3f94db10fd28c124ee9eec"
SEAL = "56083ce059b8bc74fd4dbb3676d193894c8db99abcf9ef1f1d6b2e9ec7e52b7f"
OUT = "add_pair_s42_v1"
RECEIPT = previous.RECEIPT
UPDATES = previous.UPDATES


def protocol(rev):
    return dict(previous.protocol(rev), protocol=LOCK, design_commit=DESIGN, prior_source=SOURCE,
                prior_protocol=previous.LOCK, prior_snapshot=FIRST, prior_results=FINAL,
                prior_receipt_sha256=SEAL, arms=ARMS, seed=SEED, seeds=[SEED],
                added_parameters={k: 0 if k == "M2" else EXTRA for k in ARMS},
                expected_adam_parameters=report.ADAM, pair_weight=PAIR_WEIGHT,
                primary="AddPair-Add@150", capacity_control="AddPair-Add@150",
                required_comparisons=[a + "-" + b for a, b in PAIRS if a == CANDIDATE],
                pairs=[a + "-" + b for a, b in PAIRS], required_views=list(REQUIRED),
                replay_views={k: list(v) for k, v in VIEWS.items()})


def verify_prior(old, new, seal):
    check(sha(seal) == SEAL and old == new and set(old) == {"config.json", "audit.json"},
          "Prior Pair snapshot changed")
    cfg, audit, receipt = (json.loads(v) for v in (old["config.json"], old["audit.json"], seal))
    previous.verify_config(cfg, SOURCE)
    hashes = receipt["sha256"]
    check(receipt["result_commit"] == FIRST and receipt["recomputed_from_evidence"]
          and receipt["total_updates"] == 284850 and not receipt["repeated_training"]
          and audit["paired_order"] and audit["frozen_replay"]
          and set(hashes) == set(previous.report.RESULT) and len(hashes) == 78
          and all(sha(data) == hashes[k] for k, data in old.items())
          and audit["sha256"] == {k: v for k, v in hashes.items() if k != "audit.json"}
          and all(cfg["support"][k]["sha256"] == digest for k, digest in previous.SUPPORT.items())
          and all(x["passed"] and x["test_reads"] == 0 and x["source_commit"] == SOURCE
                  and x["protocol"] == previous.LOCK and x["prior_results"] == previous.FINAL
                  and x["seeds"] == [45, 46, 47] and x["arms"] == ["M2", "Add", "Pair"]
                  and x["updates_per_seed_arm"] == 31650 and x["verified_endpoints"] == 18
                  for x in (receipt, audit)), "Prior Pair audit or receipt mismatch")


def upstream(repo):
    names = ["config.json", "audit.json"]
    old = snapshot(repo, "origin", FIRST, previous.OUT, names)
    new = snapshot(repo, "origin", FINAL, previous.OUT, names + [RECEIPT])
    verify_prior({k: old.data(k) for k in names}, {k: new.data(k) for k in names}, new.data(RECEIPT))


def verify_config(cfg, rev):
    verify_setup(cfg, protocol(rev))
    check(list(cfg["arms"]) == ["M2", "Add", "Pair", "AddPair"]
          and cfg["seed"] == 42 and cfg["seeds"] == [42] and cfg["epochs"] == 150
          and cfg["batch"] == 512 and cfg["eval_batch"] == 256 and cfg["pair_weight"] == .5
          and cfg["partitions"] == ["train", "val"] and cfg["test_reads"] == 0
          and all(cfg["support"][k]["sha256"] == v for k, v in previous.SUPPORT.items()),
          "AddPair cohort or budget drift")


def race_for(work, cfg, train, val, device, stop):
    check(cfg["seed"] == SEED and cfg["seeds"] == [SEED] and list(cfg["arms"]) == list(ARMS),
          "Unregistered AddPair seed or arm")
    race = RowRace(work / "seed42", cfg, train, val, device, stop,
                   cfg["epochs"], cfg["batch"], seed_value=SEED, arms=ARMS, model_factory=build_model)
    report.verify_init(race.seed_value, race.init)
    return race


def paired_runs(work, cfg, train, val, conditions, plan, fresh_validation, device, stop, mark):
    mark("paired_seed42")
    race = race_for(work, cfg, train, val, device, stop)
    race.fit()
    stop()
    # State membership excludes unused destinations in the last GNN layer
    # and all bypassed M2 fusion tensors. It does not assert dense gradients.
    active = {}
    for k, net in race.nets.items():
        state = race.opts[k].state
        count = sum(p.numel() for p in net.parameters() if p in state)
        extra = sum(p.numel() for p in net.fusion.residual.parameters() if p in state)
        active[k] = dict(total=count, residual=extra)
    check(active == report.ADAM, "Adam parameter count drift")
    mark("native_replay")
    fresh = fresh_validation()
    refs = race.replay(fresh)
    stop()
    mark("frozen_interventions")
    bundle = export(race, fresh, refs, plan.table, parts=PARTS, view_names=VIEWS, compare_fn=compare)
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
    mark("verify_pair_confirmation_receipt")
    upstream(repo)
    inputs = prepare_joint(repo, work, rev, stop, mark, protocol, verify_config)
    return paired_runs(work, *inputs, stop, mark)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    check(report.rebuild(files, cfg) == files, "Anonymous AddPair recount mismatch")
    summary = json.loads(files["summary.json"])
    strata = summary["replay"][CANDIDATE]["strata"]
    check(summary["total_updates"] == 126600 and strata["matched"]["n"] == 5585
          and strata["unique"]["n"] == 3457 and strata["twenty"]["n"] == 2597
          and strata["other"]["n"] == 2619 and summary["matched_comparisons"]["web_matched"]["n"] == 324,
          "AddPair budget or donor support drift")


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
        print("AddPair seed42 already running. Duplicate skipped.", flush=True)
        return
    try:
        print("AddPair seed42 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
