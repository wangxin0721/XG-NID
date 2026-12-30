"""Manual launch only. Pair confirmation on three new initializations, train and validation only."""
import gzip
import json
import os
from pathlib import Path
import re
import sys

from filelock import FileLock, Timeout

from directional_joint_report import sha
from dpti_replay import check, dump, snapshot
from launch_directional_joint import publish_run
import pair_confirmation_report as report
from pair_confirmation_stats import ARMS, SEEDS, PAIRS, VIEWS, PARTS
from row_replication_replay import export
from row_replication_report import collect
import run_row_replication as previous
from xgnid.paired_fusion import EXTRA, PairedOrdered

LOCK = "c5140067ab8cb21224d25277601b465888312959"
SOURCE = "8559fc72a6438735f3dbc481731bfa771e27b969"
FIRST = "be90903bc5e6f6358012c7f1c61f4363805d5512"
FINAL = "126c7804c7453227da63ba251b48845f4862ea93"
SEAL = "0b5ba98fc888e3d4b36bb16195b446dc460da5468549463e2a1d9e212bb3aabc"
SUPPORT = dict(train="cddd21976df6ee84ee0dd55717cd140d3170b1810a19fb9ab6a8e446ea919dde",
               val="c393005706fa29437005fe52c49d0b4ba425365837ba8178de3b1bb6ce5a688a")
OUT = "pair_confirmation_v1"
RECEIPT = previous.RECEIPT
UPDATES = previous.UPDATES


def protocol(rev):
    # Inherit the frozen cohort, optimizer, evaluation and data policy only.
    return dict(previous.protocol(rev), protocol=LOCK, prior_source=SOURCE,
                prior_protocol=previous.LOCK, prior_snapshot=FIRST, prior_results=FINAL,
                prior_receipt_sha256=SEAL, arms=ARMS, seeds=list(SEEDS),
                added_parameters={k: 0 if k == "M2" else EXTRA for k in ARMS},
                primary="Pair-M2@150", capacity_control="Pair-Add@150",
                pairs=[a + "-" + b for a, b in PAIRS], expected_support_sha256=SUPPORT,
                replay_views={k: list(v) for k, v in VIEWS.items()})


def verify_prior(old, new, seal):
    check(sha(seal) == SEAL and old == new and set(old) == {"config.json", "audit.json"},
          "Prior Row snapshot changed")
    cfg, audit, receipt = (json.loads(v) for v in (old["config.json"], old["audit.json"], seal))
    previous.verify_config(cfg, SOURCE)
    hashes = receipt["sha256"]
    check(receipt["result_commit"] == FIRST and receipt["recomputed_from_evidence"]
          and receipt["total_updates"] == 379800 and not receipt["repeated_training"]
          and audit["paired_order"] and audit["frozen_replay"]
          and set(hashes) == set(previous.report.RESULT) and len(hashes) == 105
          and all(sha(data) == hashes[k] for k, data in old.items())
          and audit["sha256"] == {k: v for k, v in hashes.items() if k != "audit.json"}
          and all(cfg["support"][k]["sha256"] == digest for k, digest in SUPPORT.items())
          and all(x["passed"] and x["test_reads"] == 0 and x["source_commit"] == SOURCE
                  and x["protocol"] == previous.LOCK and x["prior_results"] == previous.FINAL
                  and x["seeds"] == [42, 43, 44] and x["arms"] == ["M2", "Add", "Row", "Pair"]
                  and x["updates_per_seed_arm"] == 31650 and x["verified_endpoints"] == 24
                  for x in (receipt, audit)), "Prior Row audit or receipt mismatch")


def upstream(repo):
    names = ["config.json", "audit.json"]
    old = snapshot(repo, "origin", FIRST, previous.OUT, names)
    new = snapshot(repo, "origin", FINAL, previous.OUT, names + [RECEIPT])
    verify_prior({k: old.data(k) for k in names}, {k: new.data(k) for k in names}, new.data(RECEIPT))


def verify_config(cfg, rev):
    previous.verify_setup(cfg, protocol(rev))
    check(list(cfg["arms"]) == ["M2", "Add", "Pair"] and cfg["seeds"] == [45, 46, 47]
          and cfg["epochs"] == 150 and cfg["batch"] == 512 and cfg["eval_batch"] == 256
          and cfg["partitions"] == ["train", "val"] and cfg["test_reads"] == 0
          and all(cfg["support"][k]["sha256"] == digest for k, digest in SUPPORT.items()),
          "Pair cohort, support or training budget drift")


def race_for(work, cfg, train, val, device, stop, seed):
    check(seed in SEEDS and cfg["seeds"] == list(SEEDS) and list(cfg["arms"]) == list(ARMS),
          "Unregistered Pair arm or seed")
    # RowRace only adds gradient/Adam checks to Race. The explicit arms select the three networks.
    race = previous.RowRace(work/f"seed{seed}", dict(cfg, seed=seed), train, val, device, stop,
                            cfg["epochs"], cfg["batch"], seed_value=seed, arms=ARMS,
                            model_factory=PairedOrdered)
    report.verify_init(seed, race.init)
    return race


def paired_runs(work, cfg, train, val, conditions, plan, fresh_validation, device, stop, mark):
    files = {"config.json": dump(cfg),
             report.FLAGS: gzip.compress(plan.table.astype("<i4").tobytes(), mtime=0)}
    for seed in SEEDS:
        stop()
        mark(f"paired_seed_{seed}")
        race = race_for(work, cfg, train, val, device, stop, seed)
        race.fit()
        stop()
        mark(f"native_replay_{seed}")
        fresh = fresh_validation()
        replay = race.replay(fresh)
        stop()
        mark(f"frozen_replay_{seed}")
        bundle = export(race, fresh, replay, plan.table, parts=PARTS, view_names=VIEWS)
        collect(files, race, replay, conditions, bundle, traces=report.TRACES, members=report.MEMBERS)
        del race, fresh, replay, bundle
    stop()
    mark("recount_validation")
    return report.rebuild(files, cfg)


def compute(repo, work, rev, stop, mark):
    mark("verify_row_receipt")
    upstream(repo)
    inputs = previous.prepare_joint(repo, work, rev, stop, mark, protocol, verify_config)
    return paired_runs(work, *inputs, stop, mark)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    rebuilt = report.rebuild(files, cfg)
    check(rebuilt == files, "Recount from anonymous Pair evidence differs")
    summary = json.loads(rebuilt["summary.json"])
    strata = summary["assessment"]["replay"]["last"]["Pair"]["additive"]
    check(summary["total_updates"] == 284850 and strata["matched"]["n"] == 5585
          and strata["unique"]["n"] == 3457 and strata["twenty"]["n"] == 2597
          and strata["other"]["n"] == 2619, "Confirmation budget or donor support drift")


def progress(work):
    status = {}
    for seed in SEEDS:
        try:
            info = json.loads((work/f"seed{seed}"/"checkpoint.json").read_bytes())
            status[str(seed)] = {k: int(info[k]) for k in ("epoch", "cursor", "updates")}
        except (KeyError, ValueError, TypeError, OSError):
            status[str(seed)] = None
    return status


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first) and set(files) == set(report.RESULT),
          "Unpinned calculation commit or incomplete artifact set")
    record = json.loads(files["audit.json"])
    hashes = {k: sha(files[k]) for k in report.RESULT}
    check(record["passed"] and record["source_commit"] == rev and record["protocol"] == LOCK
          and record["prior_results"] == FINAL and record["test_reads"] == 0
          and record["verified_endpoints"] == len(PARTS)*len(SEEDS)
          and record["seeds"] == list(SEEDS) and record["arms"] == list(ARMS)
          and record["total_updates"] == record["updates_per_seed_arm"]*len(SEEDS)*len(ARMS)
          and record["sha256"] == {k: v for k, v in hashes.items() if k != "audit.json"},
          "Computation audit differs from the files being sealed")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, prior_results=FINAL, result_commit=first,
                     seeds=list(SEEDS), arms=list(ARMS), test_reads=0, verified_endpoints=record["verified_endpoints"],
                     updates_per_seed_arm=record["updates_per_seed_arm"], total_updates=record["total_updates"],
                     recomputed_from_evidence=True, repeated_training=False,
                     sha256=hashes))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Pair confirmation already running. Duplicate skipped.", flush=True)
        return
    try:
        print("Pair confirmation PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
