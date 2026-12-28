"""Stage 25. CPU diagnostics on the pinned train cohort and frozen M2 only."""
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

import evidence_scale_match as match
import evidence_scale_report as report
from evidence_scale_checks import mechanics
from evidence_scale_replay import measure, TESTS, READOUTS
from directional_loo_checks import fingerprint
from dpti_replay import check, dump, snapshot
from launch_directional_joint import publish_run
from run_directional_counterfactual import block
import run_packet_roles as parent
from xgnid.evidence_scales import TOL, EPS, SHIFTS

OUT = "evidence_scales_v1"
LOCK = "22cec82a5da7a36176ad07693b26b120a303a747"
SOURCE = "a2e14bb495a8f73318309604ac3966989422908a"
FIRST = "793086bc410fbf4f017b5753cb5473f5739e3744"
FINAL = "29301f3266d9a9d8a5cd6e6a9125d2af8d76e8b4"
SEAL = "4fa78feb788cf2b9910763e1cdd441e886372c6a58be814dcc36dc57872c16b2"
RECEIPT = parent.RECEIPT
sha = parent.sha


def protocol(rev):
    base = parent.protocol(SOURCE)
    keys = ("state_sha256 binding_sha256 arm seed epoch device threads batch graph_partitions rows "
            "packets edges groups class_order class_counts cohort order split manifest fold_rows "
            "fold_groups updates validation_reads test_reads automatic_followup fitting columns_sha256")
    return dict({key:base[key] for key in keys.split()}, source_commit=rev, protocol=LOCK,
                prior_source=SOURCE, prior_protocol=parent.LOCK, prior_snapshot=FIRST,
                prior_results=FINAL, prior_receipt_sha256=SEAL, short=[15191,26028],
                threshold=EPS, tolerance=TOL, added_parameters=0, shifts=list(SHIFTS),
                tests=TESTS, readouts=READOUTS, fields=report.FIELDS, scales=[1,2,3],
                write_width=48, histogram_reference="uniform", shards=len(report.SHARDS))


def upstream(repo):
    names = ["config.json", "audit.json"]
    a = snapshot(repo, "origin", FIRST, parent.OUT, names)
    b = snapshot(repo, "origin", FINAL, parent.OUT, names+[RECEIPT])
    raw = b.data(RECEIPT)
    check(sha(raw)==SEAL, "Stage 24 receipt changed")
    seal = json.loads(raw)
    check(seal["result_commit"]==FIRST and seal["passed"] and seal["recomputed_from_evidence"]
          and seal["synthetic_repeated"] and set(seal["sha256"])==set(parent.report.RESULT),
          "Stage 24 receipt fields")
    contents = [a.data(k) for k in names]
    check(all(b.data(k)==value and sha(value)==seal["sha256"][k] for k,value in zip(names,contents)),
          "Stage 24 snapshot drift")
    cfg, audit = [json.loads(value) for value in contents]
    check(audit["passed"] and audit["sha256"]=={k:v for k,v in seal["sha256"].items() if k!="audit.json"}
          and all(cfg[k]==v for k,v in parent.protocol(SOURCE).items())
          and all(o["test_reads"]==o["validation_reads"]==o["updates"]==0 and
                  o["source_commit"]==SOURCE and o["protocol"]==parent.LOCK and
                  o["state_sha256"]==parent.STATE for o in (audit, seal)), "Stage 24 binding")


def progress(work):
    return {k:len(list((work/k).glob("*.block"))) for k in ("local", "replay")}


def sweep(work, cfg, reader, meta, net, stop, mark):
    check(len(reader.rows)==cfg["rows"] and fingerprint(net)==cfg["state_sha256"], "Scan binding")
    token = sha(dump(cfg))

    def chunks(stage, stamp, action):
        mark(stage)
        out = []
        for start in range(0, cfg["rows"], cfg["batch"]):
            stop()
            end = min(cfg["rows"], start+cfg["batch"])
            indices = np.arange(start, end)
            key = sha(dump([token, stage, stamp, start, [r["sample_id"] for r in reader.rows[start:end]]]))
            def compute_block():
                batch = parent.raw_batch(reader, indices, meta)
                return action(batch, start, end)
            out.append(block(work/stage/f"{start:06d}.block", key, compute_block))
            if start%4096 == 0 or end == cfg["rows"]:
                print(stage, end, "/", cfg["rows"], flush=True)
        return {k:np.concatenate([o[k] for o in out]) for k in out[0]}

    data = chunks("local", "train", lambda batch, start, end:match.extract(batch))
    mark("fixed_layout_and_within_flow_controls")
    info, order, alternative = match.matching(data, meta, stop)
    points = np.r_[0, data["n"].astype("i8").cumsum()]
    stamp = sha(dump([sha(a.tobytes()) for a in (data["hist"], order, alternative)]))

    def compare(batch, start, end):
        sl = slice(points[start], points[end])
        check(np.array_equal(batch["packet"].ptr.diff().numpy(), data["n"][start:end]),
              "Replay alignment")
        return measure(net, batch, torch.from_numpy(data["hist"][alternative[sl]]),
                       torch.from_numpy(data["hist"][order[sl]]))
    results = chunks("replay", stamp, compare)
    check(fingerprint(net)==cfg["state_sha256"], "BN or weights changed")
    stop()
    return report.export(dict(**info, **results))


def compute(repo, work, rev, stop, mark):
    torch.set_num_threads(1)
    mark("stage24_and_schema")
    parent.schema()
    upstream(repo)
    stop()
    mark("synthetic_interactions")
    syn = mechanics()
    mark("frozen_M2_train_only")
    net, source = parent.model(repo)
    reader, meta = parent.prior.cohort(repo)
    cfg = dict(protocol(rev), probe_source=source, environment=dict(torch=str(torch.__version__),
          pyg=str(torch_geometric.__version__), numpy=str(np.__version__), python=platform.python_version()))
    files = {"config.json":dump(cfg), "mechanics.json":dump(syn)}
    files.update(sweep(work, cfg, reader, meta, net, stop, mark))
    mark("recount")
    return report.rebuild(files, cfg)


def audit(files, rev):
    torch.set_num_threads(1)
    parent.schema()
    cfg = json.loads(files["config.json"])
    locked = protocol(rev)
    check(set(cfg)==set(locked)|{"environment","probe_source"} and all(cfg[k]==v for k,v in locked.items())
          and cfg["probe_source"] in (parent.SOURCE, parent.prior.M2_SOURCE)
          and set(cfg["environment"])=={"python","torch","pyg","numpy"}, "Protocol drift")
    got, oracle = json.loads(files["mechanics.json"]), mechanics()
    check(set(got)==set(oracle) and all(abs(got[k]-v)<=TOL if type(v)==float else got[k]==v
          for k,v in oracle.items()), "Synthetic drift")
    check(report.rebuild(files,cfg)==files, "Anonymous recount mismatch")


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Unpinned result")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, prior_results=FINAL,
           result_commit=first, graph_partitions=["train"], train_rows=107621, state_sha256=parent.STATE,
           updates=0, validation_reads=0, test_reads=0, recomputed_from_evidence=True,
           synthetic_repeated=True, sha256={k:sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 25 preflight detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Stage 25 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
