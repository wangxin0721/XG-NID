"""User-launched stage 22, strictly train-only graph inspection. No fitting."""
import json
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
from torch_geometric.data import Batch

import conditional_pair_inputs as inp
import directional_residual_report as report
from directional_joint_train import digest
from directional_loo_checks import fingerprint
from directional_loo_preflight import partitions
from directional_residual_checks import mechanics, EPS, TOL
from directional_residual_observe import observe
from dpti_replay import check, dump, LABELS, snapshot
from fixed_transition_archive import canonical_sha
from launch_directional_joint import publish_run
from run_directional_counterfactual import block
from xgnid.directional_joint import JointOrdered

sha = inp.sha
LOCK = "7a20cfd245b5152563e90a1539047fc9933752f8"
SOURCE = "d67f09218546805a8c201ab7a8de06e22382c3af"
PARENT_LOCK = "ea72ec40057a4cf0572b355b07ec3b2638cbb433"
FIRST = "eea382ff767e82fe336e563e36c25a7d0fa0f54c"
FINAL = "255cba8f46b67c421c94fbd5a4c5ffabdc4f66dd"
SEAL = "a33ac817466c8c02624f7c864c0671bc2b887ef7c43941c5a2d6adee59525452"
M2_SOURCE = "e6550a70d7b95e1a9dbe7abcdf7b4ee8720e4b0a"
STATE = "b6784f2f199e88d39ba475e8158a12a9ee9540a1b875c1c450aa46155d5290bb"
BINDING = "26ff6f8c666c3a02dffdc07428034e92c03161c2c0e1e5738a3bd60448f41831"
ORDER = "0aa8870e9ed0ac3289a712330a05af1256c1f8f9d3d180fffa4113793b8cf89b"
OUT = "directional_residual_v1"
RECEIPT = "publication/github_audit.json"


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=SOURCE, prior_protocol=PARENT_LOCK,
                prior_snapshot=FIRST, prior_results=FINAL, prior_receipt_sha256=SEAL,
                state_sha256=STATE, binding_sha256=BINDING, probe_source=M2_SOURCE,
                arm="M2", seed=42, epoch=150, device="cpu", threads=1, batch=128,
                graph_partitions=["train"], rows=107621, packets=1170720, edges=1063099,
                groups=107575, dual3=24466, class_order=LABELS, class_counts=inp.COUNT,
                cohort=inp.COHORT, order=ORDER, split=inp.SPLIT, manifest=inp.MANIFEST,
                fold_rows=[64658, 21323, 21640], fold_groups=[64630, 21310, 21635],
                threshold=EPS, tolerance=TOL, updates=0, validation_reads=0, test_reads=0,
                automatic_followup=False, added_parameters=0, auxiliary_prefix=4,
                columns=report.META+report.METRICS, amplitudes=["base", "write_a", "write_b", "pair"],
                block_columns=["direct", "linear", "shift", "read_seconds", "probe_seconds"])


def upstream(repo):
    names = ["config.json", "audit.json"]
    directory = "directional_conditions_v1"
    first = snapshot(repo, "origin", FIRST, directory, names)
    final = snapshot(repo, "origin", FINAL, directory, names+[RECEIPT])
    raw = final.data(RECEIPT)
    check(sha(raw) == SEAL, "Stage 21 GitHub receipt mismatch")
    seal = json.loads(raw)
    check(seal["result_commit"] == FIRST and seal["prior_results"] == "721a015ff82880f33504b9b4e1e1c6abbe4b238a"
          and seal["frozen_endpoints"] == 24 and seal["passed"] and seal["recomputed_from_evidence"]
          and len(seal["sha256"]) == 13, "Stage 21 binding")
    for name in names:
        item = first.data(name)
        check(final.data(name) == item and sha(item) == seal["sha256"][name], "Prior bytes changed")
    audit, cfg = (json.loads(first.data(k)) for k in ("audit.json", "config.json"))
    check(audit["passed"] and audit["sha256"] == {k: v for k, v in seal["sha256"].items()
                                                  if k != "audit.json"}
          and all(x["source_commit"] == SOURCE and x["protocol"] == PARENT_LOCK
                  and x["updates"] == x["test_reads"] == 0 for x in (cfg, audit, seal)),
          "Stage 21 computation audit")


def model(repo):
    path = repo/"tmp"/("directional_replication_v1-"+M2_SOURCE)/"seed42/models/M2/last.pt"
    check(path.is_file() and not path.is_symlink(), "Missing original seed42 M2 last.pt")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(obj["epoch"] == 150 and obj["arm"] == "M2" and digest(obj["state"]) == STATE and
          sha(json.dumps(obj["binding"], sort_keys=True).encode()) == BINDING,
          "Wrong original M2 endpoint or binding")
    net = JointOrdered("M2", 42)
    net.load_state_dict(obj["state"], strict=True)
    net.requires_grad_(False).eval()
    check(fingerprint(net) == STATE, "Loaded state changed")
    return net


def cohort(repo):
    root = repo/"data/processed/ciciot2023_grouped_input_v1"
    meta = json.loads((root/"split.json").read_bytes())
    body = (root/"samples.jsonl").read_bytes()
    check(meta["split_id"] == inp.SPLIT and meta["sample_manifest"] == "samples.jsonl"
          and meta["sample_manifest_sha256"] == inp.MANIFEST == sha(body), "Split or manifest drift")
    def read(line):
        r = json.loads(line)
        return r["sample_id"], r["group_id"], r["label"]
    rows = [read(line) for line in body.splitlines() if b'"partition": "train"' in line]
    check(len(rows) == 107621 and canonical_sha(rows) == ORDER and
          canonical_sha([(sid, y) for sid, _, y in rows]) == inp.COHORT, "Cohort or ID order")
    ranks = {}
    ids = np.array([ranks.setdefault(group, len(ranks)) for _, group, _ in rows], dtype="<i4")
    fold = partitions(rows).numpy()
    labels = np.array([y for _, _, y in rows], dtype="u1")
    return inp.TrainingGraphs(repo, rows), dict(label=labels, group=ids,
                                               fold=np.maximum(fold-2, 0).astype("u1"))


def progress(work):
    return dict(completed_blocks=len(list((work/"blocks").glob("*.block"))), batch=128)


def sweep(work, cfg, reader, meta, net, stop):
    check(len(reader.rows) == cfg["rows"] and fingerprint(net) == cfg["state_sha256"], "Scan binding")
    token = sha(dump(cfg))
    chunks = []
    for start in range(0, len(reader.rows), cfg["batch"]):
        stop()
        entries = reader.rows[start:start+cfg["batch"]]
        end = start+len(entries)
        key = sha(dump([token, start, end, [r["sample_id"] for r in entries]]))
        target = work/"blocks"/f"{start:06d}.block"

        def process():
            begin = time.perf_counter()
            batch = Batch.from_data_list([reader.load(r) for r in entries])
            check(list(batch.sample_id) == [r["sample_id"] for r in entries] and
                  np.array_equal(batch.y.view(-1).numpy(), meta["label"][start:end]), "Train row mismatch")
            stamp = time.perf_counter()
            metrics, amp, errors = observe(net, batch)
            seconds = [stamp-begin, time.perf_counter()-stamp]
            check(set(metrics) == (set(report.META+report.METRICS)-set(meta)) and
                  all(0 <= x.min() <= x.max() <= 20 for x in metrics.values()), "Probe schema")
            return dict(**{k: v.astype("u1") for k, v in metrics.items()},
                        amplitudes=amp, blocks=np.array([errors+seconds], dtype="<f8"))

        chunks.append(block(target, key, process))
        if end % 4096 == 0 or end == len(reader.rows):
            print("Checked train rows including recovered batches", end, "/", len(reader.rows), flush=True)
    check(fingerprint(net) == cfg["state_sha256"], "Probe parameters, BN or gradients changed")
    return dict(**meta, **{k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]})


def compute(repo, work, rev, stop, mark):
    torch.set_num_threads(1)
    mark("stage21_receipt")
    upstream(repo)
    stop()
    mark("synthetic_projection_and_collisions")
    synthetic = mechanics()
    cfg = dict(protocol(rev), environment=dict(torch=str(torch.__version__), pyg=str(torch_geometric.__version__),
                                               numpy=str(np.__version__), python=platform.python_version()))
    mark("frozen_M2_and_train_index")
    net = model(repo)
    reader, meta = cohort(repo)
    stop()
    mark("train_only_direction_residual")
    evidence = sweep(work, cfg, reader, meta, net, stop)
    stop()
    mark("anonymous_recount")
    files = {"config.json": dump(cfg), "mechanics.json": dump(synthetic), **report.export(evidence)}
    return report.rebuild(files, cfg)


def audit(files, rev):
    torch.set_num_threads(1)
    cfg = json.loads(files["config.json"])
    expected = protocol(rev)
    check(set(cfg) == set(expected) | {"environment"} and all(cfg[k] == v for k, v in expected.items())
          and set(cfg["environment"]) == {"torch", "pyg", "numpy", "python"}, "Locked protocol")
    check(files["mechanics.json"] == dump(mechanics()), "Synthetic recount")
    check(report.rebuild(files, cfg) == files, "Coverage recount mismatch")


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Full computation revision")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, prior_results=FINAL,
                     result_commit=first, graph_partitions=["train"], train_rows=107621,
                     updates=0, validation_reads=0, test_reads=0, recomputed_from_evidence=True,
                     synthetic_repeated=True, sha256={k: sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 22 run detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Stage 22 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
