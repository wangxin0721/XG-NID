"""Locked CUDA entrypoint. Only the launcher publishes checked bytes."""
import json
import platform
import time

import numpy as np
import torch
import torch_geometric

from directional_joint_data import Inputs, load_packed, MANIFEST, SPLIT
from directional_joint_train import ARMS, EPOCHS, BATCH, EVAL, Race
from directional_joint_report import PRIMARY, evidence, rebuild, sha
from dpti_replay import check, snapshot, LABELS

LOCK = "26d231a16171ae854765acdd0c368d6bc4f5d50d"
SOURCE = "b9c8a74c4aa70f8c911f451201ce93bbd7c672cf"
Z_PROTOCOL = "eaee32f5724af823bcca5fcc33fc4b8de913c076"
FIRST = "386e1a335132e51b33a4b5944430b62b4963df65"
FINAL = "6cd398bcd60ff2a93e033d7b74269ea077cea407"
Z_SHA = "5a2f20b8c8288c1954471638b0d7a73e4709164b80ec4182233f8e3c0c5cd7b9"
OUT = "directional_joint_s42_v1"
RECEIPT = "publication/github_audit.json"


def previous(repo):
    root = "directional_loo_v1"
    names = ["config.json", "evidence.csv.gz", "mechanics.json", "summary.json",
             "report.md", "audit.json", "timing.json"]
    old = snapshot(repo, "origin", FIRST, root, names)
    new = snapshot(repo, "origin", FINAL, root, names+[RECEIPT])
    seal = new.json(RECEIPT)
    a = old.json("audit.json")
    check(sha(new.data(RECEIPT)) == Z_SHA and seal["passed"] and seal["recomputed"]
          and seal["protocol"] == Z_PROTOCOL and seal["source_commit"] == SOURCE
          and seal["result_commit"] == FIRST and seal["replay_files"] == names[:-1]
          and seal["passes"] == 2 and not seal["timing_replayed"] and a["passed"]
          and seal["train_graphs_per_pass"] == a["train_graph_reads"] == 107621
          and a["model_updates"] == a["validation_reads"] == a["test_reads"] == 0
          and all(old.data(k) == new.data(k) and sha(old.data(k)) == seal["sha256"][k] for k in names)
          and a["files"] == {k: seal["sha256"][k] for k in names[:5]}, "Stage 17 GitHub receipt")


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=SOURCE, prior_results=FINAL,
                prior_receipt_sha256=Z_SHA, split=SPLIT, manifest=MANIFEST, seed=42,
                arms=ARMS, epochs=EPOCHS, batch=BATCH, eval_batch=EVAL, bootstrap=2000,
                partitions=["train", "val"], class_order=LABELS, train_bn=True, from_scratch=True,
                optimizer="Adam", lr=.001, betas=[.9, .999], eps=1e-8, weight_decay=0,
                loss="mean NLL", selection="maximum validation macro-F1 epochs 1..150, earliest tie",
                test_reads=0, automatic_followup=False)


def train(repo, work, rev, stop, stage):
    stage("verify_prior")
    previous(repo)
    stop()
    check(torch.cuda.is_available(), "This locked run requires CUDA")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Request deterministic native reductions where available. Some PyG CUDA
    # kernels have no deterministic guarantee, so replay predictions are checked.
    torch.use_deterministic_algorithms(True, warn_only=True)
    environment = dict(torch=str(torch.__version__), cuda=str(torch.version.cuda),
                       pyg=str(torch_geometric.__version__), numpy=str(np.__version__),
                       python=platform.python_version(), gpu=torch.cuda.get_device_name(device),
                       deterministic_warn_only=True, tf32=False)
    print("Locked run", protocol(rev), environment, flush=True)
    stage("verify_graphs")
    start = time.perf_counter()
    source = Inputs(repo)
    train_data = load_packed(source, "train", stop)
    val = load_packed(source, "val", stop)
    conditions = val.conditions(train_data)
    binding = dict(**protocol(rev), inputs=source.binding, environment=environment,
                   validation_index_sha256=sha(np.asarray(conditions, dtype="<i8").tobytes()))
    cost = time.perf_counter()-start
    stage("paired_fit")
    race = Race(work, binding, train_data, val, device, stop)
    race.fit()
    stage("raw_replay")
    again = Inputs(repo)
    check(again.binding == source.binding, "Inputs changed during training")
    fresh = load_packed(again, "val", stop)
    check(fresh.conditions(train_data) == conditions, "Replay group or mask drift")
    replay = race.replay(fresh)
    stage("compute_audit")
    files = evidence(race, replay, conditions, cost)
    check(set(files) == set(PRIMARY), "Unexpected computation output")
    return rebuild(files, binding)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    check(all(cfg.get(k) == v for k, v in protocol(rev).items()) and
          cfg["inputs"]["train"]["size"] == 107621 and cfg["inputs"]["val"]["size"] == 13446
          and cfg["inputs"]["train"]["groups"] == 107575, "Unexpected published protocol")
    check(rebuild(files, cfg) == files, "Result differs from anonymous recount")
