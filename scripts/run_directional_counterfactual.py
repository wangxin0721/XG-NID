"""Stage 19. Read the four trained networks in eval mode, never fit a model."""
import json
import os
from pathlib import Path
import re
import sys

from filelock import FileLock, Timeout
import numpy as np
import torch
import torch_geometric

import directional_cf_inputs as inputs
import directional_cf_report as report
from directional_joint_train import atomic
from dpti_replay import check, dump, LABELS
from launch_directional_joint import publish_run
from xgnid.directional_counterfactual import (NATIVE, MODES, DRAWS, EPS, intervene, scenarios)

LOCK = "d96ffd0cdbf7b1a374d4bba34b9416e9c7790c6e"
OUT = "directional_counterfactual_s42_v1"
RECEIPT = "publication/github_audit.json"
BATCH = 256


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, prior_source=inputs.PARENT,
                prior_protocol=inputs.previous.LOCK, prior_results=inputs.FINAL,
                prior_snapshot=inputs.FIRST, prior_receipt_sha256=inputs.SEAL,
                prior_checks_sha256=inputs.CHECKS, val_index_sha256=inputs.INDEX,
                split=inputs.SPLIT, manifest=inputs.MANIFEST,
                class_order=LABELS, native=NATIVE, best=inputs.BEST, last=150,
                validation=13446, batch=BATCH, bootstrap=2000, seed=42, donors=DRAWS, epsilon=EPS,
                cases={k: list(scenarios(k)) for k in NATIVE}, message_cases=list(MODES),
                model_updates=0, train_graph_reads=0, test_reads=0, automatic_followup=False,
                index_columns=["label", "group", "packets", "filled", "dual", "unique_packet", "unique_template"],
                codes=["layout", "sender", "far_support"], slot_counts=["active_channels", "saturated",
                "both_slots", "nonzero_denominator"], donor_padding=-1)


def progress(work):
    return {tag: {arm: len(list((work/"blocks"/tag/arm).glob("*.block"))) for arm in NATIVE}
            for tag in inputs.TAGS}


def block(target, token, produce):
    """Keyed by the data, checkpoint state, software, protocol and exact row range."""
    if target.is_file():
        raw = target.read_bytes()
        if raw[:64] == token.encode() and raw[64:128] == inputs.sha(raw[128:]).encode():
            return report.unpack(raw[128:])
        print("Recomputing invalid checkpoint", target.name, flush=True)
    data = produce()
    payload = report.pack(data)
    packed = (token+inputs.sha(payload)).encode()+payload
    atomic(target, lambda f: f.write(packed))
    return data


def sweep(work, token, val, partners, models, refs, device, stop, mark):
    results = {}
    for tag in inputs.TAGS:
        for arm in NATIVE:
            mark("intervene_"+tag+"_"+arm)
            model = models[tag, arm]
            ref = refs[arm][tag]
            inputs.frozen(model, ref)
            parts = []
            for start in range(0, val.size, BATCH):
                stop()
                end = min(start+BATCH, val.size)
                key = inputs.sha(dump([token, tag, arm, ref, start, end]))
                target = work/"blocks"/tag/arm/f"{start:06d}.block"

                def process():
                    args, y = val.batch(range(start, end), device)
                    draws = inputs.donor_batches(val, partners, start, end, device)
                    return intervene(model, arm, args, y, draws)

                parts.append(block(target, key, process))
                if len(parts) % 10 == 0 or end == val.size:
                    print(tag, arm, end, "/", val.size, flush=True)
            inputs.frozen(model, ref)
            table = {name: np.concatenate([v[name] for v in parts]) for name in parts[0]}
            results[report.path(tag, arm)] = report.pack(table)
    return results


@torch.no_grad()
def compute(repo, work, rev, stop, mark):
    mark("verify_stage_18")
    cfg = protocol(rev)
    binding, rows, reference = inputs.prior(repo)
    refs = json.loads(reference)["replay"]
    stop()
    check(torch.cuda.is_available(), "Original CUDA replay required")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    environment = dict(torch=str(torch.__version__), pyg=str(torch_geometric.__version__),
                       numpy=np.__version__, gpu=torch.cuda.get_device_name(device),
                       cuda=str(torch.version.cuda), tf32=False, deterministic_warn_only=True)
    mark("verify_validation_graphs")
    val = inputs.graphs(repo, binding, rows, stop)
    mark("native_replay")
    models, replay = inputs.replay(repo, binding, refs, val, device, stop)
    codes = inputs.matching_keys(val)
    partners = inputs.match(rows[:, 1], rows[:, 2], codes)
    index = report.pack(dict(rows=rows, codes=codes, partners=partners))
    files = {"config.json": dump(cfg), "index.npz": index, "reference.json": reference,
             "replay.json": dump(dict(**replay, environment=environment))}
    # NLL is checked against the frozen replay with tolerance at every launch.
    # Harmless CUDA rounding in that check should not invalidate completed blocks.
    key = inputs.sha(dump([cfg, inputs.sha(index), inputs.sha(reference), environment]))
    files.update(sweep(work, key, val, partners, models, refs, device, stop, mark))
    stop()
    mark("recount_counterfactuals")
    return report.rebuild(files, cfg, inputs.CHECKS, inputs.INDEX)


def audit(files, rev):
    check(report.rebuild(files, protocol(rev), inputs.CHECKS, inputs.INDEX) == files,
          "Stage 19 results differ from anonymous recount")


def receipt(files, rev, first):
    check(re.fullmatch("[0-9a-f]{40}", first), "Unpinned calculation commit")
    return dump(dict(passed=True, source_commit=rev, protocol=LOCK, result_commit=first,
                     prior_results=inputs.FINAL, recomputed_from_evidence=True,
                     verified_checkpoints=8, validation=13446, test_reads=0, model_updates=0,
                     sha256={k: inputs.sha(files[k]) for k in report.RESULT}))


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full source revision required")
    lock = FileLock(str(repo/"tmp"/(OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Existing stage 19 run detected. Duplicate skipped.", flush=True)
        return
    try:
        print("Stage 19 PID", os.getpid(), "revision", rev, flush=True)
        publish_run(repo, rev, sys.modules[__name__], compute, report.RESULT, receipt, progress)
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
