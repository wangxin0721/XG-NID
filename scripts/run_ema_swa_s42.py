"""Only the manually launched GPU 1 process may enter formal training."""
import json
import os
from pathlib import Path
import re
import sys

from filelock import FileLock, Timeout
import torch

from directional_cf_inputs import INDEX
from directional_joint_data import MANIFEST, SPLIT
from directional_joint_train import BATCH, EPOCHS, EVAL
from dpti_replay import check, LABELS
import ema_swa_publish as publication
import ema_swa_report as report
from ema_swa_train import ARMS, AverageRace
from run_directional_replication import INPUT_BINDING
from run_pair_confirmation import SUPPORT
from run_row_replication import prepare_joint, verify_setup

LOCK = "d6f4cc22691d4d0aa8ba87454b77caa566d7c7ce"
BASE = "4f0d09c0cd6d08c8ed846aef2ca734c87ebf2f3e"


def protocol(rev):
    return dict(source_commit=rev, protocol=LOCK, implementation_base=BASE, result_ref=publication.REF,
                cuda_visible_devices="1", cuda_device_order="PCI_BUS_ID", logical_device="cuda:0",
                split=SPLIT, manifest=MANIFEST, inputs_sha256=INPUT_BINDING,
                validation_index_sha256=INDEX, partitions=["train", "val"], class_order=LABELS,
                arms=ARMS, seed=42, epochs=EPOCHS, batch=BATCH, eval_batch=EVAL, loss="mean NLL",
                optimizer="Adam", lr=.001, betas=[.9, .999], weight_decay=0, eps=1.e-8, foreach=False,
                train_bn=True, from_scratch=True, primary=["ema-last", "swa-last"],
                selection="earliest maximum validation Macro-F1 in 1..150",
                methods=list(report.METHODS), ema_decay=.999, ema_start="initial", ema_frequency="after Adam",
                swa="equal epoch weights in tail", tail=30, vote="plurality, latest tied class",
                bn_recalibration="averages only, reset, train once in original order, cumulative batch mean",
                pairs=[a+"-"+b for a, b in report.PAIRS], bootstrap=2000, group_seed=42,
                test_reads=0, automatic_followup=False, final_model=None)


def verify_config(cfg, rev):
    verify_setup(cfg, protocol(rev))
    check(re.fullmatch("[0-9a-f]{40}", rev) and list(cfg["arms"]) == ["M2", "Pair"]
          and (cfg["epochs"], cfg["batch"], cfg["eval_batch"]) == (150, 512, 256)
          and all(cfg["support"][k]["sha256"] == digest for k, digest in SUPPORT.items()),
          "Wrong cohort, budget or source")


def require_gpu1():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
          and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID", "GPU 1 mask required")
    check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected exactly one CUDA device")
    print("CUDA_VISIBLE_DEVICES=1, CUDA_DEVICE_ORDER=PCI_BUS_ID, logical cuda:0",
          torch.cuda.get_device_name(0), flush=True)


def compute(repo, work, rev, stop, mark):
    mark("check_gpu1")
    require_gpu1()
    cfg, train, val, rows, _, fresh, device = prepare_joint(repo, work, rev, stop, mark, protocol, verify_config)
    mark("paired_seed42")
    race = AverageRace(work, cfg, train, val, device, stop)
    race.fit()
    stop()
    mark("fresh_validation")
    files = race.export(fresh(), rows, mark)
    stop()
    mark("validation_recount")
    return report.rebuild(files, cfg)


def audit(files, rev):
    cfg = json.loads(files["config.json"])
    verify_config(cfg, rev)
    check(report.rebuild(files, cfg) == files and json.loads(files["audit.json"])["total_updates"] == 63300,
          "Stability validation recount failed")


def main(repo, rev):
    check(re.fullmatch("[0-9a-f]{40}", rev), "Full revision required")
    lock = FileLock(str(repo/"tmp"/(publication.OUT+".lock")), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        print("Stability job already running, duplicate launch skipped.", flush=True)
        return
    try:
        print("Stability PID", os.getpid(), "source", rev, flush=True)
        publication.execute(repo, rev, sys.modules[__name__])
    finally:
        lock.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
