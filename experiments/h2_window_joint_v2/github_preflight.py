"""Publish only this preflight run and audit its immutable GitHub snapshot."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile

from filelock import FileLock
from class_candidate_evidence import snapshot
from launch_representation_diagnosis import publish_snapshot
from sync_server_outputs import lfs_environment

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
PREFIX = "h2_window_joint_v2_preflight_"
RECEIPTS = ("protocol_lock.json", "synthetic.json", "preflight.json")


def write(path, obj):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(repo, remote, commit, name, revision):
    view = snapshot(repo, remote, commit, name, (*RECEIPTS, "exit.json"))
    lock, synth, full, status = (view.json(n) for n in (*RECEIPTS, "exit.json"))
    require(status == {"code_revision": revision, "exit_code": 0} and
            full["binding"] == lock and full["structure"] == synth, "Receipt binding mismatch")
    for filename in ("h2_v2_model.py", "h2_v2_checks.py", "preflight.py"):
        source = subprocess.check_output(["git", "show", revision + ":experiments/h2_window_joint_v2/" + filename], cwd=repo)
        require(hashlib.sha256(source).hexdigest() == lock["v2_sha256"][filename], "Source digest mismatch")
    require(lock["base_revision"] == "e6bb6bcdfda3923a7253c0002f1a348eb4b0f161"
            and lock["ordered_seed"] == 42 and lock["ordered_epoch"] == 191, "Ordered source mismatch")
    freeze, scores = full["freeze_and_access"], full["validation_scores"]
    require(full["passed"] and synth["passed"] and freeze["before"] == freeze["after"]
            and freeze["before"]["bn_buffers"] == 24 and freeze["before"]["trainable_parameters"] == 0
            and set(freeze["dataset_partitions_opened"]) == {"train", "val"}
            and freeze["inputs"]["train"]["samples"] == 107621 and freeze["inputs"]["val"]["samples"] == 13446
            and freeze["raw_graph_reads"]["test"] == full["formal_updates"] == 0
            and freeze["test_access"] is False, "Freeze, cohort or access receipt failed")
    require(full["epoch_zero_validation_prediction_mismatches"] == dict.fromkeys(("A0", "A1", "A2"), 0)
            and scores["scores_per_arm"] == 13446 * 8 and scores["samples"] == 13446
            and scores["epoch_zero_max_abs_vs_Ordered"] == {"A1": 0, "A2": 0}
            and scores["active_off_vs_A1_max_abs"] == 0 and full["active_head_no_window_samples"] == 1898,
            "Validation replay receipt failed")
    window, pooled = synth["window_term_by_bag"], synth["pooled_first_term_by_bag"]
    def gap(x, y):
        require(len(x) == len(y) == 8 and all(math.isfinite(v) for v in [*x, *y]), "Invalid vectors")
        return max(abs(a-b) for a, b in zip(x, y))
    between = gap(*window)
    placement = gap(window[0], pooled[0])
    require(synth["parameter_counts"] == full["parameter_counts"] == {"A1": 4728, "A2": 4728}
            and synth["off_vs_A1_max_abs"] == synth["A1_vs_v1_max_abs"] == 0
            and synth["mixed_max_abs"]["A1"] < 1e-12 and synth["mixed_max_abs"]["A2"] > 1e-6
            and synth["encoded_mean_gap"] <= 1e-12 and gap(*pooled) <= 1e-12
            and min(between, placement) > 1e-6 and abs(between-synth["window_term_between_bags"]) <= 1e-12
            and abs(placement-synth["window_vs_pooled_first_bag"]) <= 1e-12,
            "Recomputed interaction or placement check failed")
    return {"passed": True, "result_commit": commit, "code_revision": revision, "folder": name,
            "receipt_sha256": {k: v["sha256"] for k, v in view.verified.items()},
            "recomputed_window_term_gap": between, "recomputed_placement_gap": placement,
            "validation_scores_per_arm": 107568, "formal_updates": 0, "test_access": False}


def run_checks(repo, folder):
    logfile = folder / "preflight.log"
    with logfile.open("wb") as log:
        child = subprocess.Popen(["bash", str(HERE / "server_preflight.sh")], cwd=repo,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        def stop(signum, frame):
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signum)
                except ProcessLookupError:
                    pass
        handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            status = child.wait()
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    for line in logfile.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("Receipt directory: "):
            run = Path(line.removeprefix("Receipt directory: ")).resolve()
            require(run.parent == (repo/"outputs/h2_window_joint_v2").resolve(), "Unexpected receipt path")
            for name in RECEIPTS:
                if (run/name).is_file():
                    shutil.copyfile(run/name, folder/name)
            break
    if status == 0:
        require(all((folder/n).is_file() for n in RECEIPTS), "Full preflight receipts missing")
    return status if status >= 0 else 128 - status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--publish-only", metavar="RUN_FOLDER")
    args = parser.parse_args()
    repo, rev = args.repo.resolve(), args.revision
    remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=repo, text=True).strip()
    output = repo/"outputs"
    output.mkdir(exist_ok=True)
    if args.publish_only:
        require(re.fullmatch(PREFIX + r"[a-zA-Z0-9_]+", args.publish_only), "Invalid run folder")
        folder = output/args.publish_only
    else:
        folder = Path(tempfile.mkdtemp(prefix=PREFIX, dir=output))
    publication = folder/"publication"
    publication.mkdir(exist_ok=True)
    print("Run:", folder.name, "\nLog:", folder/"preflight.log", flush=True)
    with FileLock(str(repo/"tmp"/(folder.name+".lock")), timeout=0):
        if args.publish_only:
            status = json.loads((folder/"exit.json").read_bytes())
            require(status["code_revision"] == rev, "Wrong revision for publish-only")
        else:
            status = {"code_revision": rev, "exit_code": 1}
            try:
                status["exit_code"] = run_checks(repo, folder)
            except Exception as exc:
                (folder/"failure.txt").write_text(repr(exc), encoding="utf-8")
            write(folder/"exit.json", status)
        env = lfs_environment(repo)
        def publish(stage):
            return publish_snapshot(CODE, repo, publication, env, remote, stage, output_name=folder.name)
        result = publish("snapshot")
        if status["exit_code"]:
            print("Preflight failed. Diagnostic snapshot:", result, flush=True)
            return status["exit_code"]
        audit_receipt = audit(repo, "origin", result, folder.name, rev)
        write(publication/"github_audit.json", audit_receipt)
        final = publish("audit_receipt")
        check = snapshot(repo, "origin", final, folder.name, ("publication/github_audit.json",))
        require(check.json("publication/github_audit.json") == audit_receipt, "Final audit readback differs")
        print("Verified GitHub result commit:", final, "\nReceipt: outputs/" + folder.name +
              "/publication/github_audit.json", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
