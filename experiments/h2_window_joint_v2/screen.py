"""Run the locked v2 screen and verify metrics from its GitHub snapshot."""
import argparse
import gzip
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import traceback

import torch
from filelock import FileLock

from github_preflight import audit as audit_preflight, require, write
from h2_v2_model import WindowCorrectionV2
from class_candidate_evidence import snapshot
from launch_representation_diagnosis import publish_snapshot
import run_h2_window_joint as v1
from sync_server_outputs import lfs_environment

CODE = Path(__file__).resolve().parents[2]
OUTPUT = "h2_window_joint_v2_screen"
PREFLIGHT = "b3248e80d1fa012bf2f35bdb0cfb41762ac458e9"
PREFLIGHT_CODE = "a31a28bf8e4fd6ea7b1484b308a76ae41934b7c2"
PREFLIGHT_FOLDER = "h2_window_joint_v2_preflight_09g9_qq7"
ARCHIVE = v1.inp.preflight.archive
SETTINGS = v1.SETTINGS
DIRECTIONS = (("Benign", "Spoofing"), ("Spoofing", "Benign"),
              ("WebBased", "Recon"), ("Recon", "WebBased"))


def approved_preflight(repo, revision):
    view = snapshot(repo, "origin", PREFLIGHT, PREFLIGHT_FOLDER,
                    ("preflight.json", "publication/github_audit.json"))
    receipt = view.json("publication/github_audit.json")
    original = audit_preflight(repo, "origin", receipt["result_commit"], PREFLIGHT_FOLDER, PREFLIGHT_CODE)
    require(receipt == original and receipt["receipt_sha256"]["preflight.json"] ==
            view.verified["preflight.json"]["sha256"], "Server preflight readback differs")
    preflight = view.json("preflight.json")
    require(preflight["binding"]["settings"] == SETTINGS, "Preflight settings differ")
    for name in preflight["binding"]["v2_sha256"]:
        path = "experiments/h2_window_joint_v2/" + name
        committed = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=repo)
        require(committed == subprocess.check_output(["git", "show", f"{PREFLIGHT_CODE}:{path}"], cwd=repo),
                "Screen implementation differs from preflight: " + name)
    return preflight


def detailed_results(rows, history):
    labels = v1.screen.metrics.LABELS
    buckets = ((0, "zero"), (1, "one"), (2, "multiple"))
    selected = {}
    for number, bucket in buckets:
        subset = [row for row in rows if min(row["valid_windows"], 2) == number]
        selected[bucket] = {}
        for src, dst in DIRECTIONS:
            i, j = labels.index(src), labels.index(dst)
            selected[bucket][src + " → " + dst] = {
                arm: sum(row["label"] == i and row["predictions"][arm] == j for row in subset)
                for arm in v1.NAMES}
    return {"last_epoch": history[-1]["epoch"], "last_validation": history[-1]["validation"],
            "selected_directional_errors_by_windows": selected}


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def train(repo, out, revision):
    preflight = approved_preflight(repo, revision)
    v1.raw.seed_all(42)
    device = torch.device("cpu")
    data = v1.inp.Inputs(repo, None, out)
    val, training = data.load("val"), data.load("train")
    require(data.audit() == preflight["freeze_and_access"] and data.lock == preflight["ordered_and_split_source_lock"],
            "Current inputs differ from audited server preflight")
    heads = {name: WindowCorrectionV2(name) for name in v1.ARMS}
    v1.preflight(heads, data, training, val, SETTINGS, v1.evaluate, device)
    binding = {"code_revision": revision, "preflight_commit": PREFLIGHT, "inputs": data.sources,
               "ordered": data.lock, "frozen": data.before, "settings": SETTINGS,
               "device": str(device), "torch": str(torch.__version__)}
    v1.inp.sources.immutable(out / "protocol_lock.json", binding)
    print("Audited inputs matched. Starting paired screen or restoring recovery.", flush=True)
    v1.fit(out, heads, data, training, val, device, binding)


def finalize(out):
    rows = read_rows(out / "selected_validation.jsonl.gz")
    history = v1.raw.read(out / "history.json")
    details = detailed_results(rows, history)
    write(out / "detailed_results.json", details)
    report = out / "detailed_results.md"
    lines = ["# 第 30 轮与入选检查点分层结果", "", "## 第 30 轮",
             "", "|组|验证 Macro-F1 %|", "|---|---:|"]
    for arm, metric in details["last_validation"].items():
        lines.append(f"|{arm}|{metric['macro_f1'] * 100:.9f}|")
    lines.extend(["", "## 入选检查点的分窗口数错分", "",
                  "|窗口数|错分方向|A0|A1|A2|", "|---|---|---:|---:|---:|"])
    for bucket, directions in details["selected_directional_errors_by_windows"].items():
        for direction, values in directions.items():
            lines.append(f"|{bucket}|{direction}|{values['A0']}|{values['A1']}|{values['A2']}|")
    partial = report.with_suffix(".partial")
    partial.write_text("\n".join(lines) + "\n", encoding="utf-8")
    partial.replace(report)
    ARCHIVE.seal(out)


def audit_screen(repo, commit, revision):
    manifest_path = "screen/artifact_manifest.json"
    meta = snapshot(repo, "origin", commit, OUTPUT, (manifest_path,))
    manifest = meta.json(manifest_path)["files_sha256"]
    view = snapshot(repo, "origin", commit, OUTPUT, tuple("screen/" + name for name in manifest))
    require(all(view.verified["screen/" + name]["sha256"] == digest for name, digest in manifest.items()),
            "Uploaded artifact seal differs")
    def saved(name):
        return view.json("screen/" + name)
    binding = saved("protocol_lock.json")
    verification = saved("final_verification.json")
    require(binding["code_revision"] == revision and binding["preflight_commit"] == PREFLIGHT
            and verification["passed"] and verification["updates_per_arm"] == 6330
            and verification["freeze_and_access"]["test_access"] is False and
            verification["freeze_and_access"]["before"] == verification["freeze_and_access"]["after"],
            "Uploaded protocol or scope differs")
    history = saved("history.json")
    rows = view.rows("screen/selected_validation.jsonl.gz")
    def identity(row):
        return row["sample_id"], row["label"], row["valid_windows"], row["predictions"]["A0"]
    cohort = [identity(row) for row in rows]
    require(len(cohort) == 13446 and len({row[0] for row in cohort}) == 13446
            and [entry["epoch"] for entry in history] == list(range(31)), "Incomplete validation history")
    best = {arm: max(history, key=lambda row: row["validation"][arm]["macro_f1"])["epoch"]
            for arm in v1.NAMES}
    require(best["A0"] == 0 and best == verification["best_replayed"], "Selected epochs differ")
    for entry in history:
        epoch = entry["epoch"]
        archived = view.rows(f"screen/epochs/{epoch:02d}.jsonl.gz")
        require([identity(row) for row in archived] == cohort and
                entry["cumulative_updates_per_arm"] == epoch * 211, "Epoch cohort or budget differs")
        for arm in v1.NAMES:
            require(v1.screen.measurement(archived, arm) == entry["validation"][arm], "Epoch metrics differ")
            require(all(row["predictions"][arm] == row["predictions"]["A0"]
                        for row in archived if epoch == 0 or row["valid_windows"] == 0), "Fallback differs")
            if epoch == best[arm]:
                require([r["predictions"][arm] for r in archived] == [r["predictions"][arm] for r in rows],
                        "Selected predictions differ")
    with tempfile.TemporaryDirectory(dir=repo/"tmp") as folder:
        check = Path(folder)
        v1.results(rows, check, best)
        summary = v1.raw.read(check/"summary.json")
        require(summary == saved("summary.json"), "Recomputed summary differs")
        for after, before in v1.PAIRS:
            name = f"{after}-{before}.changes.jsonl.gz"
            require(read_rows(check/name) == view.rows("screen/" + name), "Paired changes differ")
    require(detailed_results(rows, history) == saved("detailed_results.json"), "Detailed report differs")
    return {"passed": True, "code_revision": revision, "result_commit": commit, "preflight_commit": PREFLIGHT,
            "epoch_rows_recomputed": len(history), "samples": len(rows), "updates_per_arm": 6330,
            "best_epochs": best, "A2_minus_A1_pp": summary["paired"]["A2-A1"]["macro_f1_pp"],
            "recommend_replication_only": summary["recommend_replication_only"], "test_access": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--publish-only", action="store_true")
    args = parser.parse_args()
    repo, revision = args.repo.resolve(), args.revision
    root = repo / "outputs" / OUTPUT
    output, receipts = root / "screen", root / "publication"
    with FileLock(str(repo / "tmp" / (OUTPUT + ".lock")), timeout=0):
        output.mkdir(parents=True, exist_ok=True)
        receipts.mkdir(exist_ok=True)
        torch.set_num_threads(1)
        remote = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=repo, text=True).strip()
        env = lfs_environment(repo)
        def publish(stage):
            return publish_snapshot(CODE, repo, receipts, env, remote, stage, output_name=OUTPUT)
        def interrupt(signum, frame):
            raise InterruptedError("Signal " + str(signum))
        handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            complete = (output/"artifact_manifest.json").is_file()
            require(complete or not args.publish_only, "No completed screen to publish")
            if complete:
                ARCHIVE.verify_sealed(output)
                require(v1.raw.read(output/"protocol_lock.json")["code_revision"] == revision, "Revision differs")
            else:
                train(repo, output, revision)
            sealed = v1.raw.read(output/"artifact_manifest.json")["files_sha256"]
            if "detailed_results.json" not in sealed:
                finalize(output)
        except BaseException:
            (receipts/"failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
            publish("interrupted")
            raise
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        commit = publish("snapshot")
        audit = audit_screen(repo, commit, revision)
        write(receipts/"github_audit.json", audit)
        final = publish("audit_receipt")
        view = snapshot(repo, "origin", final, OUTPUT, ("publication/github_audit.json",))
        require(view.json("publication/github_audit.json") == audit, "Audit receipt readback differs")
        print("Verified GitHub result commit:", final, flush=True)


if __name__ == "__main__":
    main()
