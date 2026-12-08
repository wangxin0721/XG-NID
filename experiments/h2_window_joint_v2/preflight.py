"""Run the v2 structural and full development-set checks in the foreground."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

import torch


BASE = "e6bb6bcdfda3923a7253c0002f1a348eb4b0f161"
HERE = Path(__file__).resolve().parent
FILES = ("h2_v2_model.py", "h2_v2_checks.py", "preflight.py")


def write(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


@torch.no_grad()
def validation_scores(heads, val):
    a1, a2 = (deepcopy(heads[n]).eval() for n in ("A1", "A2"))
    a1.readout.weight.copy_(torch.eye(8))
    a1.readout.bias.fill_(0.125)
    a2.load_state_dict(a1.state_dict())
    errors = {name: 0.0 for name in heads}
    disabled_error = 0.0
    with patch.object(a2, "window_interaction", side_effect=lambda u, v: torch.zeros_like(v)):
        for start in range(0, len(val.ids), 512):
            x, _ = val.batch(range(start, min(start + 512, len(val.ids))), "cpu")
            for name, head in heads.items():
                delta = (head(*x) - x[0]).abs().max().item()
                if delta != 0.0:
                    raise ValueError(f"{name} epoch-zero logits differ by {delta}")
                errors[name] = max(errors[name], delta)
            off = (a1(*x) - a2(*x)).abs().max().item()
            if off != 0.0:
                raise ValueError(f"Disabled A2 and active A1 scores differ by {off}")
            disabled_error = max(disabled_error, off)
    return {"samples": len(val.ids), "scores_per_arm": len(val.ids) * 8,
            "epoch_zero_max_abs_vs_Ordered": errors, "active_off_vs_A1_max_abs": disabled_error,
            "rtol": 0.0, "atol": 0.0}


@torch.no_grad()
def overhead(heads, train, val):
    x, _ = train.batch(range(512), "cpu")
    timings = {n: [] for n in heads}
    for i in range(24):
        for n in (("A1", "A2") if i % 2 == 0 else ("A2", "A1")):
            start = perf_counter_ns()
            heads[n](*x)
            ms = (perf_counter_ns() - start) * 1e-6
            if i >= 4:
                timings[n].append(ms)
    times = {n: median(values) for n, values in timings.items()}
    return {"extra_trainable_parameters": 0, "extra_per_window": {"scalar_products": 8,
            "scalar_gelu": 8, "scalar_additions": 8, "additional_segment_reductions": 0},
            "windows": {"train": int(train.lengths.sum()), "val": int(val.lengths.sum())},
            "forward_only_first_512_training_samples": {"device": "cpu", "threads": torch.get_num_threads(),
            "windows": int(x[-1].sum()), "warmups_per_arm": 4, "timed_per_arm": 20,
            "order": "alternating", "median_ms": times, "A2_minus_A1_ms": times["A2"] - times["A1"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path, help="Clean source checkout at e6bb6bc")
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    repo, base = args.repo.resolve(), args.base.resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base, text=True).strip()
    changed = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all",
                                       "--", "scripts", "src", "configs"], cwd=base)
    if head != BASE or changed:
        raise ValueError("Expected clean e6bb6bc source and configs")
    sys.path[:0] = [str(base / "src"), str(base / "scripts")]
    import torch_geometric
    import run_h2_window_joint as v1
    from h2_v2_model import WindowCorrectionV2
    from h2_v2_checks import structure_checks

    torch.set_num_threads(1)
    v1.raw.seed_all(42)
    root = repo / "outputs" / "h2_window_joint_v2"
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="preflight-", dir=root))
    print("Receipt directory:", run, flush=True)
    binding = {"protocol": "h2_window_joint_v2", "base_revision": head,
               "v2_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES},
               "utc": datetime.now(timezone.utc).isoformat(), "host": platform.node(),
               "python": platform.python_version(), "torch": str(torch.__version__),
               "pyg": torch_geometric.__version__, "settings": v1.SETTINGS, "ordered_seed": 42,
               "ordered_epoch": 191, "promotion": {"min_A2_minus_A1_pp": 0.05,
               "strict_A2_above_A0": True, "max_focus_drop_pp": 0.20, "focus_classes": list(v1.FOCUS)}}
    write(run / "protocol_lock.json", binding)
    heads = {n: WindowCorrectionV2(n) for n in v1.ARMS}
    synthetic = structure_checks(heads)
    synthetic["parameter_counts"] = {k: sum(p.numel() for p in m.parameters() if p.requires_grad)
                                     for k, m in heads.items()}
    if set(synthetic["parameter_counts"].values()) != {4728}:
        raise ValueError("Unexpected trainable parameter count")
    synthetic["base_revision"], synthetic["v2_sha256"] = head, binding["v2_sha256"]
    write(run / "synthetic.json", synthetic)
    print("Synthetic checks passed:", run / "synthetic.json", flush=True)
    if args.synthetic_only:
        return
    data = v1.inp.Inputs(repo, None, run)
    print("Verifying validation and training archives ...", flush=True)
    val, train = data.load("val"), data.load("train")
    checks = v1.preflight(heads, data, train, val, v1.SETTINGS, v1.evaluate, torch.device("cpu"))
    checks["validation_scores"] = validation_scores(heads, val)
    checks["independent_window_replay"] = data.verify_archived_windows(train)
    checks["overhead"] = overhead(heads, train, val)
    freeze = data.audit()
    if (freeze["before"] != freeze["after"] or sorted(freeze["dataset_partitions_opened"]) != ["train", "val"]
            or freeze["test_access"] or freeze["raw_graph_reads"]["test"] != 0):
        raise ValueError("Unexpected frozen state or dataset access")
    checks.update(freeze_and_access=freeze, ordered_and_split_source_lock=data.lock, structure=synthetic,
                  binding=binding, formal_updates=0, passed=True)
    write(run / "preflight.json", checks)
    print("Full v2 preflight passed:", run / "preflight.json", flush=True)


if __name__ == "__main__":
    main()
