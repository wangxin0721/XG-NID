"""Two isolated entry points: HEAD-only preflight, explicit resource-window acquisition."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time

from processing import DAYS, labels, process_day, run_tool, validate_file
from transfer import Invalid, acquire, error_code, probe, request, require, sha

SOURCE = Path(__file__).with_name("sources.json")
GIB = 1024**3
RESERVE = 10*GIB
PROGRAMS = ("pcapfix", "reordercap")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temp = path.with_name("." + path.name + ".tmp")
    require(not temp.is_symlink(), "temp_symlink")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def plan(manifest):
    z = manifest["labels"]
    items = [dict(z, urls=[z["url"]])]
    for item in manifest["pcaps"]:
        items.append(dict(item, urls=[base+item["name"] for base in manifest["pcap_bases"]]))
    require(len(items) == 6 and {day_of(p) for p in items[1:]} == set(DAYS), "source_list")
    return items


def day_of(spec):
    return spec["name"].split("-")[0].lower()


@contextmanager
def exclusive(base):
    # POSIX flock survives neither process death nor a reboot. The lock file itself is permanent.
    if os.name == "nt":
        import msvcrt
    else:
        import fcntl
    with (base / ".acquire.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Invalid("another_run_active") from exc
        yield


def disk_plan(root, items):
    # Allow for raw, worst-case repaired and sorted captures, 12 GiB CSV and a safety margin.
    need = items[0]["size"] + 12*GIB + RESERVE
    need += 3 * sum(s["size"] for s in items[1:])
    for folder in ("raw", "repaired", "staging", "paired"):
        d = root / folder
        if d.exists():
            require(d.is_dir() and not d.is_symlink() and d.stat().st_dev == root.stat().st_dev,
                    "nonlocal_data_directory")
            for p in d.iterdir():
                require(not p.is_symlink(), "unexpected_symlink")
                if p.is_file() and p.name.endswith((".pcap", ".part", ".zip", ".csv")):
                    need -= min(p.stat().st_size, getattr(p.stat(), "st_blocks", p.stat().st_size)*512)
    return {"required": max(need, RESERVE), "free": shutil.disk_usage(root).free}


def tools_on_path():
    return {k: shutil.which(k) for k in PROGRAMS}


def files_in_bundle(folder, state):
    expected = dict(state["labels"]["csv"])
    expected.update({day+".pcap": state["days"][day]["sorted"]["sha256"] for day in DAYS})
    require(set(p.name for p in folder.iterdir()) == set(expected), "unexpected_bundle_files")
    for name, digest in expected.items():
        p = folder / name
        require(not p.is_symlink() and p.is_file() and sha(p) == digest, "changed_bundle")
    return fingerprint(expected)


def execute(mode, base, run, revision, *, manifest=None, opener=request, runner=run_tool,
            tools=None, disk=disk_plan, pin=None, pause=time.sleep):
    manifest = load(SOURCE) if manifest is None else manifest
    items = plan(manifest)
    root = base / "data"
    gate = root / "preflight.json"
    state_file = root / "state.json"
    report = dict(mode=mode, revision=revision, manifest=fingerprint(manifest), status="running",
                  stage="start", pins_supplied=bool(pin), python=sys.version.split()[0])
    summary = run / "summary.json"

    def save():
        write(summary, report)

    def step(stage, **info):
        report.update(stage=stage, progress=info)
        save()
        print(stage, report.get("current", ""), json.dumps(info), flush=True)

    def event(stage, n, attempt, mirror=0, reason=None):
        step(stage, bytes=n, attempt=attempt, mirror=mirror, reason=reason)

    try:
        require(mode in ("preflight", "download"), "mode")
        require(sys.version_info >= (3, 10), "python_3_10_required")
        require(not pin or re.fullmatch("[0-9a-f]{64}", pin), "bad_label_pin")
        with exclusive(base):
            require(not root.is_symlink(), "data_symlink")
            identity = root / "owner.json"
            if mode == "preflight" and not root.exists():
                root.mkdir()
                write(identity, {"purpose": "cicids17-acquisition-v1"})
            require(identity.is_file() and load(identity) == {"purpose": "cicids17-acquisition-v1"},
                    "preflight_or_empty_dedicated_root_required")
            if mode == "preflight":
                write(gate, {"ok": False})
            devices = tools_on_path() if tools is None else tools
            hashes = {k: sha(Path(v)) if v else None for k, v in devices.items()}
            report["tools"] = hashes
            binding = fingerprint([revision, report["manifest"], hashes, pin, str(root.resolve())])
            report["binding"] = binding
            space = report["disk"] = disk(root, items)
            def guard_space():
                current = disk(root, items)
                require(current["free"] >= current["required"], "insufficient_space")

            if mode == "preflight":
                observations = report["heads"] = {}
                issues = report["issues"] = [k+"_missing" for k in PROGRAMS if not hashes.get(k)]
                if state_file.exists() and load(state_file)["binding"] != binding:
                    issues.append("state_binding_changed")
                if space["free"] < space["required"]:
                    issues.append("disk_space")
                for item in items:
                    report["current"] = item["name"]
                    step("head")
                    result = observations[item["name"]] = probe(item, opener)
                    print("HEAD", item["name"], result, flush=True)
                    if not any(r["ok"] for r in result):
                        issues.append(item["name"]+"_unavailable")
                report["status"] = "blocked" if issues else "complete"
                report["stage"] = "preflight"
                save()
                if not issues:
                    write(gate, {"ok": True, "binding": binding, "preflight": fingerprint(report)})
                print("preflight", report["status"], issues, space, flush=True)
                return 2 if issues else 0

            require(gate.is_file(), "missing_preflight")
            passed = load(gate)
            require(passed.get("ok") and passed.get("binding") == binding, "repeat_preflight")
            report["preflight"] = passed["preflight"]
            require(space["free"] >= space["required"], "insufficient_space")
            state = load(state_file) if state_file.exists() else {"binding": binding, "days": {}}
            require(state["binding"] == binding, "different_acquisition_use_new_root")
            report["state"] = state

            def transfer_event(stage, *args):
                if stage == "download":
                    guard_space()
                event(stage, *args)

            def checkpoint():
                write(state_file, state)
                save()

            raw, staging, paired = root / "raw", root / "staging", root / "paired"
            if paired.exists():
                step("verify_published")
                require(state.get("bundle") == files_in_bundle(paired, state), "bundle_mismatch")
                for item in items:
                    validate_file(raw / item["name"], dict(item, sha256=item.get("sha256") or
                                                          state["labels"]["sha256"]))
            else:
                for folder in (raw, staging, root / "repaired"):
                    folder.mkdir(exist_ok=True)
                zip_spec = dict(items[0], sha256=pin or state.get("labels", {}).get("sha256"))
                report["current"] = zip_spec["name"]
                state["labels"] = acquire(zip_spec, raw / zip_spec["name"],
                                          lambda p: labels(p, zip_spec, staging),
                                          transfer_event, opener, pause)
                checkpoint()
                for item in items[1:]:
                    report["current"] = item["name"]
                    day = day_of(item)
                    path = raw / item["name"]
                    record = state["days"].setdefault(day, {})
                    record["source_sha256"] = acquire(item, path, lambda p: validate_file(p, item),
                                                      transfer_event, opener, pause)
                    checkpoint()
                    guard_space()
                    process_day(day, path, root, staging, record, devices, run, step, checkpoint, runner)
                step("verify_bundle")
                state["bundle"] = files_in_bundle(staging, state)
                checkpoint()
                require(not paired.exists(), "existing_paired")
                staging.rename(paired)
            report.update(status="complete", stage="paired")
            save()
            print("READY", paired, state["bundle"], flush=True)
            return 0
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=error_code(exc))
        save()
        print(report["status"], report["stage"], report["error"], file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


def main():
    def interrupt(*_):
        raise KeyboardInterrupt

    for signum in ("SIGTERM", "SIGINT", "SIGHUP"):
        if hasattr(signal, signum):
            signal.signal(getattr(signal, signum), interrupt)
    mode, base, run, revision, *flags = sys.argv[1:]
    require((mode == "preflight" and not flags) or
            (mode == "download" and flags == ["--offline-window"]), "explicit_offline_window_required")
    return execute(mode, Path(base), Path(run), revision, pin=os.environ.get("C17_LABEL_SHA256") or None)


if __name__ == "__main__":
    raise SystemExit(main())
