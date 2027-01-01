"""Validate the five daily CSVs and prepare classic, time-ordered Ethernet captures."""
import csv
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capture import DAYS, csv_header, header
from transfer import Invalid, MIB, require, sha, quarantine


def validate_file(path, spec):
    require(path.stat().st_size == spec["size"], "size_mismatch")
    fingerprint = sha(path)
    if spec.get("sha256"):
        require(fingerprint == spec["sha256"], "sha256_mismatch")
    return fingerprint


def labels(path, spec, target=None):
    fingerprint = validate_file(path, spec)
    files = {}
    expected = {day + ".csv" for day in DAYS}
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            require(len(names) == 5 and set(names) == expected, "zip_members")
            require(sum(x.file_size for x in archive.infolist()) <= 12*1024**3, "zip_limit")
            for name in sorted(expected):
                with archive.open(name) as f:
                    first = f.readline(16385)
                    require(first.endswith(b"\n") and len(first) <= 16384, "csv_header")
                    columns = csv_header(next(csv.reader([first.decode("utf-8-sig")])))
                    require(len(columns) == 91, "csv_schema")
                    digest = hashlib.sha256(first)
                    # Read through EOF so zipfile verifies every member CRC.
                    for chunk in iter(lambda: f.read(MIB), b""):
                        digest.update(chunk)
                    require(archive.getinfo(name).file_size > len(first), "empty_csv")
                    files[name] = digest.hexdigest()
            if target:
                for name, checksum in files.items():
                    final = target / name
                    require(not final.is_symlink(), "csv_symlink")
                    if final.exists() and sha(final) == checksum:
                        continue
                    temp = target / (name + ".partial")
                    require(not temp.is_symlink(), "csv_symlink")
                    with archive.open(name) as src, temp.open("wb") as out:
                        for chunk in iter(lambda: src.read(MIB), b""):
                            out.write(chunk)
                    require(sha(temp) == checksum, "csv_write_mismatch")
                    os.replace(temp, final)
    except Invalid:
        raise
    except (zipfile.BadZipFile, zlib.error, ValueError, csv.Error, EOFError) as exc:
        raise Invalid("bad_zip_or_csv") from exc
    return {"sha256": fingerprint, "csv": files}


def scan(path, ordered):
    """Verify frame boundaries and compute an order-independent sum of per-frame digests."""
    count, total, last, bag = 0, 0, -1, 0
    digest = hashlib.sha256()
    with path.open("rb") as f:
        record, scale, snap = header(f)
        f.seek(0)
        digest.update(f.read(24))
        while True:
            block = f.read(16)
            if not block:
                break
            require(len(block) == 16, "short_frame_header")
            sec, frac, size, wire = record.unpack(block)
            require(frac < scale*1000000 and 0 < size <= min(snap, wire), "invalid_frame")
            ns = sec*1000000000 + frac*(1000//scale)
            require(not ordered or ns >= last, "unsorted_output")
            last = ns
            frame = f.read(size)
            require(len(frame) == size, "truncated_frame")
            digest.update(block)
            digest.update(frame)
            packet = hashlib.sha256(struct.pack("!QII", ns, size, wire))
            packet.update(frame)
            bag += int.from_bytes(packet.digest(), "big")
            count += 1
            total += size
    require(count > 0, "empty_capture")
    return {"sha256": digest.hexdigest(), "frames": count, "payload_bytes_on_disk": total,
            "frame_sum": f"{bag % (1 << 256):064x}"}


def same_frames(before, after):
    return all(before[k] == after[k] for k in ("frames", "payload_bytes_on_disk", "frame_sum"))


def run_tool(cmd, log):
    with log.open("wb") as f:
        child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        try:
            return child.wait()
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise


def prepare_temp(path):
    require(not path.is_symlink(), "partial_symlink")
    if path.exists():
        # Only an unpublished, interrupted work file in the owned acquisition directory.
        path.unlink()


def repair(raw, fixed, tool, log, runner=run_tool):
    temp = fixed.with_suffix(".fixing.pcap")
    prepare_temp(temp)
    rc = runner([tool, "-o", str(temp), str(raw)], log)
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 16384))
        tail = f.read().lower()
    require(rc in (0, 1) and b"failed" not in tail and b"unknown error" not in tail, "pcapfix_error")
    if not temp.exists():
        require(rc == 0 and (b"nothing to fix" in tail or b"nothing to repair" in tail),
                "pcapfix_unconfirmed_clean")
        return raw, {"repaired": False, "exit": rc, **scan(raw, False)}
    # Old versions document rc=1 for a repair. Current upstream can also return 0.
    require(b"success" in tail and b"fixed" in tail, "pcapfix_unconfirmed_repair")
    result = {"repaired": True, "exit": rc, **scan(temp, False)}
    os.replace(temp, fixed)
    return fixed, result


def process_day(day, raw, root, folder, record, tools, logdir, step, checkpoint, runner=run_tool):
    fixed = root / "repaired" / (day + ".pcap")
    final = folder / (day + ".pcap")
    require(not fixed.is_symlink() and not final.is_symlink(), "capture_symlink")
    step("repair")
    previous = record.get("fix")
    chosen = fixed if previous and previous["repaired"] else raw
    if not previous or not chosen.exists() or sha(chosen) != previous["sha256"]:
        if fixed.exists():
            quarantine(fixed)
        record.pop("sorted", None)
        record.pop("fix", None)
        chosen, previous = repair(raw, fixed, tools["pcapfix"], logdir / (day + ".fix.log"), runner)
        record["fix"] = previous
        checkpoint()
    step("sort")
    if record.get("sorted") and final.exists() and sha(final) == record["sorted"]["sha256"]:
        require(same_frames(previous, record["sorted"]), "checkpoint_mismatch")
        return
    if final.exists():
        quarantine(final)
    record.pop("sorted", None)
    temp = root / "repaired" / (day + ".sorting.pcap")
    prepare_temp(temp)
    rc = runner([tools["reordercap"], str(chosen), str(temp)], logdir / (day + ".sort.log"))
    require(rc == 0 and temp.is_file(), "reordercap_error")
    step("verify_order")
    result = scan(temp, True)
    require(same_frames(previous, result), "reorder_changed_frames")
    os.replace(temp, final)
    record["sorted"] = result
    checkpoint()
