"""Offline preparation only. Never fetch, fit, score or export held-out graphs."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile

from capture import CLASSES, DAYS, csv_header, digest, header, join, load_index
from graphs import fingerprint, model_inputs
from partition import PARTS, create, partition

VERSION = "F82-C17-v1"
LIMIT = 10000


def save(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def implementation():
    return {n: sha(Path(__file__).with_name(n)) for n in
            ("prepare.py", "capture.py", "partition.py", "graphs.py")}


def pair(raw, day):
    return raw / (day + ".pcap"), raw / (day + ".csv")


def inspect(raw, days, full=False):
    result, seen = {}, set()
    for day in days:
        pc, csv_path = pair(raw, day)
        with pc.open("rb") as f:
            _, scale, snap = header(f)
        with csv_path.open("rb") as f:
            row = f.readline(16385)
            if len(row) > 16384 or not row.endswith(b"\n"):
                raise ValueError("Missing or oversized CSV header")
            names = csv_header(next(csv.reader([row.decode("utf-8-sig")])))
        result[day] = dict(pcap_bytes=pc.stat().st_size, csv_bytes=csv_path.stat().st_size,
                           sub_us=scale, snaplen=snap, columns=len(names), header_sha=digest(row))
        if full:
            for name, path in (("pcap", pc), ("csv", csv_path)):
                file_hash = sha(path)
                if file_hash in seen:
                    raise ValueError("Repeated source file")
                seen.add(file_hash)
                result[day][name+"_sha"] = file_hash
    return result


def scan(db, raw, day, stats, limit=None):
    pc, labels = pair(raw, day)
    load_index(db, labels, day, stats, limit)
    for flow in join(db, pc, stats, limit):
        x = model_inputs(flow)
        fp = fingerprint(x)
        sid = digest(f"c17v1/{day}/{flow.line}/{flow.start}/{flow.stop}/{flow.y}/{fp}".encode()
                     + flow.key)
        yield sid, digest(flow.key), fp, flow.y, x


def gates(all_days):
    problems = []
    total = Counter()
    for day, stats in all_days.items():
        total.update(stats)
        eligible = sum(stats[f"eligible_{y}"] for y in range(len(CLASSES)))
        matched = sum(stats[f"matched_{y}"] for y in range(len(CLASSES)))
        if not eligible or matched*100 < 90*eligible:
            problems.append("coverage_" + day)
    eligible = matched = 0
    for y in range(len(CLASSES)):
        a, b = total[f"eligible_{y}"], total[f"matched_{y}"]
        if not a or b*100 < 90*a:
            problems.append(f"coverage_family_{y}")
        eligible += a
        matched += b
    if not eligible or matched*100 < 95*eligible:
        problems.append("coverage_overall")
    return problems


def lock(db, raw, out, report):
    create(db)
    for day in DAYS:
        stats = report["days"][day] = Counter()
        db.executemany("INSERT INTO samples(sid,tuple_hash,fp,y) VALUES (?,?,?,?)",
                       (row[:4] for row in scan(db, raw, day, stats)))
        db.commit()
    failures = report["blocked"] = gates(report["days"])
    if failures:
        return
    report["groups"] = partition(db)
    if db.execute("SELECT count(*) FROM (SELECT part,y FROM split GROUP BY part,y)").fetchone()[0] != 3*len(CLASSES):
        failures.append("missing_family_in_partition")
        return
    if report["inputs"] != inspect(raw, DAYS, full=True):
        raise ValueError("Source files changed during lock")
    path = out / "members.tsv"
    with path.open("x", encoding="ascii", newline="\n") as f:
        for sid, gid, part in db.execute("SELECT sid,gid,part FROM split ORDER BY sid"):
            f.write(f"{sid}\t{gid}\t{part}\n")
    report["members_sha"] = sha(path)
    save(out / "lock.json", report)
    report["lock_sha"] = sha(out / "lock.json")


def read_lock(db, previous, pin, report):
    config = previous / "lock.json"
    if sha(config) != pin:
        raise ValueError("Lock digest mismatch")
    meta = json.loads(config.read_text(encoding="utf-8"))
    if meta["mode"] != "lock" or meta["blocked"] or any(meta[k] != report[k]
            for k in ("version", "implementation", "classes", "inputs")):
        raise ValueError("Lock or inputs changed")
    path = previous / "members.tsv"
    if sha(path) != meta["members_sha"]:
        raise ValueError("Membership changed")
    db.execute("CREATE TABLE members(sid TEXT PRIMARY KEY, gid, part)")
    with path.open(encoding="ascii") as f:
        db.executemany("INSERT INTO members VALUES (?,?,?)", csv.reader(f, delimiter="\t"))
    if sha(path) != meta["members_sha"]:
        raise ValueError("Membership changed during import")
    report["lock_sha"] = pin


@contextmanager
def compressed(path):
    with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        with io.TextIOWrapper(stream, encoding="ascii", newline="\n") as text:
            yield text


def materialize(db, raw, out, report):
    counts = Counter()
    with compressed(out / "train.jsonl.gz") as train, compressed(out / "val.jsonl.gz") as val:
        for day in DAYS:
            stats = report["days"][day] = Counter()
            for sid, _, _, y, x in scan(db, raw, day, stats):
                row = db.execute("SELECT gid,part FROM members WHERE sid=?", (sid,)).fetchone()
                if not row or row[1] not in PARTS:
                    raise ValueError("Unrecognized or replayed sample")
                gid, part = row
                db.execute("DELETE FROM members WHERE sid=?", (sid,))
                counts[part] += 1
                if part == "sealed":
                    continue
                dest = train if part == "train" else val
                dest.write(json.dumps(dict(id=sid, group=gid, x=x, y=y), separators=(",", ":")) + "\n")
            db.commit()
    if db.execute("SELECT 1 FROM members LIMIT 1").fetchone() or report["inputs"] != inspect(raw, DAYS, True):
        raise ValueError("Incomplete replay or changed inputs")
    report["counts"] = counts
    report["artifacts"] = {name: sha(out / name) for name in ("train.jsonl.gz", "val.jsonl.gz")}
    save(out / "ready.json", report)
    report["ready_sha"] = sha(out / "ready.json")


def development(out, part, ready_sha, lock_sha):
    """Use externally audited digests. Both tree and graph methods consume the same rows."""
    if part not in ("train", "val"):
        raise ValueError("Development splits only")
    meta = out / "ready.json"
    if sha(meta) != ready_sha:
        raise ValueError("Ready manifest mismatch")
    ready = json.loads(meta.read_text(encoding="utf-8"))
    path = out / (part + ".jsonl.gz")
    if (ready["lock_sha"] != lock_sha or ready["implementation"] != implementation()
            or ready["version"] != VERSION or sha(path) != ready["artifacts"][path.name]):
        raise ValueError("Input or implementation mismatch")
    count = 0
    with gzip.open(path, "rt", encoding="ascii") as f:
        for line in f:
            count += 1
            yield json.loads(line)
    if count != ready["counts"][part]:
        raise ValueError("Incomplete stream")


def run(mode, raw, out, day=None, previous=None, pin=None):
    if mode not in ("inventory", "pilot", "lock", "materialize"):
        raise ValueError("Unknown stage")
    if (mode == "pilot") != (day in DAYS) or (mode == "materialize") != bool(previous and pin):
        raise ValueError("pilot requires --day and materialize requires --lock-dir and --pin")
    if out.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Keep outputs outside the source directory")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(mode=mode, version=VERSION, classes=list(CLASSES), implementation=implementation(), days={})
    try:
        report["inputs"] = inspect(raw, [day] if day else DAYS, mode in ("lock", "materialize"))
        if mode != "inventory":
            with tempfile.TemporaryDirectory(dir=out) as scratch, \
                    closing(sqlite3.connect(Path(scratch) / "index.db")) as db:
                db.execute("PRAGMA temp_store=FILE")
                if mode == "pilot":
                    stats = report["days"][day] = Counter()
                    report["provisional_matches"] = sum(1 for _ in scan(db, raw, day, stats, LIMIT))
                    report["limit_each"] = LIMIT
                elif mode == "lock":
                    lock(db, raw, out, report)
                else:
                    read_lock(db, previous, pin, report)
                    materialize(db, raw, out, report)
        report["status"] = "blocked" if report.get("blocked") else "complete"
    except BaseException as exc:
        report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      exception=type(exc).__name__)
        raise
    finally:
        save(out / "summary.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inventory", "pilot", "lock", "materialize"])
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--day", choices=DAYS)
    p.add_argument("--lock-dir", type=Path)
    p.add_argument("--pin")
    p.add_argument("--offline-window", action="store_true")
    args = p.parse_args()
    if args.mode in ("lock", "materialize") and not args.offline_window:
        p.error("Full read requires a separate idle window and --offline-window")
    report = run(args.mode, args.raw, args.out, args.day, args.lock_dir, args.pin)
    print(json.dumps(report, sort_keys=True))
    if report["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
