"""Recompute consistency and gate decisions from an aggregate receipt. No dataset access."""
import json
from pathlib import Path
import re
import sys

from capture import DAYS, CLASSES
from prepare import implementation


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(receipt, revision):
    check(re.fullmatch("[a-f0-9]{40}", revision) and receipt["revision"] == revision, "source revision")
    s = receipt["summary"]
    mode = receipt["mode"]
    check(s["implementation"] == implementation() and s["classes"] == list(CLASSES)
          and s["mode"] == mode, "adapter or taxonomy changed")
    check((receipt["exit_code"], s["status"]) in ((0, "complete"), (2, "blocked")), "incomplete")
    days = set(s["inputs"])
    check(days == set(DAYS) if mode != "pilot" else len(days) == 1 and days <= set(DAYS), "capture scope")
    check(all(row["pcap_bytes"] >= 24 and row["columns"] >= 11 for row in s["inputs"].values()), "headers")
    if mode == "inventory":
        check(not s["days"] and not receipt["exit_code"], "inventory")
        return "headers only"
    check(set(s["days"]) == days, "summary days")
    total = [0]*len(CLASSES)
    matched = [0]*len(CLASSES)
    reasons = set()
    for day, row in s["days"].items():
        check(all(isinstance(v, int) and v >= 0 for v in row.values()), "negative count")
        hits, eligible = 0, 0
        for i in range(len(CLASSES)):
            a, b = row.get(f"eligible_{i}", 0), row.get(f"matched_{i}", 0)
            check(a >= b, "invalid match count")
            total[i] += a
            matched[i] += b
            hits += b
            eligible += a
        check(row["csv"] == eligible + row.get("unsupported_protocol", 0) + row.get("attempted", 0)
              == sum(v for k, v in row.items() if k.startswith("source_")), "label accounting")
        if mode == "pilot":
            check(max(row["csv"], row.get("frames", 0)) <= 10000 and hits == s["provisional_matches"]
                  and not receipt["exit_code"], "pilot bounds")
            return "provisional only"
        missing = sum(row.get(k, 0) for k in ("no_packets", "count_mismatch", "time_mismatch", "overlap"))
        check(hits + missing == eligible, "join accounting")
        if eligible == 0 or hits/eligible < .90:
            reasons.add("coverage_" + day)
    for i, n in enumerate(total):
        if not n or matched[i]/n < .90:
            reasons.add(f"coverage_family_{i}")
    n = sum(matched)
    if not sum(total) or n/sum(total) < .95:
        reasons.add("coverage_overall")
    if mode == "lock":
        failures = set(s.get("blocked", []))
        check(reasons == failures - {"missing_family_in_partition"}, "coverage decision")
        check(bool(failures) == bool(receipt["exit_code"]), "exit status")
        if failures:
            check("lock_sha" not in s, "blocked run wrote lock")
            return "blocked " + str(sorted(failures))
        sizes = s["groups"]["sizes"]
        for k in ("train", "val"):
            hist = s["groups"]["dev_support"][k]
            check(len(hist) == len(CLASSES) and sum(hist.values()) == sizes[k], "dev support")
    else:
        check(mode == "materialize" and not reasons and not receipt["exit_code"], "materialization")
        sizes = s["counts"]
        check(set(s["artifacts"]) == {"train.jsonl.gz", "val.jsonl.gz"}, "unexpected artifact")
    field = "lock_sha" if mode == "lock" else "ready_sha"
    fields = {k: v for k, v in s.items() if k not in ("status", field)}
    from hashlib import sha256
    check(sha256((json.dumps(fields, indent=2, sort_keys=True)+"\n").encode()).hexdigest()
          == s[field], "manifest checksum")
    check(set(sizes) == {"train", "val", "sealed"} and sum(sizes.values()) == n, "split accounting")
    return f"matched {n}/{sum(total)} lock {s['lock_sha']}"


if __name__ == "__main__":
    print(verify(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), sys.argv[2]))
