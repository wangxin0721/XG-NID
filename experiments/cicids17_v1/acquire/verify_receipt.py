"""Independent GitHub receipt audit. Does not open data files or contact the network."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    value = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(value).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def validate(receipt, revision, manifest, preflight=None, label_sha=None):
    check(re.fullmatch("[a-f0-9]{40}", revision) and revision == receipt["revision"], "wrong revision")
    s = receipt["summary"]
    mode = receipt["mode"]
    check(s["mode"] == mode and s["revision"] == revision and s["manifest"] == digest(manifest), "identity")
    check(receipt["exit_code"] == 0 and s["status"] == "complete", "not successful")
    check(s["disk"]["free"] >= s["disk"]["required"] > 0, "insufficient space")
    check(set(s["tools"]) == {"pcapfix", "reordercap"} and all(is_hash(x) for x in s["tools"].values()),
          "tools unavailable")
    specs = [manifest["labels"], *manifest["pcaps"]]
    if mode == "preflight":
        check(not s["issues"] and s["stage"] == "preflight", "blocked")
        check(set(s["heads"]) == {item["name"] for item in specs}, "wrong endpoint set")
        for item in specs:
            results = s["heads"][item["name"]]
            check(len(results) == (1 if "url" in item else 2), "missing mirror")
            check(any(r["ok"] and r["bytes"] == item["size"] for r in results), "no usable endpoint")
        return {"preflight": digest(s), "source_bytes": sum(item["size"] for item in specs)}
    check(mode == "download" and s["stage"] == "paired" and preflight is not None, "need preflight")
    check(preflight["mode"] == "preflight", "expected preflight receipt")
    expected = validate(preflight, revision, manifest)["preflight"]
    check(s["preflight"] == expected and s["binding"] == preflight["summary"]["binding"]
          and s["tools"] == preflight["summary"]["tools"], "unrelated preflight")
    state = s["state"]
    check(state["binding"] == s["binding"], "checkpoint provenance")
    z = state["labels"]
    check(is_hash(z["sha256"]), "label checksum")
    if label_sha or s["pins_supplied"]:
        check(label_sha == z["sha256"], "expected independent label pin")
    expected_days = {p["name"].split("-")[0].lower() for p in manifest["pcaps"]}
    bundle = dict(z["csv"])
    check(set(bundle) == {d+".csv" for d in expected_days} and all(is_hash(h) for h in bundle.values()),
          "label set")
    check(set(state["days"]) == expected_days, "day set")
    total = 0
    for spec in manifest["pcaps"]:
        day = spec["name"].split("-")[0].lower()
        item = state["days"][day]
        check(item["source_sha256"] == spec["sha256"], "raw sha256")
        before, after = item["fix"], item["sorted"]
        check(is_hash(before["sha256"]) and is_hash(after["sha256"]) and is_hash(after["frame_sum"]),
              "invalid capture digest")
        check(before["exit"] in (0, 1) and (before["repaired"] or
              (before["exit"] == 0 and before["sha256"] == spec["sha256"])), "repair")
        check(after["frames"] > 0 and after["payload_bytes_on_disk"] > 0, "empty capture")
        for key in ("frames", "payload_bytes_on_disk", "frame_sum"):
            check(before[key] == after[key], "frame conservation")
        total += after["frames"]
        bundle[day+".pcap"] = after["sha256"]
    check(digest(bundle) == state["bundle"], "bundle checksum")
    return {"frames": total, "bundle": digest(bundle), "label_sha256": z["sha256"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("revision")
    p.add_argument("receipt", type=Path)
    p.add_argument("--preflight", type=Path)
    p.add_argument("--label-sha")
    a = p.parse_args()
    source = Path(__file__).with_name("sources.json")
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))
    print(validate(read(a.receipt), a.revision, read(source),
                   read(a.preflight) if a.preflight else None, a.label_sha))
