"""Synthetic data only. Requires the existing CPU torch/PyG environment for the forward check."""
import csv
from collections import Counter
import gzip
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]

from capture import CLASSES, DAYS, REQUIRED, category, packets
from graphs import graph, ordered, xgnid_edge
from partition import create, partition
from prepare import development, run, scan
from audit import verify

LABELS = ["BENIGN", "FTP-Patator", "DoS Hulk", "Heartbleed", "Web Attack - XSS",
          "Infiltration - Portscan", "Botnet", "Portscan", "DDoS"]
A, B = b"\xc0\x00\x02\x01", b"\xc0\x00\x02\x02"


def frame(port, reverse, data, udp=False):
    a, b = (B, A) if reverse else (A, B)
    ports = (443, port) if reverse else (port, 443)
    if udp:
        segment = struct.pack("!4H", *ports, 8+len(data), 0)
    else:
        segment = struct.pack("!HHIIBBHHH", *ports, 0, 0, 80, 16 if reverse else 2, 0, 0, 0)
    ip = struct.pack("!BBHHHBBH4s4s", 69, 0, 20+len(segment)+len(data), 0, 0, 64,
                     17 if udp else 6, 0, a, b)
    return b"\0"*12 + b"\x81\x00\x00\x01\x08\x00" + ip + segment + data


def fixture(raw, day, spec, endian="<", nano=False):
    i = DAYS.index(day)
    second = 1499083200 + i*86400  # 2017-07-03 12:00 UTC
    with (raw/(day+".pcap")).open("wb") as f, (raw/(day+".csv")).open("w", newline="") as g:
        w = csv.writer(g)
        w.writerow(REQUIRED)
        f.write(struct.pack(endian+"IHHIIII", 0xa1b23c4d if nano else 0xa1b2c3d4, 2, 4, 0, 0, 65535, 1))
        for j, (label, count, variant) in enumerate(spec):
            port = 20000 + 100*i + j
            udp = variant == "udp"
            row = ["192.0.2.2", 443, "192.0.2.1", port, 17 if udp else 6,
                   f"2017-07-0{3+i} 12:00:{j:02}.000123", (count-1)*1500, count//2,
                   (count+1)//2, label, -1]
            if variant == "count":
                row[8] += 1
            if variant == "clock":
                row[6] += 1
            if variant == "attempt":
                row[-1] = 0
            w.writerow(row)
            if variant == "overlap":
                w.writerow(row[:-1] + [1])
            for k in range(count):
                data = b"" if k == 1 else (b"x"*1501 if variant == "long" else bytes([i, j, k, 0, 255]))
                buf = frame(port, k%2, data, udp)
                f.write(struct.pack(endian+"IIII", second+j, (123+k*1500)*(1000 if nano else 1),
                                    len(buf), len(buf)))
                f.write(buf)


class Synthetic(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base = Path(t.name)
        self.raw = self.base/"raw"
        self.raw.mkdir()
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def sample(self, spec):
        fixture(self.raw, DAYS[0], spec, ">", True)
        s = Counter()
        return list(scan(self.db, self.raw, DAYS[0], s)), s

    def test_labels_and_quarantine(self):
        self.assertEqual([category(x, -1) for x in LABELS], list(range(9)))
        self.assertEqual(category("Botnet - Attempted", -1), -1)
        with self.assertRaises(KeyError):
            category("Unexpected", -1)
        rows, stats = self.sample([("BENIGN", 3, v) for v in ("count", "clock", "overlap", "attempt", "ok")])
        self.assertEqual(len(rows), 1)
        self.assertEqual([stats[x] for x in ("count_mismatch", "time_mismatch", "overlap", "attempted")],
                         [1, 1, 1, 2])
        self.assertEqual(run("pilot", self.raw, self.base/"pilot", day=DAYS[0])["provisional_matches"], 1)

    def test_payload_direction_and_cap(self):
        rows, counts = self.sample([("BENIGN", 21, "long"), ("SSH-Patator", 1, "udp")])
        x, u = [row[-1] for row in rows]
        self.assertEqual(x["contain"][:2], [[0, 1541, 1521, 1501], [1, 40, 20, 0]])
        self.assertEqual(x["dt"][:3], [1, 2, 1])
        self.assertEqual(x["flow"][:6], (27, 10, 15410, 27, 10, 13909))
        self.assertEqual(len(x["payload"][0]), 2000)
        self.assertEqual(x["payload"][1], "")
        self.assertEqual(len(x["payload"]), 20)
        self.assertEqual(counts["over20"], 1)
        self.assertEqual(u["flow"][77:], (0, 0, 0, 1, 0))
        self.assertEqual(u["contain"], [[0, 33, 13, 5]])
        self.assertEqual(u["dt"], [])

    def test_bad_inputs(self):
        fixture(self.raw, DAYS[0], [("BENIGN", 1, "ok")])
        path = self.raw/"monday.pcap"
        b = path.read_bytes()
        path.write_bytes(b[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            list(packets(path, Counter()))
        path.write_bytes(b + struct.pack("<IIII", 1, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "Unordered"):
            list(packets(path, Counter()))
        (self.raw/"monday.csv").write_text("Label,Duration\nBENIGN,0\n")
        with self.assertRaisesRegex(ValueError, "fields"):
            run("pilot", self.raw, self.base/"bad", day=DAYS[0])

    def test_transitive_groups(self):
        create(self.db)
        self.db.executemany("INSERT INTO samples(sid,tuple_hash,fp,y) VALUES (?,?,?,?)",
                            [("a", "A", "p", 0), ("b", "A", "q", 0), ("c", "B", "q", 1),
                             ("d", "C", "r", 1), ("e", "D", "s", 0)])
        audit = partition(self.db)
        self.assertEqual((audit["groups"], audit["conflicting_graphs"]), (3, 1))
        self.assertEqual(self.db.execute("SELECT count(distinct gid) FROM split WHERE sid <= 'c'").fetchone()[0], 1)

    def test_gate_blocks(self):
        for day in DAYS:
            fixture(self.raw, day, [("BENIGN", 2, "count")])
        out = self.base/"blocked"
        self.assertEqual(run("lock", self.raw, out)["status"], "blocked")
        self.assertFalse((out/"lock.json").exists())

    def test_cut_and_reused_tuple(self):
        fixture(self.raw, DAYS[0], [("BENIGN", 3, "ok")])
        stats = Counter()
        self.assertEqual(list(scan(self.db, self.raw, DAYS[0], stats, 2)), [])
        self.assertEqual(stats["open_at_cut"], 1)
        fixture(self.raw, DAYS[0], [("BENIGN", 1, "ok"), ("DDoS", 1, "ok")])
        pc, labels = self.raw/"monday.pcap", self.raw/"monday.csv"
        pc.write_bytes(pc.read_bytes().replace(struct.pack("!HH", 20001, 443),
                                               struct.pack("!HH", 20000, 443)))
        labels.write_text(labels.read_text().replace(",20001,", ",20000,"))
        a, b = list(scan(self.db, self.raw, DAYS[0], Counter()))
        self.assertEqual(a[1], b[1])
        self.assertNotEqual(a[0], b[0])
        self.assertEqual([a[3], b[3]], [0, 8])

    def test_end_to_end_and_seal(self):
        for day in DAYS:
            fixture(self.raw, day, [(label, 3, "ok") for label in LABELS])
        run("inventory", self.raw, self.base/"inv")
        prev = self.base/"lock"
        lock = run("lock", self.raw, prev)
        self.assertEqual(lock["status"], "complete")
        receipt = dict(summary=lock, revision="a"*40, mode="lock", exit_code=0)
        self.assertIn("matched 45/45", verify(json.loads(json.dumps(receipt)), "a"*40))
        bad = json.loads(json.dumps(receipt))
        bad["summary"]["days"]["monday"]["csv"] += 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            verify(bad, "a"*40)
        self.assertEqual(lock["lock_sha"], run("lock", self.raw, self.base/"same")["lock_sha"])
        members = prev/"members.tsv"
        parts = {sid: p for sid, g, p in csv.reader(members.read_text().splitlines(), delimiter="\t")}
        out = self.base/"dev"
        report = run("materialize", self.raw, out, previous=prev, pin=lock["lock_sha"])
        self.assertEqual(report["counts"], {"train": 27, "val": 9, "sealed": 9})
        second = run("materialize", self.raw, self.base/"dev2", previous=prev, pin=lock["lock_sha"])
        self.assertEqual(report["ready_sha"], second["ready_sha"])
        pins = report["ready_sha"], lock["lock_sha"]
        receipt = dict(summary=report, revision="a"*40, mode="materialize", exit_code=0)
        self.assertIn("matched 45/45", verify(json.loads(json.dumps(receipt)), "a"*40))
        self.assertEqual(len(list(development(out, "val", *pins))), 9)
        with self.assertRaisesRegex(ValueError, "Development"):
            list(development(out, "sealed", *pins))
        self.assertEqual({p.name for p in out.iterdir()},
                         {"train.jsonl.gz", "val.jsonl.gz", "ready.json", "summary.json"})
        for part in ("train", "val"):
            with gzip.open(out/(part+".jsonl.gz"), "rt") as f:
                ids = {json.loads(line)["id"] for line in f}
            self.assertEqual(ids, {sid for sid, value in parts.items() if value == part})
        (out/"train.jsonl.gz").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "Input"):
            list(development(out, "train", *pins))
        with self.assertRaises(FileExistsError):
            run("inventory", self.raw, out)
        members.write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "Membership"):
            run("materialize", self.raw, self.base/"tamper", previous=prev, pin=lock["lock_sha"])
        with (self.raw/"friday.csv").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            run("materialize", self.raw, self.base/"changed", previous=prev, pin=lock["lock_sha"])

    def test_real_ordered_forward(self):
        import torch
        from torch_geometric.data import Batch
        from xgnid.directional_loo import local_inputs
        from run_packet_transition_readout import chronological_edges
        rows, _ = self.sample([("DDoS", 3, "ok"), ("BENIGN", 1, "udp"), ("Botnet", 21, "long")])
        batch = Batch.from_data_list([graph(x, y) for *_, y, x in rows])
        local = local_inputs(batch)
        src, dst, meta, lengths, audit = chronological_edges(batch)
        self.assertEqual(lengths.tolist(), [2, 0, 19])
        self.assertEqual(audit["valid_pairs"], 21)
        self.assertEqual(meta[:2, :4].tolist(), [[0, 1, 0, 0], [0, 0, 1, 0]])
        self.assertEqual(batch["packet"].x[0, :6].tolist(), [0, 0, 0, 0, 255, 0])
        edges = tuple(torch.from_numpy(a) for a in (src, dst, meta, lengths))
        edge_model = xgnid_edge(batch, 42).eval()
        with torch.inference_mode():
            prediction = edge_model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict, batch)
            self.assertEqual(tuple(prediction.shape), (3, len(CLASSES)))
            self.assertTrue(torch.isfinite(prediction).all())
            for arm in ("M0", "M2", "Pair"):
                output = ordered(arm, 42).eval()(batch, local, edges)
                self.assertEqual(tuple(output.shape), (3, len(CLASSES)))
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue(torch.allclose(output.exp().sum(1), torch.ones(3), atol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
