"""CPU-only miniature tests. No graph files, user results or network."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Batch

import directional_loo_checks as toy
import directional_joint_data as data
import directional_joint_report as report
import directional_joint_train as train
import launch_directional_joint as launcher
import run_directional_joint as run
from xgnid.directional_joint import JointOrdered, ARMS
from xgnid.directional_loo import encode_original, local_inputs, through_ordered
from xgnid.model import PACKET_TO_PACKET as PP

torch.set_num_threads(1)
REV = "a"*40


def noop():
    pass


def pack(ns=tuple(range(1, 21))+(3, 6)):
    items = []
    for i, n in enumerate(ns):
        g = toy.toy(n, "same" if i % 6 == 0 else "mixed")
        g.y = torch.tensor([i % 8])
        items.append(g)
    return data.Packed([Batch.from_data_list(items[:9]), Batch.from_data_list(items[9:])])


def tiny_config(graphs, rows):
    info = dict(size=graphs.size, groups=graphs.size,
                counts=torch.bincount(graphs.v["y"], minlength=8).tolist())
    return dict(inputs=dict(train=info, val=info), batch=8, epochs=2, bootstrap=20,
                source_commit=REV, protocol=run.LOCK, prior_results=run.FINAL, arms=ARMS,
                validation_index_sha256=report.sha(np.asarray(rows, dtype="<i8").tobytes()))


class Model(unittest.TestCase):
    def test_packed_permutation_matches_original_pyg(self):
        v = pack()
        ids = [19, 0, 5, 17, 6, 1, 3]
        args, y = v.batch(ids, "cpu")
        g, loc, steps = args
        self.assertEqual(y.tolist(), [i % 8 for i in ids])
        ref = Batch.from_data_list([toy.toy(i+1, "same" if i % 6 == 0 else "mixed") for i in ids])
        for k in data.RELATIONS:
            self.assertTrue(torch.equal(g[k].edge_index, ref[k].edge_index))
            self.assertTrue(torch.equal(g[k].edge_attr, ref[k].edge_attr))
        self.assertTrue(torch.equal(g["packet"].x.float(), ref["packet"].x))
        for a, b in zip((*loc, *steps), (*local_inputs(ref), *toy.chronological(ref))):
            self.assertTrue(torch.equal(a, b))

    def test_reference_ordered_and_directional_nonzero_parity(self):
        v = pack()
        args, _ = v.batch([11, 3, 0, 1, 2, 9], "cpu")
        g, local, edges = args
        for arm in ("M0", "M5"):
            model = JointOrdered(arm).eval()
            with torch.no_grad():
                model.readout.output.weight.fill_(.02)
                nodes = encode_original(model, g)
                msg = None
                if model.message is not None:
                    model.message.output.weight.fill_(.1)
                    msg = model.message(local, "Z5")
                expected = through_ordered(model, model, nodes, local, edges, msg)
                self.assertTrue(torch.equal(expected.logits, model(*args)))
                self.assertEqual(len(expected.context), sum(max(0, int(n)-1) for n in edges[-1]))

    def test_singleton_and_broken_continuity(self):
        v = pack()
        args, _ = v.batch([0, 0], "cpu")
        a, b = JointOrdered("M5").eval(), JointOrdered("M0").eval()
        with torch.no_grad():
            a.message.output.weight.fill_(.2)
            self.assertTrue(torch.equal(a(*args), b(*args)))
        bad = toy.toy(5)
        bad.y = torch.tensor([0])
        bad[PP].edge_attr[1] = -1
        subset = data.Packed([Batch.from_data_list([bad])])
        (g, t, e), _ = subset.batch([0], "cpu")
        q = through_ordered(a, a, encode_original(a, g), t, e)
        self.assertEqual(q.edges[:, 70].tolist(), [0, 1, 0])

    def test_group_bootstrap_and_interaction(self):
        y = np.repeat(np.arange(8), 2)
        p = {k: y.copy() for k in ARMS}
        p["M4"] = (y+1) % 8
        p["M2"] = p["M4"].copy()
        ci = report.bootstrap(y, p, y.copy(), 50)
        self.assertEqual(ci[report.INTERACTION], [0, 0])
        self.assertGreater(ci["M5-M4"][0], 0)
        self.assertEqual(report.paired(y, p["M5"], p["M4"]), dict(fixed=16, lost=0, wrong_switch=0))


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data = pack()
        cls.rows = cls.data.conditions(cls.data)
        cls.cfg = tiny_config(cls.data, cls.rows)
        cls.ref = cls.race("ref")
        cls.ref.fit()
        replay = cls.ref.replay(pack())
        cls.files = report.rebuild(report.evidence(cls.ref, replay, cls.rows, 1.), cls.cfg)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def race(cls, name, cfg=None):
        return train.Race(cls.root/name, cfg or cls.cfg, cls.data, cls.data,
                          torch.device("cpu"), noop, epochs=2, batch=8)

    def test_zero_parity_and_gradient_paths(self):
        self.assertEqual(len({tuple(x[0].tolist()) for x in self.ref.s["predictions"].values()}), 1)
        for arm in ARMS:
            p = self.ref.s["probes"][arm]
            train.verify_paths(arm, p)
            if arm != "M0":
                self.assertEqual(p[0]["message_paths"]["sender"], 0)
                self.assertGreater(p[0]["message_paths"]["output"], 0)
        self.assertEqual(self.ref.init["parameters"]["M5"]-self.ref.init["parameters"]["M0"], 2000)
        self.assertEqual(self.ref.updates, 6)

    def test_recount_and_corruption(self):
        self.assertEqual(self.files, report.rebuild(self.files, self.cfg))
        bad = dict(self.files)
        name = report.TRACES["M2"]
        bad[name] = gzip.compress(bytes([255])+gzip.decompress(bad[name])[1:])
        with self.assertRaises(ValueError):
            report.recount(bad, self.cfg)
        history = json.loads(self.files["ledger.json"])
        history[2]["order"] = "wrong"
        with self.assertRaises(ValueError):
            report.recount({**self.files, "ledger.json": json.dumps(history)}, self.cfg)
        with self.assertRaises(ValueError):
            run.audit(self.files, REV)  # Tiny controls never qualify for formal publication.

    def test_partial_arm_failure_rolls_back(self):
        race = self.race("partial")
        step = race.step
        def abort(k, args, y):
            step(k, args, y)
            if k == "M3" and race.updates == 2:
                raise RuntimeError("synthetic failure")
        race.step = abort
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            race.fit()
        resumed = self.race("partial")
        self.assertEqual(resumed.updates, 2)
        self.assertEqual(resumed.s["cursor"], 16)
        resumed.fit()
        self.assertEqual(resumed.s["history"], self.ref.s["history"])
        for k in ARMS:
            self.assertEqual(train.digest(resumed.nets[k].state_dict()),
                             train.digest(self.ref.nets[k].state_dict()))
            self.assertEqual(train.digest(resumed.s["best"][k]["state"]),
                             train.digest(self.ref.s["best"][k]["state"]))
            self.assertEqual(resumed.s["probes"][k], self.ref.s["probes"][k])
            self.assertTrue(all(torch.equal(x, y) for x, y in
                                zip(resumed.s["predictions"][k], self.ref.s["predictions"][k])))

    def test_interrupt_and_recovery_binding(self):
        race = self.race("signal")
        def interrupt():
            if race.updates == 1:
                raise InterruptedError("SIGTERM")
        race.stop = interrupt
        with self.assertRaises(InterruptedError):
            race.fit()
        with self.assertRaisesRegex(ValueError, "drift"):
            self.race("signal", {**self.cfg, "protocol": "bad"})
        resumed = self.race("signal")
        self.assertEqual(resumed.updates, 1)
        marker = json.loads(resumed.marker.read_bytes())
        with (resumed.work/("recovery%d.pt" % marker["slot"])).open("ab") as f:
            f.write(b"damage")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            self.race("signal")

    def test_replay_from_completed_checkpoint(self):
        done = self.race("ref")
        with patch.object(done, "step", side_effect=AssertionError):
            done.fit()
        self.assertEqual(done.replay(pack()), json.loads(self.files["checks.json"])["replay"])

    def test_publication_failure_and_retry(self):
        root = self.root/"publication"
        (root/"tmp").mkdir(parents=True)
        uploads = {}
        def publish(code, repo, logs, env, remote, name, output_name, verified_stages=None):
            if name == "receipt_upload" and not any(k.startswith("f") for k in uploads):
                raise RuntimeError("simulated receipt outage")
            tag = dict(calculation_upload="1", failure="f", receipt_upload="2")[name]*40
            base = root/"outputs"/output_name
            uploads[tag] = {p.relative_to(base).as_posix(): p.read_bytes()
                            for p in base.rglob("*") if p.is_file()}
            return tag
        def read(repo, tag, folder, files):
            self.assertEqual(uploads[tag], files)
            return files.copy()
        def audit(files, rev):
            self.assertEqual(report.rebuild(files, self.cfg), files)
        with patch.object(launcher, "publish_snapshot", publish), patch.object(launcher, "readback", read), \
                patch.object(run, "audit", audit), patch.object(run, "train", return_value=self.files.copy()) as t, \
                patch.object(launcher, "lfs_environment", return_value=os.environ.copy()), \
                patch.object(subprocess, "check_output", return_value="local"), patch("time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "outage"):
                launcher.main(root, REV)
            self.assertEqual(json.loads(uploads["f"*40]["failure.json"])["stage"], "receipt_upload")
            launcher.main(root, REV)
            launcher.main(root, REV)
            self.assertEqual(t.call_count, 1)
            self.assertTrue(json.loads(uploads["2"*40][run.RECEIPT])["passed"])
            self.assertEqual(set(uploads["2"*40]), set(launcher.FINAL))
            with launcher.FileLock(str(root/"tmp"/(run.OUT+".lock"))):
                with patch.object(launcher, "execute", side_effect=AssertionError):
                    launcher.main(root, REV)

    @unittest.skipUnless(os.environ.get("XGNID_LOCAL_GIT_TEST") == "1", "optional local bare Git roundtrip")
    def test_real_local_git(self):
        # Restore just this key. Clearing os.environ loses empty Git config values on Windows.
        if "GIT_ALLOW_PROTOCOL" in os.environ:
            self.addCleanup(os.environ.__setitem__, "GIT_ALLOW_PROTOCOL", os.environ["GIT_ALLOW_PROTOCOL"])
        else:
            self.addCleanup(os.environ.pop, "GIT_ALLOW_PROTOCOL", None)
        os.environ["GIT_ALLOW_PROTOCOL"] = "file"
        root = self.root/"bare-test"
        root.mkdir()
        (root/"tmp").mkdir()
        origin = (self.root/"bare-output.git").resolve()
        subprocess.run(["git", "init", "--bare", str(origin)], cwd=root, check=True)
        subprocess.run(["git", "init"], cwd=root, check=True)
        subprocess.run(["git", "remote", "add", "origin", origin.as_posix()], cwd=root, check=True)
        def audit(files, rev):
            self.assertEqual(report.rebuild(files, self.cfg), files)
        with patch.object(run, "audit", audit), patch.object(run, "train", return_value=self.files.copy()), \
                patch("time.sleep"):
            launcher.main(root, REV)
        state = json.loads((root/"tmp"/(run.OUT+"-"+REV)/"state.json").read_bytes())
        self.assertTrue(state["verified"])
        self.assertNotEqual(state["first"], state["final"])
        self.assertEqual(list(root.glob(".outputs-publish-*")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
