"""Fixed, synthetic weights and anonymous fixtures. No optimizer, remote host or real graphs."""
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

import directional_cf_inputs as src
import directional_cf_report as report
import directional_cf_stats as stats
import launch_directional_joint as publisher
import run_directional_counterfactual as run
from directional_joint_data import Packed
from directional_joint_train import digest, evaluate
from directional_loo_checks import toy
from dpti_replay import dump
from xgnid.directional_joint import JointOrdered
from xgnid.directional_counterfactual import (DRAWS, NATIVE, MODES, donor_message, messages,
                                             swap_remote, scenarios)

torch.set_num_threads(1)
CPU = torch.device("cpu")
REV = "e"*40


def noop(*args):
    pass


def examples():
    graphs = []
    for i, n in enumerate([1, 2, 2, 3, 6, 9, 10, 20]+[8]*13+[8, 8]):
        g = toy(n, "same" if i in (3, 21, 22) else "mixed")
        g.y = torch.tensor([i % 8])
        if n >= 3 and i != 20:
            g["packet"].x[2, 0] = i*8
        if i == 20:
            g["packet"].x[2, 0] = 19*8
        graphs.append(g)
    return Packed([Batch.from_data_list(graphs[:11]), Batch.from_data_list(graphs[11:])])


def network(arm, epoch):
    net = JointOrdered(arm).requires_grad_(False).eval()
    gen = torch.Generator().manual_seed(epoch)
    net.message.output.weight.normal_(0, .08, generator=gen)
    net.readout.output.weight.normal_(0, .05, generator=gen)
    return net


class Counterfactual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        cls.v = examples()
        cls.rows = np.asarray(cls.v.conditions(cls.v), dtype="<i8")
        cls.codes = src.matching_keys(cls.v)
        cls.partners = src.match(cls.rows[:, 1], cls.rows[:, 2], cls.codes)
        cls.args, cls.labels = cls.v.batch(range(cls.v.size), CPU)
        cls.cfg = dict(run.protocol(REV), validation=cls.v.size, bootstrap=24)
        cls.binding = dict(input="synthetic", arms=src.previous.ARMS)
        cls.models_root = cls.root/"tmp"/(src.previous.OUT+"-"+src.PARENT)/"models"
        refs = {}
        for arm in NATIVE:
            refs[arm] = {}
            base = cls.models_root/arm
            base.mkdir(exist_ok=True, parents=True)
            for tag in src.TAGS:
                epoch = src.BEST[arm] if tag == "best" else 150
                net = network(arm, epoch)
                preds, nll = evaluate({arm: net}, cls.v, CPU, noop)[arm]
                refs[arm][tag] = dict(epoch=epoch, nll=nll, state_sha256=digest(net.state_dict()),
                                      predictions_sha256=src.sha(preds.numpy().tobytes()))
                torch.save(dict(arm=arm, epoch=epoch, state=net.state_dict(), binding=cls.binding), base/(tag+".pt"))
        cls.refs = refs
        cls.models, replay = src.replay(cls.root, cls.binding, refs, cls.v, CPU, noop)
        cls.work = cls.root/"blocks-test"
        raw = run.sweep(cls.work, "bound", cls.v, cls.partners, cls.models, refs, CPU, noop, noop)
        raw.update({"config.json": dump(cls.cfg), "reference.json": dump(dict(replay=refs)),
                    "replay.json": dump(replay), "index.npz": report.pack(dict(rows=cls.rows, codes=cls.codes,
                                                                             partners=cls.partners))})
        cls.ref_sha, cls.row_sha = src.sha(raw["reference.json"]), src.sha(cls.rows.tobytes())
        cls.files = report.rebuild(raw, cls.cfg, cls.ref_sha, cls.row_sha)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_native_matches_and_frozen(self):
        for (tag, arm), model in self.models.items():
            src.frozen(model, self.refs[arm][tag])
            data = report.unpack(self.files[report.path(tag, arm)])
            expected = model(*self.args)
            np.testing.assert_allclose(data["native"], expected.exp().numpy(), atol=1e-7)
            self.assertEqual(data["pred"].shape[1], len(scenarios(arm)))
            np.testing.assert_array_equal(data["pred"][:, MODES.index(NATIVE[arm])], expected.argmax(1).numpy())

    def test_wrong_checkpoint_and_state_rejected(self):
        ref = self.refs["M3"]["best"]
        path = self.models_root/"M3"/"best.pt"
        for cfg, arm, tag, record in [({}, "M3", "best", ref), (self.binding, "M4", "best", ref),
                                      (self.binding, "M3", "last", ref),
                                      (self.binding, "M3", "best", dict(ref, state_sha256="wrong"))]:
            with self.assertRaises(ValueError):
                src.load_model(path, cfg, arm, tag, record, CPU)
        with self.assertRaises(ValueError):
            src.load_model(self.root/"absent.pt", self.binding, "M3", "best", ref, CPU)

    def test_factorial_agrees_with_registered_paths(self):
        net = self.models["best", "M5"].message
        _, t, _ = self.args
        grid = messages(net, t, "M5", self.v.v["n"])[0]
        for name, mode in dict(G00="Z2", G10="Z3", G11="Z4", D00="direction_full", D11="Z5",
                               D10="direction_u", D01="direction_raw", local="local", adjacent="adjacent").items():
            self.assertTrue(torch.equal(grid[name], net(t, mode)))
        self.assertFalse(torch.equal(grid["G01"], grid["G10"]))

    def test_swap_first_three_only_and_ordered_null(self):
        _, t, _ = self.args
        sizes = self.v.v["n"]
        swap, valid, front = swap_remote(t, sizes)
        self.assertTrue(torch.equal(t.raw.sum(1), swap.raw.sum(1)))
        self.assertEqual(int(front.sum()), 3*int(valid.sum()))
        for arm, mode in NATIVE.items():
            m = self.models["best", arm]
            out = messages(m.message, t, arm, sizes)[0]
            self.assertTrue(torch.equal(out["far"][~front], out[mode][~front]))
            evidence = report.unpack(self.files[report.path("best", arm)])
            self.assertEqual(bool(evidence["pair"].max() > 1e-7), mode.startswith("D"))

    def test_group_safe_matching_and_sender_exclusion(self):
        g = self.rows[:, 1].copy()
        g[12] = g[13]
        donors = src.match(g, self.rows[:, 2], self.codes)
        self.assertTrue((donors[0] == -1).all())
        self.assertEqual((donors[10] >= 0).sum(), DRAWS)
        for i, peers in enumerate(donors):
            used = peers[peers >= 0]
            self.assertEqual(len(set(g[used])), len(used))
            self.assertTrue((g[used] != g[i]).all())
            self.assertTrue((self.codes[used, 1] != self.codes[i, 1]).all())
            self.assertTrue((self.codes[used, 0] == self.codes[i, 0]).all())

    def test_donor_restores_recipient_not_donor_self(self):
        args, _ = self.v.batch([9], CPU)
        t = args[1]
        for arm in NATIVE:
            net = self.models["best", arm].message
            alt = t.x.clone()
            alt[1, 0] += .75
            ip = t.ip.clone()
            ip[1] += 90
            got = donor_message(net, t, NATIVE[arm], alt, ip)
            expected = net(t, src.previous.ARMS[arm])
            torch.testing.assert_close(got[1], expected[1], rtol=0, atol=1e-7)
            self.assertGreater(float((got[0]-expected[0]).abs().max()), 1e-6)

    def test_brier_identity_and_no_support(self):
        labels = self.rows.copy()
        labels[:, 0] = 1
        e = report.unpack(self.files[report.path("best", "M5")])
        values = stats.dual_reference(labels, self.partners, e)
        self.assertTrue(values["supported"]["n"])
        self.assertAlmostEqual(values["supported"]["means"]["T"], 0)
        self.assertIsNone(values["mixed"]["means"])
        empty = dict(e, donors=np.zeros_like(e["donors"]))
        self.assertIsNone(stats.dual_reference(labels, self.partners*0-1, empty)["supported"]["means"])

    def test_both_decompositions_and_paired_bootstrap(self):
        values = {arm: {k: 2*i+3*j+(i*j)**2 for j, k in enumerate(stats.CORNERS)}
                  for i, arm in enumerate(NATIVE)}
        # Break transpose symmetry with one off-diagonal D11 response under M4.
        values["M4"]["D11"] += 3
        parts = stats.attribution(values)
        self.assertAlmostEqual(parts["via_exclusion"]["total"], parts["via_direction"]["total"])
        self.assertEqual(parts["via_exclusion"]["mode"], 33.5)
        self.assertEqual(parts["via_direction"]["mode"], 32.)
        data = {k: report.unpack(self.files[report.path("best", k)]) for k in NATIVE}
        rows = self.rows.copy()
        rows[-1, 1] = rows[-2, 1]
        boot = stats.bootstrap(rows, data, 7)
        rng = np.random.default_rng(42)
        groups = int(rows[:, 1].max())+1
        for i in range(7):
            draw = rng.integers(groups, size=groups)
            ids = np.concatenate([np.flatnonzero(rows[:, 1] == k) for k in draw])
            for arm in NATIVE:
                for key in stats.CORNERS:
                    pred = data[arm]["pred"][ids, MODES.index(key)]
                    direct = stats.metrics(rows[ids, 0], pred, np.zeros(len(ids)))
                    self.assertAlmostEqual(boot[arm][key][i], direct["f1_pct"])

    def test_recount_drift(self):
        self.assertEqual(report.rebuild(self.files, self.cfg, self.ref_sha, self.row_sha), self.files)
        for name, field in [("index.npz", "partners"), (report.path("best", "M3"), "pred")]:
            broken = self.files.copy()
            evidence = report.unpack(broken[name])
            evidence[field][0, 0] = 11
            broken[name] = report.pack(evidence)
            with self.assertRaises(ValueError):
                report.rebuild(broken, self.cfg, self.ref_sha, self.row_sha)
        with self.assertRaises(ValueError):
            run.audit(self.files, REV)

    def test_resume_and_invalid_block(self):
        with patch.object(run, "intervene", side_effect=AssertionError):
            got = run.sweep(self.work, "bound", self.v, self.partners, self.models, self.refs, CPU, noop, noop)
        for k, blob in got.items():
            self.assertEqual(blob, self.files[k])
        path = self.root/"demo.block"
        token = "a"*64
        run.block(path, token, lambda: {"a": np.arange(3)})
        path.write_bytes(b"corrupt")
        self.assertEqual(run.block(path, token, lambda: {"a": np.arange(4)})["a"].size, 4)
        self.assertEqual(run.block(path, "b"*64, lambda: {"a": np.arange(1)})["a"].size, 1)

    @unittest.skipUnless(os.environ.get("XGNID_LOCAL_GIT_TEST") == "1", "isolated file transport")
    def test_stage19_local_git_publication_recovery(self):
        repo = self.root/"isolated-repo"
        (repo/"tmp").mkdir(parents=True)
        remote = self.root/"isolated-output.git"
        subprocess.run(["git", "init", "--bare", str(remote)], cwd=repo, check=True)
        subprocess.run(["git", "init"], cwd=repo, check=True)
        subprocess.run(["git", "remote", "add", "origin", remote.as_posix()], cwd=repo, check=True)
        def recount(files, rev):
            self.assertEqual(files, report.rebuild(files, self.cfg, self.ref_sha, self.row_sha))
        with patch.object(run, "audit", recount), patch.dict(os.environ, GIT_ALLOW_PROTOCOL="file"), \
                patch.object(publisher.run, "train", side_effect=AssertionError), patch("time.sleep"), \
                patch.object(run, "compute", side_effect=[InterruptedError("synthetic"), self.files.copy()]) as test:
            with self.assertRaises(InterruptedError):
                run.main(repo, REV)
            run.main(repo, REV)
            run.main(repo, REV)
            self.assertEqual(test.call_count, 2)
            folder = repo/"tmp"/(run.OUT+"-"+REV)
            self.assertTrue(list(folder.glob("*.sent")))
            state = json.loads((folder/"state.json").read_bytes())
            self.assertTrue(state["verified"])
            self.assertNotEqual(state["first"], state["final"])
            with run.FileLock(str(repo/"tmp"/(run.OUT+".lock"))):
                with patch.object(run, "publish_run", side_effect=AssertionError):
                    run.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
