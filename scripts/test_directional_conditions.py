"""Synthetic stage-21 checks. No training, dataset or network access."""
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

import directional_conditions_data as data
import directional_conditions_report as report
import directional_conditions_stats as stats
import run_directional_conditions as job
from dpti_replay import dump
from directional_cf_report import pack, unpack
from test_directional_joint import pack as toy, noop, REV


class Design(unittest.TestCase):
    def test_seeded_paired_margins_and_negative_controls(self):
        rng = np.random.default_rng(7)
        for n in range(1, 21):
            for d in (np.ones(n, dtype=int), rng.integers(2, size=n), np.arange(n) % 2):
                for a in (np.zeros(n, int), np.ones(n, int), d, rng.integers(2, size=n)):
                    q, moved = data.permute(d, a, 58)
                    self.assertTrue((q.sum(0) == d.sum()).all())
                    self.assertTrue((q[a == 1, 8:].sum(0) == d[a == 1].sum()).all())
                    for j in range(8):
                        perm = np.random.default_rng([2100+j, 58, n]).permutation(n)
                        np.testing.assert_array_equal(q[:, j], d[perm])
                        for k in (0, 1):
                            expected = [d[i] for i in perm if a[i] == k]
                            np.testing.assert_array_equal(q[a == k, 8+j], expected)
                    for j in range(16):
                        self.assertEqual(moved[j], ((q[:, j] != q[0, j]) != (d != d[0])).any())
                    if n <= 2 or d.max() == d.min():
                        self.assertFalse(moved.any())
                    if a.max() == a.min():
                        np.testing.assert_array_equal(q[:, :8], q[:, 8:])
                    if np.array_equal(a, d):
                        self.assertFalse(moved[8:].any())
        for field in (np.nan, -1, 2):
            with self.assertRaisesRegex(ValueError, "packet"):
                data.permute(np.array([0, 1]), np.array([1, field]), 0)

    def test_exact_class_credit_and_wrong_to_wrong(self):
        rng = np.random.default_rng(2)
        y = np.repeat(np.arange(8), np.arange(1, 9))
        a = rng.integers(8, size=len(y))
        b = rng.integers(8, size=(len(y), 8))
        x = stats.compare(y, a, b, np.ones_like(y), np.zeros_like(b))
        def independent(p):
            return np.array([200*((y == c) & (p == c)).sum()/((y == c).sum()+(p == c).sum())
                             for c in range(8)])
        diff = independent(a)-np.mean([independent(p) for p in b.T], 0)
        np.testing.assert_allclose(x["f1"], diff)
        self.assertAlmostEqual(x["values"][:, 5].sum(), diff.mean())
        self.assertAlmostEqual(x["values"][:, 3].sum(), (y == a).sum()-(y[:, None] == b).sum()/8)
        a = y.copy()
        a[0] = 2
        b = a.copy()
        b[0] = 1
        v = stats.compare(y, a, b, y, y)["values"]
        self.assertEqual(v[0, 2], 1)
        self.assertEqual(v[:, 3].sum(), 0)
        self.assertNotAlmostEqual(v[0, 5], 0)
        self.assertAlmostEqual(v[0, 5], (independent(a)-independent(b)).mean())

    def test_conditional_common_support_and_sparse(self):
        k = np.array([0, 0, 0, 1, 1, 1, 1, 2])
        m = np.array([True, False, False, True, True, False, False, True])
        support, w = stats.matching(m, ~m, [k])
        self.assertEqual(support["weight"], 3)
        self.assertEqual(support["overlap_cells"], 2)
        np.testing.assert_allclose(w[0], [1/3, 0, 0, 1/3, 1/3, 0, 0, 0])
        np.testing.assert_allclose(w[1], [0, 1/6, 1/6, 0, 0, 1/3, 1/3, 0])
        self.assertIsNone(stats.matching(m, ~m, [m])[1])
        self.assertIsNone(stats.row(0, 0, None)[-1])
        self.assertTrue(stats.row(31, 29, np.zeros(6))[2])
        self.assertFalse(stats.row(31, 30, np.zeros(6))[2])

    def test_bootstrap_by_expanding_groups(self):
        group = np.array([0, 1, 1, 2, 3])
        masks = dict(all=group >= 0, one=group == 1, empty=group > 8)
        net = np.array([[1., 1/3], [0, -1/3], [-1, 1/3], [0, 0], [-1, 0]])
        out = stats.bootstrap(group, masks, net, 100)
        rng = np.random.default_rng(42)
        draws = [np.concatenate([np.where(group == i)[0] for i in rng.integers(4, size=4)])
                 for _ in range(100)]
        for j in range(2):
            for name, mask in masks.items():
                expected = [100*net[s[mask[s]], j].mean() for s in draws if mask[s].any()]
                self.assertEqual(out[j][name]["valid"], len(expected))
                if expected:
                    np.testing.assert_allclose(out[j][name]["accuracy_pp_95"],
                                               np.quantile(expected, [.025, .975]), atol=1e-12)
                else:
                    self.assertIsNone(out[j][name]["accuracy_pp_95"])

    def test_common_draws_weight_flows_equally(self):
        rows = np.array([[0, i, 4, 2, 1, 1, 1] for i in range(3)])
        moved = np.ones((3, 16), bool)
        moved[1, 1:8] = False
        moved[2, :8] = False
        index = dict(changed=moved, n0=np.ones(3)*2, filled0=np.ones(3), switches=np.ones(3, int))
        layout = stats.Layout(rows, np.zeros(3), index)
        p = np.zeros((3, 20), dtype=np.uint8)
        p[0, 4:12] = 1
        t = dict(pred=p, nll=p, dm=moved, dp=moved)
        result = stats.responses(layout, [t], [0])["all"]
        self.assertEqual((result["common_rows"], result["common_draws"]), (2, 9))
        self.assertEqual(result["common_free_minus_keep"], [50., .5])

    def test_pinned_receipt_and_config(self):
        with patch.object(data, "snapshot") as mock:
            mock.return_value.data.return_value = b"wrong"
            with self.assertRaisesRegex(ValueError, "receipt"):
                data.upstream(None)
        with self.assertRaises(ValueError):
            data.reference(pack({k: np.zeros(1, "u1") for k in data.KEYS}))
        with self.assertRaises(ValueError):
            job.verify_config(dict(formal(), updates=1), REV)


def formal():
    cfg = dict(job.protocol(REV), plan_sha256="a"*64,
               environment=dict(torch="stub", cuda="stub", pyg="stub", gpu="stub", python="stub",
                                numpy="stub", tf32=False, deterministic_warn_only=True))
    job.verify_config(cfg, REV)
    return cfg


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.val = val = toy()
        cls.rows = np.asarray(val.conditions(val))
        cls.flags, _ = data.attach(val, "val")
        cls.index, cls.plan = data.design(val, noop)
        data.validate_index(cls.rows, cls.index)
        cls.cfg = formal()
        cls.old, cls.refs, cls.swaps = {"synthetic": True}, {}, {}
        args, y = val.batch(range(val.size), "cpu")
        for s in data.SEEDS:
            cls.refs[s], cls.swaps[s] = {}, {}
            for i, arm in enumerate(data.ARMS):
                cls.refs[s][arm] = {}
                net = data.JointOrdered(arm, s).eval().requires_grad_(False)
                if net.message is not None:
                    net.message.output.weight.normal_(0, .08)
                for tag in data.TAGS:
                    epoch = 150 if tag == "last" else data.BEST[s][i]
                    dest = cls.work/f"seed{s}"/"models"/arm
                    dest.mkdir(exist_ok=True, parents=True)
                    torch.save(dict(arm=arm, epoch=epoch, binding=dict(cls.old, seed=s),
                                    state=net.state_dict()), dest/(tag+".pt"))
                    z = net(*args)
                    pred = z.argmax(1).byte().numpy()
                    nll = -z[torch.arange(len(y)), y].numpy()
                    cls.refs[s][arm][tag] = dict(epoch=epoch, state_sha256=data.digest(net.state_dict()),
                                                predictions_sha256=data.sha(pred.tobytes()),
                                                nll=float(nll.mean(dtype=float)))
                    if arm in ("M4", "R"):
                        for name, v in zip(("pred", "nll"), (pred, nll)):
                            cls.swaps[s][tag+"_"+arm+"_"+name] = np.tile(v[:, None], 3)
        cls.ref = (cls.old, cls.rows, cls.flags, cls.refs, cls.swaps)
        cls.params = (cls.work, cls.work, cls.old, "unit", val, cls.rows, cls.refs,
                      cls.index, cls.plan, "cpu", noop, lambda name: None)
        cls.base = {"config.json": dump(cls.cfg), "index.npz": pack(cls.index), "reference.npz": pack({})}
        cls.base.update(data.sweep(*cls.params))
        with patch.object(data, "reference", return_value=cls.ref):
            cls.files = report.rebuild(cls.base, cls.cfg)

    def test_rebuild_and_nulls(self):
        with patch.object(data, "reference", return_value=self.ref):
            job.audit(self.files, REV)
            with self.assertRaises(ValueError):
                job.audit(dict(self.files, **{"report.md": b"tamper"}), REV)
        panels = json.loads(gzip.decompress(self.files["panels.json.gz"]))
        summary = json.loads(self.files["summary.json"])
        for tag in data.TAGS:
            for name in stats.PAIRS:
                tables = panels["endpoints"][tag]["pairs"][name]["mean"]
                self.assertEqual(len(tables["grid"]), 90)
                self.assertEqual(len(tables["grid_by_true"]), 720)
                f = summary["endpoints"][tag]["pairs"][name]["mean"]
                for key in ("grid", "grid_by_true", "true"):
                    self.assertEqual(sum(v[0] for v in tables[key]), len(self.rows))
                    self.assertAlmostEqual(sum(v[-1] or 0 for v in tables[key]), f["macro_pp"])
        table = unpack(self.base[data.path(42, "best")])
        self.assertTrue(table["dm"].any() and table["dp"].any())
        for key in ("dm", "dp"):
            self.assertFalse(table[key][~self.index["changed"]].any())
        with self.assertRaisesRegex(ValueError, "Null"):
            table["dp"][0, 0] = True
            data.validate(table, self.rows, self.index, self.refs[42], "best")

    def test_checkpoint_resume_and_reject_drift(self):
        with patch.object(data, "infer", side_effect=AssertionError):
            cached = data.sweep(*self.params)
        self.assertTrue(all(self.base[k] == v for k, v in cached.items()))
        part = self.work/"blocks/42/best/M4/000000.block"
        part.write_bytes(b"corrupted")
        with patch.object(data, "infer", wraps=data.infer) as infer:
            rerun = data.sweep(*self.params)
            self.assertEqual(infer.call_count, 1)
            self.assertEqual(cached, rerun)
        with self.assertRaisesRegex(ValueError, "binding"):
            data.load_model(self.work, {}, 42, "M4", "best", self.refs[42]["M4"]["best"], "cpu")
        with self.assertRaisesRegex(ValueError, "Missing"):
            data.load_model(self.work, {}, 46, "M4", "best", {}, "cpu")

    def test_oracle_for_each_draw(self):
        model = data.load_model(self.work, self.old, 42, "M4", "best", self.refs[42]["M4"]["best"], "cpu")
        args, y = self.val.batch(range(self.val.size), "cpu")
        batch, t, edges = args
        table = unpack(self.base[data.path(42, "best")])
        for j, d in enumerate(torch.from_numpy(self.plan.T.copy())):
            raw = data.rebuilt(t.owner, d, t.ip, len(y))
            batch["packet"].random_group, batch["flow"].random_totals = d, raw
            model.random_groups = True
            z = model(batch, t, edges)
            np.testing.assert_array_equal(z.argmax(1).numpy(), table["pred"][:, 4+j])
            np.testing.assert_allclose(-z[torch.arange(len(y)), y].numpy(), table["nll"][:, 4+j], atol=1e-6)
        data.frozen(model, self.refs[42]["M4"]["best"])
        model.train()
        with self.assertRaises(ValueError):
            data.frozen(model, self.refs[42]["M4"]["best"])

    @unittest.skipUnless(os.environ.get("XGNID_LOCAL_GIT_TEST") == "1", "requires local Git LFS")
    def test_publish_and_resume(self):
        # Avoid clearing/rebuilding the entire Windows environment, including
        # empty Git configuration values, when this fixture exits.
        if "GIT_ALLOW_PROTOCOL" in os.environ:
            self.addCleanup(os.environ.__setitem__, "GIT_ALLOW_PROTOCOL", os.environ["GIT_ALLOW_PROTOCOL"])
        else:
            self.addCleanup(os.environ.pop, "GIT_ALLOW_PROTOCOL", None)
        os.environ["GIT_ALLOW_PROTOCOL"] = "file"
        repo = self.work/"isolated"
        (repo/"tmp").mkdir(parents=True)
        bare = self.work/"test-output.git"
        subprocess.run(["git", "init", "--bare", str(bare)], cwd=repo, check=True)
        subprocess.run(["git", "init"], cwd=repo, check=True)
        subprocess.run(["git", "remote", "add", "origin", bare.as_posix()], cwd=repo, check=True)
        with patch.object(data, "reference", return_value=self.ref), \
                patch("time.sleep"), patch.object(job, "compute", side_effect=[InterruptedError("demo"), self.files.copy()]) as compute:
            with self.assertRaises(InterruptedError):
                job.main(repo, REV)
            job.main(repo, REV)
            job.main(repo, REV)
            self.assertEqual(compute.call_count, 2)
            private = repo/"tmp"/(job.OUT+"-"+REV)
            self.assertTrue(list(private.glob("*.sent")))
            state = json.loads((private/"state.json").read_bytes())
            self.assertTrue(state["verified"])
            self.assertNotEqual(state["first"], state["final"])
            with job.FileLock(str(repo/"tmp"/(job.OUT+".lock"))):
                with patch.object(job, "publish_run", side_effect=AssertionError):
                    job.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
