"""Stage 23 tests use synthetic graphs and an optional file-only Git remote."""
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

import residual_joint_report as report
import residual_joint_stats as stats
import run_residual_joint as run
from directional_cf_report import pack, unpack
from directional_joint_data import Packed
from directional_joint_train import Race, digest
from directional_replication_stats import draws
from dpti_replay import dump
from residual_joint_replay import ARMS, VIEWS, TAGS, SEEDS, structure, available
from test_directional_joint import tiny_config, noop, REV
from test_directional_residual import generated
from xgnid.directional_joint import JointOrdered
from xgnid.directional_loo import encode_original, through_ordered
from xgnid.directional_residual import residuals, inject
from xgnid.residual_joint import ResidualOrdered, GAINS, contrast

CPU = torch.device("cpu")


def graphs():
    result = []
    for i, n in enumerate(list(range(1, 21))+[12, 10]):
        item = generated(n, 30+i, {7: 1, 8: 2, 11: 3, 14: 4}.get(i, 0))
        item.y = torch.tensor([i % 8])
        result.append(item)
    return Packed([Batch.from_data_list(result[:9]), Batch.from_data_list(result[9:])])


def fixture(data):
    rows = data.conditions(data)
    flags, summary = structure(data, noop)
    cfg = dict(run.protocol(REV), **tiny_config(data, rows))
    cfg.update(arms=ARMS, tail=2, protocol=run.LOCK, prior_results=run.FINAL,
               preparation_seconds=0., support=dict(train=summary, val=summary))
    return cfg, flags, rows


class Model(unittest.TestCase):
    def setUp(self):
        self.graphs = graphs()
        self.args, _ = self.graphs.batch(range(self.graphs.size), CPU)
        self.flags, self.info = structure(self.graphs, noop)

    def test_stage22_reference_and_trunk(self):
        batch, t, edges = self.args
        base = JointOrdered("M2").eval()
        with torch.no_grad():
            base.message.output.weight.normal_(generator=torch.Generator().manual_seed(17))
            base.readout.output.weight.fill_(.05)
            layer = base.message
            u = layer.sender(t.x).tanh()
            c, extra = residuals(t, *edges[:2], u, diagnostics=True, meta=u, shifted=u)
            ref = dict(A=c.linear, O=c.unprojected, F=extra["free"], B=c.pair, B10=c.pair)
            trunk = encode_original(base, batch)
            msg = layer(t, "Z2")
            self.assertFalse(torch.equal(c.pair, extra["free"]))
            self.assertFalse(torch.equal(c.pair, c.unprojected))
            for arm in ARMS:
                net = ResidualOrdered(arm).eval()
                net.load_state_dict(base.state_dict())
                expected = msg
                if arm != "M2":
                    self.assertTrue(torch.allclose(contrast(t, edges, u, arm), ref[arm], atol=1e-12, rtol=0))
                    expected = inject(layer, t, msg, ref[arm], scale=GAINS[arm])
                observed = net.packet_message(*self.args)
                self.assertTrue(torch.allclose(observed, expected, atol=1e-7, rtol=0))
                self.assertTrue(torch.allclose(through_ordered(base, base, trunk, t, edges, expected).logits,
                                               net(*self.args), atol=1e-7, rtol=0))
            self.assertTrue(torch.equal(base(*self.args), through_ordered(base, base, trunk, t, edges, msg).logits))

    def test_residual_only_gradients_and_zero_initial_write(self):
        _, t, edges = self.args
        for arm in VIEWS:
            net = ResidualOrdered(arm)
            layer = net.message
            blank = t.x.new_zeros(len(t.x), 64)
            write = net.with_residual(t, edges, blank, arm)
            self.assertFalse(write.any())
            w = torch.randn(write.shape, generator=torch.Generator().manual_seed(9))
            (write*w).sum().backward()
            self.assertGreater(int(layer.output.weight.grad.count_nonzero()), 0)
            self.assertEqual(int(layer.sender.weight.grad.count_nonzero()), 0)
            with torch.no_grad():
                layer.output.weight.normal_(generator=torch.Generator().manual_seed(18))
            net.zero_grad(set_to_none=True)
            delta = net.with_residual(t, edges, blank, arm)
            delta.square().sum().backward()
            for m in (layer.sender, layer.query, layer.output):
                self.assertGreater(float(m.weight.grad.norm()), 0., arm)
            self.assertIsNone(layer.context.weight.grad)
            self.assertFalse(delta[~available(self.flags, arm)[t.owner.numpy()]].any())

    def test_ordinary_oracle_and_stratum_equivalence(self):
        _, t, edges = self.args
        left, right = edges[:2]
        u = torch.randn(len(t.d), 16, dtype=torch.double, generator=torch.Generator().manual_seed(19))
        ref = torch.zeros_like(u)
        a = t.x[:, 3].long()
        for i in range(len(u)):
            keep = (t.owner[left] == t.owner[i]) & (left != i) & (right != i)
            src, dst = left[keep], right[keep]
            typ = 2*a[src]+a[dst]
            edge = u[src]*u[dst].roll(1, 1)
            same = (t.d[src] == t.d[i]) & (t.d[dst] == t.d[i])
            for code in typ.unique():
                h = edge[typ == code]
                ref[i] += (h-h.mean(0))[same[typ == code]].sum(0)
            ref[i] /= max(1, len(src))**.5
        self.assertTrue(torch.allclose(ref, contrast(t, edges, u, "O"), atol=1e-12, rtol=0))
        pure = (t.owner == 11) | (t.owner == 14)
        self.assertTrue(torch.equal(contrast(t, edges, u, "B")[pure], contrast(t, edges, u, "F")[pure]))

    def test_no_label_routing_and_bad_chain(self):
        self.graphs.v["y"].fill_(7)
        self.assertEqual(structure(self.graphs, noop)[1], self.info)
        self.assertTrue(all(self.info["counts"].values()))
        self.graphs.v["dst"][0] = 0
        with self.assertRaisesRegex(ValueError, "chain"):
            structure(self.graphs, noop)

    def test_baseline_parity_and_short_flows(self):
        for arm in ARMS:
            net = ResidualOrdered(arm, 43)
            self.assertEqual(digest(net.state_dict()), digest(JointOrdered("M2", 43).state_dict()))
            net.eval()
            with torch.no_grad():
                net.message.output.weight.fill_(.2)
                ids = [0, 0] if arm == "A" else [0, 1, 2, 7]
                if arm in ("B", "B10", "F"):
                    ids.append(3)
                args, _ = self.graphs.batch(ids, CPU)
                self.assertTrue(torch.equal(net.packet_message(*args), net.message(args[1], "Z2")))

    def test_length_attribution_and_joint_draws(self):
        y = np.tile(np.arange(8), 3)
        n = np.where(np.arange(len(y)) < 8, 10, 11)
        a, b = y.copy(), y.copy()
        a[10] = 5
        b[:2] = 6
        g = np.arange(len(y))
        g[-1] = 7
        v = stats.lengths(y, n, a, b)
        self.assertGreater(v["ten_pp"], 0)
        self.assertLess(v["other_pp"], 0)
        self.assertLess(v["excluding_ten_pp"], 0)
        self.assertAlmostEqual(v["ten_pp"]+v["other_pp"], stats.f1(y, a)-stats.f1(y, b))
        self.assertEqual(stats.lengths(y, np.ones_like(n), a, b)["ten_pp"], 0.)
        self.assertIsNone(stats.lengths(y, n*0+10, a, b)["excluding_ten_pp"])
        sims = draws(np.stack([y, g], 1), {0:a, 1:b}, 5)
        rng = np.random.default_rng(42)
        for j in range(5):
            subset = np.concatenate([np.flatnonzero(g == t) for t in rng.integers(23, size=23)])
            for k, p in enumerate((a, b)):
                self.assertAlmostEqual(stats.f1(y[subset], p[subset]), sims[k][j])

    def test_locked_plan_and_invalid_upstream(self):
        cfg = run.protocol(REV)
        self.assertEqual((cfg["seeds"], list(cfg["arms"])), ([42, 43, 44], ["M2", "A", "O", "F", "B", "B10"]))
        self.assertEqual((cfg["epochs"], cfg["batch"], cfg["eval_batch"]), (150, 512, 256))
        self.assertEqual(cfg["partitions"], ["train", "val"])
        with patch.object(run, "snapshot") as mock:
            mock.return_value.data.return_value = b"wrong"
            with self.assertRaisesRegex(ValueError, "receipt"):
                run.upstream(None)


class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.tmp.name)
        cls.train = graphs()
        cls.val = graphs()
        cls.cfg, cls.flags, cls.rows = fixture(cls.val)
        cls.files = run.paired_runs(cls.work, cls.cfg, cls.train, cls.val, cls.rows, cls.flags,
                                    graphs, CPU, noop, lambda x: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def race(self, name, seed=43):
        return Race(self.work/name, dict(self.cfg, seed=seed), self.train, self.val, CPU, noop, 2, 8,
                    seed_value=seed, arms=ARMS, model_factory=ResidualOrdered)

    def test_evidence_and_recount(self):
        self.assertEqual(set(self.files), set(report.RESULT))
        self.assertEqual(report.rebuild(self.files, self.cfg), self.files)
        self.assertTrue(all(x["updates"] == 6 for x in run.progress(self.work).values()))
        audit = json.loads(self.files["audit.json"])
        self.assertEqual(audit["verified_endpoints"], 36)
        self.assertEqual(audit["frozen_endpoints"], 30)
        self.assertEqual(len(audit["sha256"]), 32)
        self.assertEqual(len({json.loads(self.files[f"seed{s}/ledger.json"])[1]["order"] for s in SEEDS}), 3)
        summary = json.loads(self.files["summary.json"])
        for tag in TAGS:
            for key, row in summary["combined"][tag].items():
                by_seed = [r["endpoints"][tag]["contrasts"][key] for r in summary["runs"].values()]
                self.assertEqual(row["mean_pp"], float(np.mean([r["delta_pp"] for r in by_seed])))
                self.assertAlmostEqual(row["mean_pp"], row["ten_pp"]+row["other_pp"])
        with self.assertRaises(ValueError):
            run.audit(self.files, REV)  # toy config must never pass the production budget

    @torch.no_grad()
    def test_frozen_swaps_match_independent_forwards(self):
        args, y = self.val.batch(range(self.val.size), CPU)
        saved = unpack(self.files["seed44/frozen.npz"])
        for arm, views in VIEWS.items():
            state = torch.load(self.work/"seed44"/"models"/arm/"last.pt", map_location=CPU,
                               weights_only=True)["state"]
            for j, view in enumerate(views):
                m = ResidualOrdered(view, 44).eval()
                m.load_state_dict(state)
                logits = m(*args)
                nll = -logits[torch.arange(len(y)), y].numpy()
                np.testing.assert_allclose(nll, saved[f"last_{arm}_nll"][:, j], atol=1e-6, rtol=0)
                np.testing.assert_array_equal(logits.argmax(1).numpy(), saved[f"last_{arm}_pred"][:, j])
                if j == 0:
                    p = logits.exp()
                else:
                    dp = (p-logits.exp()).abs().amax(1).numpy()
                    np.testing.assert_allclose(dp, saved[f"last_{arm}_prob_change"][:, j-1], atol=1e-7, rtol=0)

    def test_tamper_refused(self):
        for key in (report.FLAGS, "seed44/validation/B.u8.gz"):
            bad = dict(self.files)
            bad[key] = gzip.compress(bytes([255])+gzip.decompress(bad[key])[1:])
            with self.assertRaises(ValueError):
                report.rebuild(bad, self.cfg)
        frozen = "seed42/frozen.npz"
        z = unpack(self.files[frozen])
        z["last_B_peak"][0, 1] = 1.
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            report.rebuild({**self.files, frozen: pack(z)}, self.cfg)
        checks = "seed42/checks.json"
        bad = json.loads(self.files[checks])
        bad["initial"]["parameters"]["B10"] += 1
        with self.assertRaisesRegex(ValueError, "parameter"):
            report.rebuild({**self.files, checks: dump(bad)}, self.cfg)
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, frozen: self.files["seed43/frozen.npz"]}, self.cfg)

    def test_interrupt_and_partial_batch_rollback(self):
        race = self.race("interrupted")
        def stop():
            if race.updates == 1:
                raise InterruptedError("SIGTERM")
        race.stop = stop
        with self.assertRaises(InterruptedError):
            race.fit()
        race = self.race("interrupted")
        self.assertEqual(race.updates, 1)
        step = race.step
        def abort(k, args, y):
            step(k, args, y)
            if race.updates == 2 and k == "B":
                raise RuntimeError("partial arm")
        race.step = abort
        with self.assertRaisesRegex(RuntimeError, "partial"):
            race.fit()
        with self.assertRaisesRegex(ValueError, "drift"):
            self.race("interrupted", seed=44)
        resumed = self.race("interrupted")
        self.assertEqual(resumed.updates, 2)
        resumed.fit()
        completed = self.race("seed43")
        with patch.object(completed, "step", side_effect=AssertionError):
            completed.fit()
        self.assertEqual(resumed.s["history"], completed.s["history"])
        for k in ARMS:
            self.assertEqual(digest(resumed.nets[k].state_dict()), digest(completed.nets[k].state_dict()))
            self.assertEqual(digest(resumed.s["best"][k]["state"]), digest(completed.s["best"][k]["state"]))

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
        def audit(files, rev):
            self.assertEqual(report.rebuild(files, self.cfg), files)
        with patch.object(run, "audit", audit), \
                patch("time.sleep"), \
                patch.object(run, "compute", side_effect=[InterruptedError("demo"), self.files.copy()]) as compute:
            with self.assertRaises(InterruptedError):
                run.main(repo, REV)
            run.main(repo, REV)
            run.main(repo, REV)
            self.assertEqual(compute.call_count, 2)
            private = repo/"tmp"/(run.OUT+"-"+REV)
            self.assertTrue(list(private.glob("*.sent")))
            state = json.loads((private/"state.json").read_bytes())
            self.assertTrue(state["verified"])
            self.assertNotEqual(state["first"], state["final"])
            self.assertEqual(len(state["ready"]), len(report.RESULT))
            with run.FileLock(str(repo/"tmp"/(run.OUT+".lock"))):
                with patch.object(run, "publish_run", side_effect=AssertionError):
                    run.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
