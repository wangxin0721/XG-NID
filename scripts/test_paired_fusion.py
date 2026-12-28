"""Synthetic CPU tests. Optional end-to-end archive test permits file:// only."""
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
from torch.nn import functional as F

from directional_cf_report import pack, unpack
from directional_joint_train import digest
from dpti_replay import dump
import paired_fusion_report as report
from paired_fusion_replay import interventions, VIEWS
from paired_fusion_stats import decision, stratified
import run_paired_fusion as run
from test_directional_joint import tiny_config, noop, REV
from test_scales_joint import graphs, CPU
from xgnid.directional_joint import JointOrdered
from xgnid.paired_fusion import (ARMS, EXTRA, PairedOrdered, PairResidual,
                                 marginals, contrasts)


class Algebra(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(113)
        self.f, self.p, self.g = torch.randn(3, 7, 32, dtype=torch.double)
        self.g = self.g.sigmoid()
        self.g[0].zero_()
        self.g[1].fill_(1.)

    def test_joint_plan_and_additive_invariance(self):
        a, b = marginals(self.g)
        k = torch.rand(7, 32, 32, dtype=torch.double)
        h, other = contrasts(k, a, b)
        self.assertIs(h, other)
        pi = (1+h/2)*a[:, :, None]*b[:, None, :]
        self.assertTrue(torch.all(pi >= 0))
        torch.testing.assert_close(pi.sum(2), a, rtol=0, atol=1.e-14)
        torch.testing.assert_close(pi.sum(1), b, rtol=0, atol=1.e-14)
        additive = self.f[:, :, None]+self.p[:, None, :]
        torch.testing.assert_close(contrasts(additive, a, b)[0], torch.zeros_like(h), atol=1.e-14, rtol=0)
        torch.testing.assert_close(contrasts(k+additive, a, b)[0], h, atol=1.e-14, rtol=0)
        row, col = contrasts(k, a, b, True)
        self.assertGreater(float((row-col).abs().max()), .01)
        self.assertLess(float((row@b.unsqueeze(2)).abs().max()), 1.e-14)
        self.assertLess(float((a.unsqueeze(1)@col).abs().max()), 1.e-14)

    def test_literal_expectations_and_collapse(self):
        m = PairResidual().double()
        a, b = marginals(self.g)
        lhs, rhs = m.messages(self.f, self.p, self.g, "Pair")
        for i, (x, y) in enumerate(zip(self.f, self.p)):
            q, k = F.layer_norm(x, (32,)), F.layer_norm(y, (32,))
            kernel = torch.exp(-(q[:, None]-k[None, :]).square()/2)
            value = torch.tanh(q[:, None]+k[None, :])
            eye = torch.eye(32, dtype=x.dtype)
            centered = (eye-a[i][None, :]) @ kernel @ (eye-b[i][:, None])
            prior = torch.outer(a[i], b[i])
            joint = prior*(1+.5*centered)
            excess = joint*value-prior*value
            torch.testing.assert_close(lhs[i], excess.sum(1)/a[i])
            torch.testing.assert_close(rhs[i], excess.sum(0)/b[i])
        for x, y in ((self.f, self.p*0), (self.f*0, self.p)):
            sides = m.messages(x, y, self.g, "Pair")
            self.assertLess(max(float(z.abs().max()) for z in sides), 1.e-14)
        uniform = m.messages(self.f, self.p, self.g, "Uniform")
        self.assertGreater(float((lhs-uniform[0]).abs().max()), .001)
        torch.testing.assert_close(lhs[:2], uniform[0][:2])
        self.assertGreater(int(torch.linalg.matrix_rank(centered)), 1)

    def test_gate_gradients_and_mixed_difference(self):
        m = PairResidual().double()
        gate = self.g.clone().requires_grad_(True)
        self.assertFalse(m(self.f, self.p, gate, "Pair").any())
        with torch.no_grad():
            m.write.normal_(std=.05)
        for arm in VIEWS:
            r = lambda x, y: m(x, y, gate, arm)
            a, b = self.f.flip(0), self.p.flip(0)
            delta = r(self.f, self.p)-r(a, self.p)-r(self.f, b)+r(a, b)
            if arm == "Add":
                self.assertLess(float(delta.abs().max()), 1.e-13)
            else:
                self.assertGreater(float(delta.abs().max()), .001)
        val = m(self.f[2:], self.p[2:], gate[2:], "Pair")
        val.square().sum().backward()
        self.assertGreater(float(gate.grad.abs().sum()), .001)
        self.assertTrue(all(torch.all(p.grad.abs().sum(1)>0) for p in m.parameters()))
        torch.testing.assert_close(val[:1], m(self.f[2:3], self.p[2:3], gate[2:3], "Pair"))
        self.assertEqual(sum(p.numel() for p in m.parameters()), EXTRA)

    def test_frozen_four_corners(self):
        head = PairedOrdered("Pair").fusion.double().requires_grad_(False).eval()
        head.residual.write.normal_(std=.02)
        f, p, g = self.f, self.p, self.g
        z, y = g*f+(1-g)*p, torch.arange(len(f))
        fd, pd = f.roll(1, 0), p.roll(1, 0)
        scores, numbers = interventions(head, (f, p, g, z), (fd, pd), y)
        r = head.residual
        ii, ij, ji, jj = [r(x, w, g, "Pair") for x, w in ((f,p), (f,pd), (fd,p), (fd,pd))]
        for j, v in enumerate((ii, ii*0, ij, ji, jj, ij+ji-jj, r(f,p,g,"Row"), r(f,p,g,"Uniform"))):
            torch.testing.assert_close(scores[:,j], head.classify(z+v))
        h, delta = 1.e-6, ii-ij-ji+jj
        approx = (head.classify(z+h*delta)-head.classify(z-h*delta))/(2*h)
        torch.testing.assert_close(numbers[:,6], approx[torch.arange(len(f)), y], atol=1.e-7, rtol=0)

    def test_zero_and_original_graph_parity(self):
        data = graphs()
        args, _ = data.batch(range(data.size), CPU)
        base = JointOrdered("M2").eval()
        with torch.no_grad():
            base.readout.output.weight.normal_(std=.12)
            base.message.output.weight.normal_(std=.04)
            base.fusion.gate[-1].weight.normal_(std=.16)
            for arm in ARMS:
                model = PairedOrdered(arm).eval()
                missing = model.load_state_dict(base.state_dict(), strict=False)
                self.assertEqual(len(missing.missing_keys), 3)
                self.assertTrue(torch.equal(base(*args), model(*args)))
            self.assertEqual(sum(p.numel() for p in base.parameters()), 866696)

    def test_protocol_and_decision(self):
        self.assertEqual((run.UPDATES, run.EPOCHS), (8440, 40))
        self.assertEqual(run.protocol(REV)["partitions"], ["train", "val"])
        x = stratified(np.array([1.,1.,1.,-2.]), np.array([4,4,4,9]))
        self.assertEqual((x["mean"], x["equal_layout"], x["delete_min"]), (.25,-.5,-2.))
        pairs = {"Pair-"+arm:dict(delta_pp=.01, mean_pp=.01) for arm in ARMS if arm != "Pair"}
        replay = dict(Pair=dict(strata=dict(matched=dict(nonzero_four=4)),
                                views={k:dict(nll_gain=.01) for k in ("off","ij","additive")}))
        self.assertTrue(decision(pairs, pairs, replay)["replication_signal"])
        pairs["Pair-Uniform"]["delta_pp"] = 0
        self.assertFalse(decision(pairs, pairs, replay)["replication_signal"])
        replay["Pair"]["strata"]["matched"] = None
        self.assertFalse(decision(pairs, pairs, replay)["usage"])


class Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        x = cls.data = graphs()
        rows = cls.rows = x.conditions(x)
        plan, desc = run.structure(x, noop, True)
        cls.plan = plan
        cfg = dict(run.protocol(REV), **tiny_config(x, rows))
        cfg.pop("prior_results")
        cfg.update(arms=ARMS, tail=2, protocol=run.LOCK, preparation_seconds=0.,
                   support=dict(train=desc, val=desc))
        cls.cfg = cfg
        cls.files = run.paired_runs(cls.work/"complete", cfg, x, x, rows, plan, graphs, CPU, noop, lambda _:None)

    def race(self, name):
        return run.FusionRace(self.work/name, self.cfg, self.data, self.data, CPU, noop,
                              self.cfg["epochs"], self.cfg["batch"], arms=ARMS, model_factory=PairedOrdered)

    def test_recount_and_m2_parity(self):
        self.assertEqual(report.rebuild(self.files, self.cfg), self.files)
        summary = json.loads(self.files["summary.json"])
        self.assertGreater(summary["endpoints"]["last"]["frozen"]["Pair"]["strata"]["matched"]["n"],0)
        self.assertEqual(summary["updates_per_arm"], 8)
        finished = self.race("complete")
        with patch.object(finished, "step", side_effect=AssertionError):
            finished.fit()
        original = run.Race(self.work/"baseline", self.cfg, self.data, self.data, CPU, noop,
                            2, 8, arms={"M2":"Z2"})
        original.fit()
        actual = {k:v for k,v in finished.nets["M2"].state_dict().items() if "residual." not in k}
        self.assertEqual(digest(actual), digest(original.nets["M2"].state_dict()))
        for tag in ("last","best"):
            key = tag, "Pair"
            parts = [unpack(self.files[path]) for path in report.PARTS[key]]
            loss = np.concatenate([item["nll"] for item in parts]).astype(float)
            idx = self.plan.table[:, -2] != np.arange(self.data.size)
            stat = summary["endpoints"][tag]["frozen"]["Pair"]
            self.assertAlmostEqual(float((loss[idx,2]-loss[idx,0]).mean()), stat["views"]["ij"]["nll_gain"])
            four = -loss[idx,0]+loss[idx,2]+loss[idx,3]-loss[idx,4]
            self.assertAlmostEqual(float(four.mean()), stat["strata"]["matched"]["gains"]["four_logp"]["mean"])

    def test_interrupt_and_rollback(self):
        race = self.race("broken")
        def stop():
            if race.updates == 1:
                raise InterruptedError("SIGTERM")
        race.stop = stop
        with self.assertRaises(InterruptedError):
            race.fit()
        race = self.race("broken")
        self.assertEqual(race.updates, 1)
        step = race.step
        def abort(k, args, y):
            step(k, args, y)
            if race.updates == 2 and k == "Row":
                raise RuntimeError("partial")
        race.step = abort
        with self.assertRaisesRegex(RuntimeError, "partial"):
            race.fit()
        recovered, expected = self.race("broken"), self.race("complete")
        self.assertEqual(recovered.updates, 2)
        recovered.fit()
        self.assertEqual(recovered.s["history"], expected.s["history"])
        for k in ARMS:
            self.assertEqual(digest(recovered.nets[k].state_dict()), digest(expected.nets[k].state_dict()))
            self.assertEqual(digest(recovered.s["best"][k]["state"]), digest(expected.s["best"][k]["state"]))

    def test_tamper_rejected(self):
        for name in (report.FLAGS, report.TRACES["Pair"]):
            bad = gzip.compress(bytes([255])+gzip.decompress(self.files[name])[1:])
            with self.assertRaises(ValueError):
                report.rebuild({**self.files, name:bad}, self.cfg)
        name = report.PARTS["last","Row"][0]
        bad = unpack(self.files[name])
        bad["nll"][0,0] += 1.
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, name:pack(bad)}, self.cfg)
        bad = json.loads(self.files["checks.json"])
        bad["gradients"]["M2"][0]["fusion_update"][0] = 1
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, "checks.json":dump(bad)}, self.cfg)
        with self.assertRaises(ValueError):
            run.verify_config(self.cfg, REV)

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
