"""CPU-only miniature graphs and an opt-in, file-only publication rehearsal."""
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

import add_pair_report as report
import add_pair_stats as stats
import run_add_pair_s42 as run
from add_pair_replay import PARTS, TAGS, VIEWS, compare
from directional_cf_report import pack, unpack
from directional_joint_train import digest
from dpti_replay import dump
from scales_joint_support import structure
from test_directional_joint import tiny_config, noop, REV
from test_scales_joint import graphs, CPU
from xgnid.add_pair import ARMS, CANDIDATE, build_model
from xgnid.paired_fusion import PairedOrdered


class Design(unittest.TestCase):
    def test_only_seed42(self):
        cfg = run.protocol(REV)
        self.assertEqual((cfg["seed"], cfg["seeds"], cfg["epochs"], cfg["batch"]), (42, [42], 150, 512))
        self.assertEqual(list(cfg["arms"]), ["M2", "Add", "Pair", "AddPair"])
        self.assertEqual(cfg["partitions"], ["train", "val"])
        self.assertEqual(cfg["pair_weight"], .5)
        self.assertEqual(cfg["primary"], "AddPair-Add@150")
        self.assertEqual(cfg["required_comparisons"], ["AddPair-Add", "AddPair-Pair", "AddPair-M2"])
        self.assertEqual(cfg["added_parameters"], dict(M2=0, Add=2304, Pair=2304, AddPair=2304))
        self.assertEqual((cfg["bootstrap"], cfg["tail"], run.UPDATES * 4), (2000, 30, 126600))
        self.assertEqual((len(PARTS), len(report.RESULT), len(set(report.RESULT))), (8, 47, 47))
        self.assertFalse(cfg["test_reads"] or cfg["automatic_followup"])
        self.assertFalse(any(s.endswith(".pt") or "seed4" in s and "seed42/" not in s for s in report.RESULT))
        with self.assertRaises(ValueError):
            run.verify_prior({}, {}, b"wrong")
        with self.assertRaises(ValueError):
            build_model("Row", 42)

    def test_originals_and_zero_start(self):
        data = graphs()
        args, _ = data.batch(range(data.size), CPU)
        with torch.no_grad():
            ref = PairedOrdered("M2", 42).eval()
            scores = ref(*args)
            for k in ARMS:
                model = build_model(k, 42).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()), 869000)
                self.assertEqual(digest(model.state_dict()), digest(ref.state_dict()))
                self.assertTrue(torch.equal(model(*args), scores))
                if k != CANDIDATE:
                    self.assertIs(type(model), PairedOrdered)
                residual = model.fusion.residual
                self.assertEqual(sum(p.numel() for p in residual.parameters()), 2304)

    def test_shared_components_and_gradients(self):
        torch.manual_seed(123)
        head = build_model(CANDIDATE, 42).fusion
        module = head.residual
        with torch.no_grad():
            module.write.normal_(std=.03)
        f, p, gate = torch.randn(3, 13, 32)
        gate = gate.sigmoid().requires_grad_()
        a, c = head.components(f, p, gate)
        self.assertTrue(torch.equal(a, module(f, p, gate, "Add")))
        self.assertTrue(torch.equal(c, .5 * module(f, p, gate, "Pair")))
        params = tuple(module.parameters())
        direction = torch.randn_like(a)
        def grad(x):
            return torch.autograd.grad((x * direction).sum(), params, retain_graph=True)
        for ga, gc, joint in zip(grad(a), grad(c), grad(a+c)):
            self.assertGreater(ga.abs().sum(), 0)
            self.assertGreater(gc.abs().sum(), 0)
            torch.testing.assert_close(ga + gc, joint)
        self.assertGreater(torch.autograd.grad(c.square().sum(), gate)[0].abs().sum(), 0)
        with torch.no_grad():
            # A constant side of the affinity removes Pair without disabling Add.
            module.scale[0].zero_()
            module.offset[0].zero_()
            clean, part = head.components(f, p, torch.full_like(gate, .5))
            self.assertGreater(clean.abs().max(), .01)
            self.assertLess(part.abs().max(), 1e-5)

    def test_all_frozen_views(self):
        torch.manual_seed(96)
        head = build_model(CANDIDATE, 42).fusion.requires_grad_(False).eval()
        head.residual.write.normal_(std=.05)
        f, p, fd, pd, g, z = torch.randn(6, 19, 32)
        g = g.sigmoid()
        logits, norms = compare(head, (f, p, g, z), (fd, pd))
        def parts(x, y):
            return head.residual(x, y, g, "Add"), .5 * head.residual(x, y, g, "Pair")
        a, c = parts(f, p)
        b, d = parts(f, pd)
        e, h = parts(fd, p)
        j, l = parts(fd, pd)
        ii = a + c
        refs = dict(ii=ii, off=ii*0, ij=b+d, ji=e+h, jj=j+l, additive=(b+d)+((e+h)-(j+l)),
                    no_pair=a, no_add=c, pair_ij=a+d, pair_ji=a+h, pair_jj=a+l,
                    norm_add=a * (ii.norm(dim=1) / a.norm(dim=1))[:, None])
        self.assertEqual(tuple(refs), VIEWS[CANDIDATE])
        for idx, value in enumerate(refs.values()):
            torch.testing.assert_close(logits[:, idx], head.classify(z+value), rtol=0, atol=0)
        torch.testing.assert_close(refs["additive"], a+d+h-l)
        torch.testing.assert_close(norms[:, 1], (c-d-h+l).norm(dim=1))
        self.assertGreater(norms[:, 1].max(), .01)
        self.assertTrue(torch.isfinite(logits).all())


class Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        data = cls.data = graphs()
        rows = cls.rows = data.conditions(data)
        plan, desc = structure(data, noop, True)
        cls.plan = plan
        cfg = cls.cfg = dict(run.protocol(REV), **tiny_config(data, rows))
        cfg.update(arms=ARMS, tail=2, protocol=run.LOCK, prior_results=run.FINAL, eval_batch=5,
                   preparation_seconds=0., support=dict(train=desc, val=desc))
        for name in ("directional_joint_train.EVAL", "paired_fusion_replay.EVAL"):
            change = patch(name, 5)
            change.start()
            cls.addClassCleanup(change.stop)
        cls.files = run.paired_runs(cls.work/"done", cfg, data, data, rows, plan, graphs, CPU, noop, lambda _: None)

    def race(self, name):
        return run.race_for(self.work/name, self.cfg, self.data, self.data, CPU, noop)

    def test_rebuild_all_epochs(self):
        self.assertEqual(report.rebuild(self.files, self.cfg), self.files)
        self.assertEqual(set(self.files), set(report.RESULT))
        summary = json.loads(self.files["summary.json"])
        self.assertEqual(summary["total_updates"], 32)
        self.assertEqual(summary["seed"], 42)
        self.assertEqual(summary["adam_parameters"], report.ADAM)
        with self.assertRaises(ValueError):
            run.verify_config(self.cfg, REV)
        metrics = json.loads(self.files[report.METRICS])
        y = np.array(self.rows)[:, 0]
        def f1(p):
            return 100*sum(2*np.sum((p == y) & (y == j))/max(1, np.sum(p == j)+np.sum(y == j))
                           for j in range(8))/8
        for k in ARMS:
            preds = np.frombuffer(gzip.decompress(self.files["seed42/"+report.TRACES[k]]),
                                  np.uint8).reshape(3, -1)
            values = [f1(p) for p in preds]
            arm = metrics["arms"][k]
            self.assertAlmostEqual(values[-1], 100 * arm["last"]["macro_f1"])
            self.assertEqual(arm["best"]["epoch"], 1+int(np.argmax(values[1:])))
            self.assertAlmostEqual(np.mean(values[1:]), metrics["tail"]["arms"][k]["mean_pct"])
        self.assertEqual(len(summary["contrasts"]), 6)
        for a, b in stats.PAIRS:
            delta = summary["arm_scores"][a]["last_pct"] - summary["arm_scores"][b]["last_pct"]
            self.assertAlmostEqual(delta, summary["contrasts"][a+"-"+b]["delta_pp"])

    def test_recount_interventions(self):
        y = np.asarray(self.rows)[:, 0]
        matched = self.plan.table[:, -2] != np.arange(len(y))
        self.assertTrue(matched.any() and (~matched).any())
        metrics = json.loads(self.files[report.METRICS])
        for tag in TAGS:
            ep = metrics["endpoints"][tag]
            for k in ARMS:
                parts = [unpack(self.files["seed42/"+name]) for name in PARTS[tag, k]]
                scores = np.concatenate([p["scores"] for p in parts]).astype(float)
                self.assertEqual(scores.shape, (len(y), len(VIEWS[k]), 8))
                lp = scores[np.arange(len(y)), :, y]
                for j, key in enumerate(VIEWS[k][1:], 1):
                    view = ep["frozen"][k]["views"][key]
                    use = np.ones_like(matched) if key in ("off", "no_pair", "no_add", "norm_add") else matched
                    self.assertEqual(view["n"], use.sum())
                    self.assertAlmostEqual(view["nll_gain"], (lp[use, 0]-lp[use, j]).mean())
                    preds = scores[use].argmax(2)
                    net = (preds[:, 0] == y[use]).sum() - (preds[:, j] == y[use]).sum()
                    self.assertEqual(view["fixed"] - view["lost"], net)
            same = ep["matched_comparisons"]["all_matched"]
            self.assertEqual(same["n"], matched.sum())
            for k in ("Pair", "Add"):
                x = ep["subgroups"]["donor"]["pairs"]["AddPair-"+k]
                self.assertEqual(same["references"][k]["net"], x["fixed"] - x["lost"])

    def test_verdict_is_only_fixed_endpoint(self):
        item = json.loads(self.files[report.METRICS])
        ep = item["endpoints"]["last"]
        for k in stats.CONTROLS:
            key = CANDIDATE+"-"+k
            ep["contrasts"][key].update(delta_pp=.01, group_ci95_pp=[.001, .02])
            item["tail"]["contrasts"][key]["mean_pp"] = .02
        frozen = ep["frozen"][CANDIDATE]
        for v in frozen["views"].values():
            v["nll_gain"] = .004
        for group in ("matched", "unique"):
            frozen["strata"][group] = dict(gain=dict(additive=dict(mean=.1, equal_layout=.1)))
        self.assertTrue(stats.verdict(item)["strong_single_seed"])
        for k in stats.CONTROLS:
            ref = ep["contrasts"][CANDIDATE+"-"+k]
            ref["delta_pp"] = 0.
            self.assertFalse(stats.verdict(item)["independent"])
            self.assertFalse(stats.verdict(item)["single_seed_candidate"])
            ref["delta_pp"] = .01
        for k in stats.REQUIRED:
            ref = frozen["views"][k]
            ref["nll_gain"] = -.001
            self.assertFalse(stats.verdict(item)["usage"])
            ref["nll_gain"] = .02
        frozen["views"]["norm_add"]["nll_gain"] = -.001
        self.assertTrue(stats.verdict(item)["single_seed_candidate"])
        self.assertFalse(stats.verdict(item)["strong_single_seed"])
        frozen["views"]["pair_ij"] = None
        self.assertFalse(stats.verdict(item)["single_seed_candidate"])

    def test_partial_batch_and_optimizer_recovery(self):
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
            if race.updates == 2 and k == "Pair":
                raise RuntimeError("partial")
        race.step = abort
        with self.assertRaisesRegex(RuntimeError, "partial"):
            race.fit()
        self.assertEqual(run.progress(self.work/"broken")["42"]["updates"], 2)
        recovered = self.race("broken")
        recovered.fit()
        finished = self.race("done")
        self.assertEqual(recovered.s["history"], finished.s["history"])
        for k in ARMS:
            self.assertEqual(digest(recovered.nets[k].state_dict()), digest(finished.nets[k].state_dict()))
            self.assertEqual(digest(recovered.s["best"][k]["state"]), digest(finished.s["best"][k]["state"]))
            torch.testing.assert_close(recovered.opts[k].state_dict(), finished.opts[k].state_dict())
        with patch.object(run.RowRace, "step", side_effect=AssertionError):
            self.race("done").fit()
        with self.assertRaisesRegex(ValueError, "drift"):
            run.race_for(self.work/"broken", dict(self.cfg, source_commit="b"*40), self.data,
                         self.data, CPU, noop)
        with self.assertRaises(ValueError):
            run.race_for(self.work/"unused", dict(self.cfg, seed=48), self.data, self.data, CPU, noop)

    def test_tampering_and_receipts(self):
        for key in (report.FLAGS, "seed42/"+report.TRACES[CANDIDATE]):
            raw = gzip.decompress(self.files[key])
            with self.assertRaises(ValueError):
                report.rebuild({**self.files, key: gzip.compress(bytes([255])+raw[1:])}, self.cfg)
        key = "seed42/"+PARTS["last", CANDIDATE][0]
        chunk = unpack(self.files[key])
        chunk["scores"][0, 0] += .01
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, key: pack(chunk)}, self.cfg)
        key = "seed42/ledger.json"
        record = json.loads(self.files[key])
        record[1]["order"] = record[2]["order"]
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, key: dump(record)}, self.cfg)
        key = "seed42/checks.json"
        checks = json.loads(self.files[key])
        checks["adam_parameters"][CANDIDATE]["total"] += 1
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, key: dump(checks)}, self.cfg)
        with self.assertRaises(ValueError):
            run.receipt(self.files, REV, "abc")
        for bad in ({"leak.pt": b"unregistered"}, {"report.md": b"modified"}):
            with self.assertRaises(ValueError):
                run.receipt({**self.files, **bad}, REV, "b"*40)
        with patch.object(run, "prepare_joint", side_effect=AssertionError), \
                patch.object(run, "upstream", side_effect=ValueError("bad seal")):
            with self.assertRaisesRegex(ValueError, "bad seal"):
                run.compute(self.work, self.work, REV, noop, lambda _: None)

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
        old = repo/(".outputs-publish-" + "a"*32)
        old.mkdir()
        def stages():
            return set(repo.glob(".outputs-publish-*"))
        observed = []
        def audit(files, rev):
            observed.append(stages())
            self.assertEqual(report.rebuild(files, self.cfg), files)
        with patch.object(run, "audit", audit), \
                patch("time.sleep"), \
                patch.object(run, "compute", side_effect=[InterruptedError("demo"), self.files.copy()]) as compute:
            with self.assertRaises(InterruptedError):
                run.main(repo, REV)
            retained = stages()
            self.assertIn(old, retained)
            self.assertEqual(len(retained), 2)  # old directory and interruption archive
            run.main(repo, REV)
            self.assertEqual(len(observed[-1] - retained), 2)
            self.assertEqual(stages(), retained)
            run.main(repo, REV)
            self.assertEqual(stages(), retained)
            self.assertEqual(compute.call_count, 2)
            private = repo/"tmp"/(run.OUT+"-"+REV)
            self.assertTrue(list(private.glob("*.sent")))
            state = json.loads((private/"state.json").read_bytes())
            self.assertTrue(state["verified"])
            self.assertNotEqual(state["first"], state["final"])
            self.assertEqual(len(state["ready"]), len(report.RESULT))
            path = f"outputs/{state['directory']}/{run.RECEIPT}"
            raw = subprocess.check_output(["git","--git-dir",str(bare),"show",state["final"]+":"+path])
            end = json.loads(raw)
            self.assertEqual(end["result_commit"],state["first"])
            self.assertEqual(end["sha256"],state["ready"])
            self.assertEqual(end["verified_endpoints"],8)
            self.assertEqual(end["total_updates"],32)
            self.assertTrue(end["recomputed_from_evidence"])
            self.assertEqual(end["seeds"],[42])
            with run.FileLock(str(repo/"tmp"/(run.OUT+".lock"))):
                with patch.object(run, "publish_run", side_effect=AssertionError):
                    run.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
