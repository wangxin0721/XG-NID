"""S42 only. CPU synthetic graphs and an isolated file-only publication round trip."""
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

import pair_final_report as report
import pair_final_stats as stats
import run_pair_final_s42 as run
from pair_final_design import ARMS, CORE, PAIRS, ADAM, PARAMETERS, build_model
from pair_final_replay import FIXED, PARTS, TAGS, VIEWS, SWITCHES, switch_batch
from directional_cf_report import pack, unpack
from directional_joint_train import digest
from dpti_replay import dump
from scales_joint_support import structure
from test_directional_joint import tiny_config, noop, REV
from test_scales_joint import graphs, CPU
from xgnid.directional_joint import JointOrdered
from xgnid.paired_fusion import PairedOrdered


class Design(unittest.TestCase):
    def test_lock(self):
        cfg = run.protocol(REV)
        self.assertEqual((cfg["seed"], cfg["seeds"], cfg["epochs"], cfg["batch"], cfg["eval_batch"]),
                         (42, [42], 150, 512, 256))
        self.assertEqual(list(cfg["arms"]), "M0 Equal D32 M2 Add Row Uniform NoGate NoOrder Single Point Pair".split())
        self.assertEqual(cfg["partitions"], ["train", "val"])
        self.assertEqual(cfg["primary"], "Pair-M2@150")
        self.assertEqual(cfg["required_comparisons"], ["Pair-M2", "Pair-Add", "Pair-Row", "Pair-Uniform"])
        self.assertEqual((len(PAIRS), len(set(PAIRS)), len(PARTS), len(report.RESULT)), (21, 21, 24, 95))
        self.assertEqual(len(set(report.RESULT)), len(report.RESULT))
        self.assertEqual((cfg["bootstrap"], cfg["tail"], run.UPDATES*len(ARMS)), (2000, 30, 379800))
        self.assertFalse(cfg["test_reads"] or cfg["automatic_followup"])
        self.assertFalse(any(s.endswith(".pt") or "seed4" in s and "seed42/" not in s for s in report.RESULT))
        self.assertEqual({ADAM[k]["total"] for k in ["Add","Row","Uniform","Point","Pair"]}, {842824})
        with self.assertRaises(ValueError):
            run.verify_prior({}, {}, b"wrong")
        for k, seed in (("AddPair", 42), ("Pair", 43)):
            with self.assertRaises(ValueError):
                build_model(k, seed)

    @torch.no_grad()
    def test_original_graphs_and_zero_start(self):
        data = graphs()
        args, _ = data.batch(range(data.size), CPU)
        base = PairedOrdered("M2", 42).eval()
        scores = base(*args)
        for k in ARMS:
            model = build_model(k, 42).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETERS[k])
            self.assertTrue(torch.equal(model(*args), scores))
            if k in CORE + ("Pair",):
                self.assertIs(type(model), PairedOrdered)
                self.assertEqual(model.fusion.arm, k)
                self.assertEqual(model.readout.mode, "ordered")
                self.assertFalse(getattr(model, "skip_ordered", False))
                self.assertEqual(digest(model.state_dict()), digest(PairedOrdered(k, 42).state_dict()))
            if k == "M0":
                self.assertIsNone(model.message)
                self.assertTrue(torch.equal(model(*args), JointOrdered("M0", 42).eval()(*args)))

    @torch.no_grad()
    def test_fixed_switches_against_independent_models(self):
        torch.manual_seed(134)
        data = graphs()
        args, _ = data.batch(range(data.size), CPU)
        model = build_model("Pair", 42).eval()
        for p in (model.readout.output.weight, model.message.output.weight, model.fusion.residual.write,
                  model.fusion.gate[-1].weight, model.fusion.gate[-1].bias):
            p.normal_(std=.08)
        before = digest(model.state_dict())
        scores, counts = switch_batch(model, args)
        self.assertEqual(model.readout.mode, "ordered")
        self.assertEqual(before, digest(model.state_dict()))
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))
        for i, key in enumerate(SWITCHES):
            if key == "half_direct":
                continue
            ref = build_model(dict(native="Pair", half_both="NoGate").get(key, key), 42).eval()
            ref.load_state_dict(model.state_dict())
            torch.testing.assert_close(scores[:, i], ref(*args), atol=1.e-6, rtol=0)
        self.assertTrue((counts[:, 1] == 0).any() and (counts[:, 1] > 0).any())
        self.assertTrue((scores[:, 1:] != scores[:, :1]).any(2).any(0).all())
        self.assertTrue(torch.equal(scores[counts[:, 0] == 0, 5], scores[counts[:, 0] == 0, 0]))
        for i in (6, 7):
            torch.testing.assert_close(scores[counts[:, 1] == 0, i], scores[counts[:, 1] == 0, 0])

    @torch.no_grad()
    def test_real_bypasses(self):
        data = graphs()
        args, _ = data.batch(range(data.size), CPU)
        for k in ("Equal", "NoGate"):
            net = build_model(k, 42)
            with patch.object(net.fusion.gate, "forward", side_effect=AssertionError):
                net(*args)
        for k in ("D32", "Equal", "NoOrder"):
            net = build_model(k, 42)
            with patch.object(net.readout, "forward", side_effect=AssertionError):
                net(*args)
        net = build_model("Single", 42)
        with patch.object(net.readout.context, "forward", side_effect=AssertionError):
            net(*args)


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
        self.assertEqual(summary["total_updates"], 96)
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
        self.assertEqual(len(summary["contrasts"]), 21)
        for a, b in PAIRS:
            delta = summary["arm_scores"][a]["last_pct"] - summary["arm_scores"][b]["last_pct"]
            self.assertAlmostEqual(delta, summary["contrasts"][a+"-"+b]["delta_pp"])

    def test_interaction_and_intervals(self):
        item = json.loads(self.files[report.METRICS])
        y, group = np.array(self.rows).T[:2]
        size = len(np.unique(group))
        rng = np.random.default_rng(42)
        columns = ["Pair", "M2", "NoOrder", "D32"]
        pred = {k: np.frombuffer(gzip.decompress(self.files["seed42/"+report.TRACES[k]]),
                                 np.uint8).reshape(3, -1)[-1] for k in columns}

        def values(idx):
            def score(p):
                a, b = y[idx], p[idx]
                return 25*sum(np.sum((a==i)&(b==i))/max(1,np.sum(a==i)+np.sum(b==i)) for i in range(8))
            full, base, no, plain = (score(pred[k]) for k in columns)
            return [full-base, (full-base)-(no-plain)]
        draws = []
        for _ in range(self.cfg["bootstrap"]):
            chosen = rng.integers(size, size=size)
            draws.append(values(np.concatenate([np.flatnonzero(group==i) for i in chosen])))
        ep = item["endpoints"]["last"]
        for i, field in enumerate((ep["contrasts"]["Pair-M2"], ep["interaction"])):
            self.assertAlmostEqual(field["delta_pp"], values(np.arange(len(y)))[i])
            np.testing.assert_allclose(field["group_ci95_pp"], np.percentile(np.array(draws)[:,i], [2.5,97.5]),
                                       rtol=0, atol=1.e-10)

    def test_recount_interventions(self):
        y = np.asarray(self.rows)[:, 0]
        matched = self.plan.table[:, -2] != np.arange(len(y))
        self.assertTrue(matched.any() and (~matched).any())
        metrics = json.loads(self.files[report.METRICS])
        for tag in TAGS:
            ep = metrics["endpoints"][tag]
            for k in ARMS:
                chunks = [unpack(self.files["seed42/"+name]) for name in PARTS[tag, k]]
                scores = np.concatenate([p["scores"] for p in chunks]).astype(float)
                self.assertEqual(scores.shape, (len(y), len(VIEWS[k]), 8))
                lp = scores[np.arange(len(y)), :, y]
                for j, key in enumerate(VIEWS[k][1:], 1):
                    view = ep["frozen"][k]["views"][key]
                    use = np.ones_like(matched) if key == "off" else matched
                    self.assertEqual(view["n"], use.sum())
                    self.assertAlmostEqual(view["nll_gain"], (lp[use, 0]-lp[use, j]).mean())
                    preds = scores[use].argmax(2)
                    net = (preds[:, 0] == y[use]).sum() - (preds[:, j] == y[use]).sum()
                    self.assertEqual(view["fixed"] - view["lost"], net)
            switches = unpack(self.files["seed42/"+FIXED[tag]])
            lp = switches["scores"].astype(float)[np.arange(len(y)), :, y]
            edges, pairs = switches["counts"].T
            for j, name in enumerate(SWITCHES[1:], 1):
                use = {"Single": pairs>0, "Point": pairs>0, "NoOrder": edges>0}.get(name, y>=0)
                v = ep["switches"]["views"][name]
                self.assertAlmostEqual(v["all"]["nll_gain"], (lp[:, 0]-lp[:, j]).mean())
                self.assertAlmostEqual(v["eligible"]["nll_gain"], (lp[use, 0]-lp[use, j]).mean())

    def test_separate_assessments(self):
        item = json.loads(self.files[report.METRICS])
        ep = item["endpoints"]["last"]
        for k in CORE:
            ep["contrasts"]["Pair-"+k]["delta_pp"] = .001
        for v in ep["frozen"]["Pair"]["views"].values():
            v["nll_gain"] = .002
        self.assertTrue(stats.assess(item)["independent"])
        for k in CORE:
            ref = ep["contrasts"]["Pair-"+k]
            ref["delta_pp"] = 0.
            self.assertFalse(stats.assess(item)["independent"])
            self.assertTrue(stats.assess(item)["usage"])
            ref["delta_pp"] = .001
        ep["frozen"]["Pair"]["views"]["additive"] = None
        self.assertTrue(stats.assess(item)["independent"])
        self.assertFalse(stats.assess(item)["usage"])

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
            if race.updates == 2 and k == "Row":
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
        with patch.object(run.FinalRace, "step", side_effect=AssertionError):
            self.race("done").fit()
        with self.assertRaisesRegex(ValueError, "drift"):
            run.race_for(self.work/"broken", dict(self.cfg, source_commit="b"*40), self.data,
                         self.data, CPU, noop)
        with self.assertRaises(ValueError):
            run.race_for(self.work/"unused", dict(self.cfg, seed=48), self.data, self.data, CPU, noop)

    def test_tampering_and_receipts(self):
        for key in (report.FLAGS, "seed42/"+report.TRACES["Pair"]):
            raw = gzip.decompress(self.files[key])
            with self.assertRaises(ValueError):
                report.rebuild({**self.files, key: gzip.compress(bytes([255])+raw[1:])}, self.cfg)
        key = "seed42/"+PARTS["last", "Pair"][0]
        chunk = unpack(self.files[key])
        chunk["scores"][0, 0] += .01
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, key: pack(chunk)}, self.cfg)
        key = "seed42/"+FIXED["best"]
        chunk = unpack(self.files[key])
        chunk["counts"][0, 1] = 55
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, key: pack(chunk)}, self.cfg)
        key = "seed42/ledger.json"
        record = json.loads(self.files[key])
        record[1]["order"] = record[2]["order"]
        with self.assertRaises(ValueError):
            report.rebuild({**self.files, key: dump(record)}, self.cfg)
        key = "seed42/checks.json"
        checks = json.loads(self.files[key])
        checks["adam_parameters"]["Pair"]["total"] += 1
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
            self.assertEqual(end["verified_endpoints"],24)
            self.assertEqual(end["total_updates"],96)
            self.assertTrue(end["recomputed_from_evidence"])
            self.assertEqual(end["seeds"],[42])
            with run.FileLock(str(repo/"tmp"/(run.OUT+".lock"))):
                with patch.object(run, "publish_run", side_effect=AssertionError):
                    run.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
