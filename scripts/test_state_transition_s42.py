"""S42 only. CPU synthetic graphs and an isolated file-only publication round trip."""
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import run_state_transition_s42 as run
import state_transition_report as report
from state_transition_replay import ARMS, ADAM, PARTS, VIEWS, cycle, interventions, replay_one
from directional_joint_train import digest
from dpti_replay import dump
from scales_joint_support import COLUMNS, structure
from test_directional_joint import tiny_config, noop, REV
from test_scales_joint import graphs, CPU
from xgnid.directional_joint import JointOrdered
from xgnid.ordered_transition_readout import attach_continuity
from xgnid.state_transition import StateWrite, build_model, rms, rotate


class Design(unittest.TestCase):
    def test_lock(self):
        cfg = run.protocol(REV)
        self.assertEqual((cfg["seed"], cfg["seeds"], cfg["epochs"], cfg["batch"], cfg["eval_batch"]),
                         (42, [42], 150, 512, 256))
        self.assertEqual(cfg["partitions"], ["train", "val"])
        self.assertEqual(cfg["test_reads"], 0)
        self.assertEqual(run.UPDATES*len(ARMS), 189900)
        self.assertEqual(cfg["required_comparisons"], ["B4-B0", "B4-B2", "B4-B3"])
        self.assertFalse(cfg["automatic_followup"])
        self.assertNotIn("B5", ARMS)
        with self.assertRaises(ValueError):
            build_model("B5")

    @torch.no_grad()
    def test_geometry_and_controls(self):
        g = torch.Generator().manual_seed(89)
        s, t, d, e = torch.randn(4, 6, 64, generator=g)
        u, v = (s-d/2), (s+d/2)
        torch.testing.assert_close((u+v)/2, s)
        torch.testing.assert_close(v-u, d)
        sep, local, cat = [StateWrite(k) for k in ("B3", "B4", "B2")]
        a = local.code(s)
        change = local.change(rms(d)).tanh()
        moved = rotate(change, a)
        torch.testing.assert_close(change.norm(dim=1), moved.norm(dim=1))
        torch.testing.assert_close(rotate(moved, -a), change)
        torch.testing.assert_close(rotate(-change, a), -moved)
        self.assertFalse(rotate(torch.zeros_like(change), a).any())
        torch.testing.assert_close(cat.mix(s, d),
                                   torch.nn.functional.linear(torch.cat((rms(s), rms(d)), 1),
                                       torch.cat((cat.state.weight, cat.change.weight), 1)).tanh())
        torch.testing.assert_close(local.mix(s, d, condition=torch.zeros_like(a)), sep.mix(s, d))
        torch.testing.assert_close(local.mix(s, d)+local.mix(s, -d), 2*local.mix(s, torch.zeros_like(d)))

        def mixed(op):
            return op.mix(s, d)-op.mix(s, e)-op.mix(t, d)+op.mix(t, e)
        self.assertLess(mixed(sep).abs().max(), 1e-6)
        self.assertGreater(mixed(local).abs().max(), .01)
        self.assertGreater(mixed(cat).abs().max(), .01)

    @torch.no_grad()
    def test_zero_and_length_boundaries(self):
        data = graphs()
        args, _ = data.batch(range(data.size), CPU)
        base = JointOrdered("M0").eval()
        for k in ARMS:
            net = build_model(k).eval()
            torch.testing.assert_close(net(*args), base(*args), atol=0, rtol=0)
        net = build_model("B4")
        x = net.encode(*args)
        with self.assertRaises(ValueError):
            net.classify(x, replacement=net.whole(x))
        net.eval()
        net.message.output.weight.copy_(torch.eye(16))
        net.readout.output.weight[:16].copy_(torch.eye(16))
        args, _ = data.batch([0, 1, 2, 9], CPU)
        x = net.encode(*args)
        self.assertEqual(x.lengths.tolist(), [0, 1, 2, 9])
        a, w = net.classify(x)
        b, w_global = net.classify(x, replacement=net.whole(x))
        torch.testing.assert_close(a[:2], b[:2])
        torch.testing.assert_close(w[0], w_global[0])
        self.assertGreater((w[1:]-w_global[1:]).abs().max(), 1.e-5)
        pooled, att = net.readout(x.query, x.steps, x.lengths, value_delta=w)
        self.assertEqual(att[0], 1.)
        self.assertFalse(pooled[0].any())
        self.assertGreater((pooled[1]-net.readout(x.query, x.steps, x.lengths)[0][1]).abs().max(), 0.)
        # Gaps and a coincidental shared middle id across flows cannot create a context.
        steps = attach_continuity(torch.zeros(4, 70), [0, 2, 3, 4], [1, 3, 4, 5], torch.tensor([2, 2]))
        self.assertEqual(steps[:, -1].tolist(), [0, 0, 1, 0])
        self.assertEqual(cycle(torch.arange(6), torch.tensor([0, 1, 3, 0, 2])).tolist(), [0, 2, 3, 1, 5, 4])
        self.assertEqual(len(cycle(torch.empty(0, 16), torch.tensor([0]))), 0)

    @torch.no_grad()
    def test_same_weights_isolate_condition_and_two_step_context(self):
        data = graphs()
        args, _ = data.batch([0, 1, 2, 9], CPU)
        local = build_model("B4").eval()
        local.message.output.weight.copy_(torch.eye(16))
        local.readout.output.weight[:16].copy_(torch.eye(16))
        x = local.encode(*args)
        for k, replacement in (("B6", local.whole(x)), ("B3", torch.zeros_like(local.whole(x)))):
            other = build_model(k).eval()
            other.load_state_dict(local.state_dict())
            torch.testing.assert_close(local.classify(x, replacement=replacement)[0], other(*args))
        # An unmatched recipient never takes a re-encoded copy from the cache.
        current = local.message.code(x.midpoint)
        wrong_cache = torch.full_like(current, 0.75)
        replaced = interventions(local, x, wrong_cache, torch.tensor([False, True, False, True]))["B5"]
        torch.testing.assert_close(replaced[x.owner == 2], current[x.owner == 2], rtol=0, atol=0)
        torch.testing.assert_close(replaced[x.owner == 1], wrong_cache[x.owner == 1])
        # A three-packet flow has two edge values and exactly one two-step value.
        _, write = local.classify(x)
        head = local.readout
        single = torch.nn.functional.gelu(head.edge(x.steps[1:3, :70]))+write[1:3]
        weights = torch.softmax(single @ head.query(x.query[2])/4, 0)
        context = torch.nn.functional.gelu(head.context(single.flatten()))
        expected = head.output(((weights[:, None]*single).sum(0)+context)/2)
        actual = head(x.query, x.steps, x.lengths, value_delta=write)[0][2]
        torch.testing.assert_close(actual, expected)
        with self.assertRaisesRegex(ValueError, "residual"):
            head(x.query, x.steps, x.lengths, value_delta=write[:1])
        # One empty edge set for the entire batch, including every frozen intervention.
        empty, _ = data.batch([0], CPU)
        x = local.encode(*empty)
        torch.testing.assert_close(local.classify(x, replacement=local.whole(x))[0], local(*empty))

    @torch.no_grad()
    def test_cross_flow_code_only(self):
        data = graphs()
        plan, _ = structure(data, noop, True)
        donor = plan.table[:, COLUMNS.index("donor")]
        n = data.v["n"].numpy()
        eligible = np.flatnonzero((donor != np.arange(data.size)) & (n >= 2))
        self.assertGreater(len(eligible), 0)
        net = build_model("B4").eval()
        net.message.output.weight.copy_(torch.eye(16))
        net.readout.output.weight[:16].copy_(torch.eye(16))
        raw = replay_one(net, data, plan.table, 5, CPU, noop)
        with np.load(io.BytesIO(raw)) as blob:
            idx = VIEWS.index("B5")
            self.assertGreater(blob["shifts"][idx-1, eligible].max(), 0)
            for i in eligible:
                recipient, _ = data.batch([i], CPU)
                source, _ = data.batch([donor[i]], CPU)
                x, d = net.encode(*recipient), net.encode(*source)
                expected, _ = net.classify(x, replacement=net.message.code(d.midpoint))
                np.testing.assert_allclose(expected[0].numpy(), blob["scores"][idx, i], atol=2e-5)
        data.v["y"] = (data.v["y"]+1)%8
        again, _ = structure(data, noop, True)
        np.testing.assert_array_equal(again.table, plan.table)
        self.assertEqual(raw, replay_one(net, data, again.table, 5, CPU, noop))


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
        change = patch("directional_joint_train.EVAL", 5)
        change.start()
        cls.addClassCleanup(change.stop)
        cls.files = run.paired_runs(cls.work/"done", cfg, data, data, rows, plan, graphs, CPU, noop, lambda _: None)

    def race(self, name):
        return run.race_for(self.work/name, self.cfg, self.data, self.data, CPU, noop)

    def test_rebuild_all_epochs(self):
        self.assertEqual(report.rebuild(self.files, self.cfg), self.files)
        self.assertEqual(set(self.files), set(report.RESULT))
        summary = json.loads(self.files["summary.json"])
        self.assertEqual(summary["total_updates"], 48)
        self.assertEqual(summary["adam_parameters"], ADAM)
        self.assertFalse(summary["decision"]["automatic_followup"])
        for endpoint in summary["endpoints"].values():
            self.assertEqual(endpoint["frozen"]["global"]["two"], {"n": 0})
            self.assertEqual(endpoint["frozen"]["identity"]["one"], {"n": 0})
            self.assertEqual(endpoint["frozen"]["B5"]["all"]["n"], endpoint["strata"]["matched"]["n"])
            self.assertEqual(set(endpoint["strata"]["ten"]["vs"]), set(report.CONTROLS))
        with self.assertRaises(ValueError):
            run.audit(self.files, REV)  # Synthetic evidence cannot pass the formal lock.

    def test_whole_group_interval_and_damage_sign(self):
        y = np.array([0, 0, 0, 1, 1, 2])
        group = np.array([0, 0, 0, 1, 2, 3])
        predictions = {k: y.copy() for k in ARMS}
        predictions["B0"][:3] = 1
        interval = report.intervals(y, group, predictions, 80)
        self.assertEqual(interval["B2"], [0., 0.])
        gen = np.random.default_rng(42)
        gains = []
        for _ in range(80):
            indices = np.concatenate([np.flatnonzero(group == i) for i in gen.integers(4, size=4)])
            acc = {k: report.counts(y[indices], p[indices])["macro_f1"] for k, p in predictions.items()}
            gains.append(100*(acc["B4"]-acc["B0"]))
        np.testing.assert_allclose(interval["B0"], np.percentile(gains, [2.5, 97.5]))
        a = np.log(np.array([[.8, .2], [.2, .8]]))
        effect = report.effect(np.array([0, 1]), a, a[::-1], np.ones(2), np.ones(2, bool), 1.e-6)
        self.assertAlmostEqual(effect["nll_damage"], np.log(4))
        self.assertEqual((effect["fixed"], effect["lost"], effect["flips"]), (2, 0, 2))

    def test_gates(self):
        vs = {k: dict(delta_pp=.0001) for k in report.CONTROLS}
        last = dict(strata=dict(all=dict(vs=vs), multi=dict(n=5, vs=vs)),
                    frozen={k: dict(all=dict(n=5, nll_damage=.03, both_changed=1)) for k in VIEWS[1:]},
                    ci95_pp={k: [-.01, .01] for k in report.CORE})
        tail = {k: .001 for k in report.CORE}
        self.assertTrue(report.verdict(last, tail)["recommend_confirmation"])
        self.assertFalse(report.verdict(last, tail)["strong_classification"])
        self.assertFalse(report.verdict(last, dict(tail, B2=0))["classification"])
        vs["B6"]["delta_pp"] = 0.
        self.assertFalse(report.verdict(last, tail)["local_advantage"])
        last["frozen"]["B5"]["all"] = dict(n=0)
        self.assertFalse(report.verdict(last, tail)["condition_used"])
        self.assertTrue(report.verdict(last, tail)["classification"])

    def test_tamper(self):
        for key in (report.FLAGS, report.TRACES["B4"]):
            raw = gzip.decompress(self.files[key])
            with self.assertRaises(ValueError):
                report.rebuild({**self.files, key: gzip.compress(bytes([255])+raw[1:])}, self.cfg)
        path = PARTS["last"]
        with np.load(io.BytesIO(self.files[path])) as archive:
            scores, shifts = archive["scores"], archive["shifts"]
        shifts[0, 0] = 1.
        blob = io.BytesIO()
        np.savez_compressed(blob, scores=scores, shifts=shifts)
        modified = dict(self.files)
        modified[path] = blob.getvalue()
        checks = json.loads(modified["checks.json"])
        checks["replay_hashes"][path] = run.sha(modified[path])
        modified["checks.json"] = dump(checks)
        with self.assertRaisesRegex(ValueError, "outside support"):
            report.rebuild(modified, self.cfg)
        with self.assertRaises(ValueError):
            run.receipt({**self.files, "report.md": b"modified"}, REV, "b"*40)
        with self.assertRaises(ValueError):
            run.receipt({**self.files, "private.pt": b"leak"}, REV, "b"*40)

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
            if race.updates == 2 and k == "B4":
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
        with patch.object(run.StateRace, "step", side_effect=AssertionError):
            self.race("done").fit()
        with self.assertRaisesRegex(ValueError, "drift"):
            run.race_for(self.work/"broken", dict(self.cfg, source_commit="b"*40), self.data,
                         self.data, CPU, noop)
        with self.assertRaises(ValueError):
            run.race_for(self.work/"unused", dict(self.cfg, seed=48), self.data, self.data, CPU, noop)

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
            self.assertEqual(end["verified_endpoints"],12)
            self.assertEqual(end["total_updates"],48)
            self.assertTrue(end["recomputed_from_evidence"])
            self.assertEqual(end["seeds"],[42])
            with run.FileLock(str(repo/"tmp"/(run.OUT+".lock"))):
                with patch.object(run, "publish_run", side_effect=AssertionError):
                    run.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
