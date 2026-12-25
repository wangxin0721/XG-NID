"""CPU-only paired races, independent slot and sampling oracles, isolated Git publication."""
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

import directional_replication_report as report
import directional_replication_stats as stats
import directional_joint_report as joint
import run_directional_replication as run
import launch_directional_joint as publisher
from directional_replication import (ARMS, SEEDS, TAGS, attach)
from directional_joint_train import Race, digest
from test_directional_joint import pack, tiny_config, noop, REV
from xgnid.directional_joint import JointOrdered
from xgnid.directional_loo import rebuilt

CPU = torch.device("cpu")


def again():
    g = pack()
    attach(g, "val")
    return g


class Control(unittest.TestCase):
    def test_permutation_and_true_query(self):
        g = pack()
        original = {k: x.clone() for k, x in g.v.items()}
        rng = torch.get_rng_state()
        flags, info = attach(g, "val")
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertGreater(info["changed"], 0)
        for k, x in original.items():
            self.assertTrue(torch.equal(g.v[k], x))
        self.assertTrue((flags[:2] != 2).all())
        args, _ = g.batch([9, 4, 8, 0, 3, 1], CPU)
        batch, t, _ = args
        altered = t._replace(d=batch["packet"].random_group, raw=batch["flow"].random_totals)
        self.assertFalse(torch.equal(t.d, altered.d))
        self.assertTrue(torch.equal(t.raw[:, :, 0], altered.raw[:, :, 0]))
        self.assertTrue(torch.equal(altered.raw, rebuilt(t.owner, altered.d, t.ip, 6)))
        net = JointOrdered("R", 44).eval().requires_grad_(False)
        b = net.message
        b.output.weight.normal_(generator=torch.Generator().manual_seed(87))
        observed = []
        h = b.register_forward_hook(lambda m, inputs, out: observed.append(out))
        try:
            net(*args)
        finally:
            h.remove()
        u = b.sender(t.x).tanh()
        # Explicit per-recipient direct sums. The receiver is included in slot 0.
        learned, counts = [], []
        for i in range(len(t.x)):
            masks = [(t.owner == t.owner[i]) & (altered.d == d)
                     for d in (altered.d[i], 1-altered.d[i])]
            learned.append(torch.stack([u[m].double().sum(0) for m in masks]))
            counts.append(torch.stack([torch.stack([m.sum(), t.ip[m].sum()]) for m in masks]))
        context = b.condition((torch.stack(learned), torch.stack(counts)))
        expected = b.write(b.query_value(t), context, t)
        self.assertTrue(torch.equal(observed[0], expected))
        self.assertFalse(torch.equal(observed[0], b(altered, "direction_full")))
        self.assertFalse(torch.equal(observed[0], b(t, "direction_full")))
        self.assertEqual(int(observed[0][t.owner == 3].count_nonzero()), 0)

    def test_complement_and_fixed_assignment(self):
        g = pack()
        g.v["y"].fill_(7)
        flags, a = attach(g, "val")
        self.assertTrue(torch.equal(g.v["random_group"], again().v["random_group"]))
        self.assertFalse(torch.equal(g.v["random_group"], g.v["direction"]))
        self.assertNotEqual(a["grouping_sha256"], attach(g, "train")[1]["grouping_sha256"])
        self.assertTrue(np.array_equal(flags, attach(g, "val")[0]))
        (_, t, _), _ = g.batch(range(g.size), CPU)
        msg = JointOrdered("M4").message
        with torch.no_grad():
            msg.output.weight.fill_(.05)
        self.assertTrue(torch.equal(msg(t, "direction_full"),
                                   msg(t, "direction_full", grouping=(1-t.d, t.raw.flip(1)))))
        with self.assertRaises(ValueError):
            msg(t, "Z2", grouping=(t.d, t.raw))
        g.v["raw"][0, 0, 1] += 1
        with self.assertRaises(ValueError):
            attach(g, "train")

    def test_seeded_parameters_and_backward_compatibility(self):
        keys = ("flow_encoder", "packet_encoder", "packet_pool", "readout", "fusion", "message")
        nets = [JointOrdered("M4", s) for s in SEEDS]
        self.assertEqual(digest(nets[0].state_dict()), digest(JointOrdered("M4").state_dict()))
        for net, seed in zip(nets, SEEDS):
            self.assertEqual(digest(net.state_dict()), digest(JointOrdered("R", seed).state_dict()))
        for key in keys:
            self.assertEqual(len({digest(getattr(m, key).state_dict()) for m in nets}), 3, key)

    def test_group_draws_by_direct_expansion(self):
        y = np.tile(np.arange(8), 3)
        groups = np.arange(len(y))
        groups[-1] = groups[7]
        rows = np.stack([y, groups], 1)
        p = np.roll(y, 1)
        p[4:11] = y[4:11]
        sims = stats.draws(rows, {0: y, 1: p}, 10)
        rng = np.random.default_rng(42)
        for j in range(10):
            draw = rng.integers(23, size=23)
            subset = np.concatenate([np.flatnonzero(groups == g) for g in draw])
            for k, z in enumerate([y, p]):
                f = joint.metrics(joint.matrix(y[subset], z[subset]))["macro_f1"]
                self.assertAlmostEqual(100*f, sims[k][j])

    def test_tail_includes_transition_from_previous_epoch(self):
        rows = np.array([[0, 0, 20], [1, 1, 2]])
        trace = np.array([[0, 1], [0, 1], [2, 1], [0, 1]])
        history = [dict(arms={k: dict(macro_f1=x, val_nll=1-x) for k in ARMS}) for x in (.9, .9, .5, .6)]
        out = stats.stability(rows, history, {k: trace for k in ARMS}, 2)
        a = out["arms"]["R"]
        self.assertEqual(a["max_drop_pp"], 40)
        self.assertEqual(a["drop_epoch"], 2)
        self.assertEqual(a["peak_benign20_to_spoofing"], 1)
        self.assertEqual(a["churn_rate"], .5)
        self.assertEqual(out["contrasts"]["M4-R"]["ties"], 2)

class Replication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.tmp.name)
        cls.train = pack()
        cls.val = pack()
        _, a = attach(cls.train, "train")
        cls.flags, b = attach(cls.val, "val")
        cls.rows = cls.val.conditions(cls.train)
        cls.cfg = tiny_config(cls.val, cls.rows)
        cls.cfg.update(tail=2, arms=ARMS, seeds=list(SEEDS), preparation_seconds=0.,
                       grouping=dict(train=a, val=b))
        cls.files = run.paired_runs(cls.work, cls.cfg, cls.train, cls.val, cls.rows, cls.flags,
                                    again, CPU, noop, lambda x: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_anonymous_recount_and_seed_fairness(self):
        self.assertEqual(set(self.files), set(report.RESULT))
        self.assertEqual(report.rebuild(self.files, self.cfg), self.files)
        self.assertTrue(all(v["updates"] == 6 for v in run.progress(self.work).values()))
        summary = json.loads(self.files["summary.json"])
        self.assertEqual(summary["updates_per_arm"], 6)
        self.assertEqual(len({json.loads(self.files[f"seed{s}/ledger.json"])[1]["order"] for s in SEEDS}), 3)
        for tag in TAGS:
            values = [v["endpoints"][tag]["contrasts"]["M4-R"]["delta_pp"] for v in summary["runs"].values()]
            self.assertEqual(float(np.mean(values)), summary["combined"][tag]["M4-R"]["mean_pp"])
            self.assertEqual(float(np.mean(values[1:])), summary["combined"][tag]["M4-R"]["fresh_mean_pp"])
        with self.assertRaises(ValueError):
            run.audit(self.files, REV)

    @torch.no_grad()
    def test_views_match_separate_full_forwards(self):
        args, y = self.val.batch(range(self.val.size), CPU)
        with np.load(io.BytesIO(self.files["seed44/frozen.npz"]), allow_pickle=False) as saved:
            for arm, other in (("M4", "R"), ("R", "M4")):
                path = self.work/"seed44"/"models"/arm/"last.pt"
                state = torch.load(path, map_location=CPU, weights_only=True)["state"]
                for column, view in enumerate((arm, other, "M2")):
                    net = JointOrdered(view, 44).eval()
                    net.load_state_dict(state)
                    output = net(*args)
                    reference = saved[f"last_{arm}_nll"][:, column]
                    np.testing.assert_allclose(reference, -output[torch.arange(len(y)), y].numpy(),
                                               rtol=0, atol=1e-6)
                    np.testing.assert_array_equal(saved[f"last_{arm}_pred"][:, column],
                                                  output.argmax(1).numpy())

    def test_interrupted_seed_rejects_permutation_drift(self):
        race = self.race("interrupted")
        def stop():
            if race.updates == 1:
                raise InterruptedError("SIGINT")
        race.stop = stop
        with self.assertRaises(InterruptedError):
            race.fit()
        drift = dict(self.cfg, seed=43, grouping={})
        with self.assertRaisesRegex(ValueError, "drift"):
            Race(self.work/"interrupted", drift, self.train, self.val, CPU, noop,
                 2, 8, seed_value=43, arms=ARMS)
        recovered = self.race("interrupted")
        self.assertEqual(recovered.updates, 1)
        self.assertEqual(recovered.s["cursor"], 8)

    def test_tamper_refused(self):
        for key in (report.FLAGS, "seed44/validation/R.u8.gz"):
            bad = dict(self.files)
            bad[key] = gzip.compress(bytes([255])+gzip.decompress(bad[key])[1:])
            with self.assertRaises(ValueError):
                report.rebuild(bad, self.cfg)
        for name, replace in [("seed42/checks.json", "seed43/checks.json"),
                              ("seed43/frozen.npz", "seed44/frozen.npz"),
                              ("seed44/ledger.json", "seed43/ledger.json")]:
            with self.assertRaises(ValueError):
                report.rebuild({**self.files, name: self.files[replace]}, self.cfg)

    def race(self, name, seed=43):
        return Race(self.work/name, dict(self.cfg, seed=seed), self.train, self.val, CPU, noop, 2, 8,
                    seed_value=seed, arms=ARMS)

    def test_partial_rollback_and_completed_seed(self):
        race = self.race("rollback")
        step = race.step
        def abort(k, args, y):
            step(k, args, y)
            if race.updates == 2 and k == "M4":
                raise RuntimeError("partial last arm")
        race.step = abort
        with self.assertRaisesRegex(RuntimeError, "partial"):
            race.fit()
        with self.assertRaisesRegex(ValueError, "drift"):
            self.race("rollback", seed=44)
        resumed = self.race("rollback")
        self.assertEqual(resumed.updates, 2)
        resumed.fit()
        completed = self.race("seed43")
        with patch.object(completed, "step", side_effect=AssertionError):
            completed.fit()
        self.assertEqual(resumed.s["history"], completed.s["history"])
        for k in ARMS:
            self.assertEqual(digest(resumed.nets[k].state_dict()), digest(completed.nets[k].state_dict()))
            self.assertEqual(digest(resumed.s["best"][k]["state"]), digest(completed.s["best"][k]["state"]))

    def test_upstream_seal_rejects_wrong_bytes(self):
        with patch.object(run, "snapshot") as mock:
            mock.return_value.data.return_value = b"invalid"
            with self.assertRaisesRegex(ValueError, "receipt"):
                run.upstream(None)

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
                patch("time.sleep"), patch.object(publisher.run, "train", side_effect=AssertionError), \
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
            with run.FileLock(str(repo/"tmp"/(run.OUT+".lock"))):
                with patch.object(run, "publish_run", side_effect=AssertionError):
                    run.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
