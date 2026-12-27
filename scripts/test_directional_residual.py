"""Only synthetic graphs, immutable synthetic weights and a local file-only Git remote."""
import copy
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

import directional_residual_checks as checks
import directional_residual_report as report
import run_directional_residual as job
from directional_loo_checks import toy, FP, PF, chronological, fingerprint
from directional_residual_observe import cyclic, observe
from dpti_replay import dump
from xgnid.directional_loo import local_inputs, rebuilt
from xgnid.directional_residual import residuals, inject

torch.set_num_threads(1)
REV = "9"*40


def generated(n, seed, kind=0):
    g = toy(n)
    rng = torch.Generator().manual_seed(1000*seed+n)
    d = torch.randint(2, (n,), generator=rng)
    f = torch.randint(2, (n,), generator=rng)
    if kind == 1:
        d.zero_()
    elif kind == 2:
        f = d.clone()
    elif kind == 3:
        f.zero_()
    elif kind == 4:
        f.fill_(1)
    a = g[FP].edge_attr
    a[:, 0], a[:, 3] = d, f
    g[PF].edge_attr = a.clone()
    g["packet"].x.zero_()
    g["packet"].x[:, 0] = torch.randint(256, (n,), generator=rng)*f
    g["flow"].x[0, [1, 2, 4, 5]] = rebuilt(torch.zeros_like(d), d, a[:, 1].long(), 1).view(-1).float()
    return g


class Algebra(unittest.TestCase):
    def test_projection_and_reproducibility(self):
        a = checks.mechanics()
        self.assertEqual(a, checks.mechanics())
        self.assertEqual(a["enumeration"]["assignments"], 1408)
        self.assertLess(max(a["enumeration"]["errors"].values()), 1e-10)
        self.assertGreater(a["example"]["raw_template"], 0.1)
        self.assertGreater(min(a["example"]["signals"].values()), 1e-7)
        self.assertEqual(a["gradients"]["zero"]["sender"], 0.)

    def test_direct_oracle_in_100_graphs(self):
        graphs = [generated(n, 50+kind, kind) for kind in range(5) for n in range(1, 21)]
        b = Batch.from_data_list(graphs)
        t = local_inputs(b)
        u = torch.randn(len(t.d), 16, dtype=torch.double, generator=torch.Generator().manual_seed(13))
        c = residuals(t, *chronological(b)[:2], u)
        self.assertLess(max(checks.direct_error(t, u, c, i) for i in range(len(graphs))), 1e-10)
        self.assertFalse(c.pair[(20 <= t.owner) & (t.owner < 60)].any())
        self.assertFalse(c.pair[(t.owner % 20) < 4].any())
        self.assertTrue(c.varied.any())

    def test_complete_anchored_null_on_ordered_graph(self):
        # Vary only the directions of other packets, keeping both column totals.
        graph = checks.witness()
        t = local_inputs(graph)
        src, dst = chronological(graph)[:2]
        layer = checks.synthetic_model().message
        u = layer.sender(t.x).tanh()
        receiver = 2
        strata = [torch.where((t.x[:, 3] == j) & (torch.arange(len(u)) != receiver))[0]
                  for j in (0, 1)]
        self.assertEqual(strata[0].tolist(), [0, 7])
        self.assertEqual([int(t.d[ids].sum()) for ids in strata], [0, 5])
        # Original margins have no exchange among empty packets. Also exercise
        # a second design with one packet in each direction in that stratum.
        for k0, k1, expected in ((0, 5, 126), (1, 4, 252)):
            design, responses = [], []
            for left in checks.assignments(len(strata[0]), k0):
                for right in checks.assignments(len(strata[1]), k1):
                    d = t.d.clone()
                    for ids, value in zip(strata, (left, right)):
                        d[ids] = torch.as_tensor(value, dtype=torch.long)
                    member = t._replace(d=d, raw=rebuilt(t.owner, d, t.ip, 1))
                    values = residuals(member, src, dst, u)
                    design.append(np.r_[1., d.numpy()])
                    responses.append(values.pair[receiver].numpy())
            y = np.stack(responses)
            self.assertEqual(len(y), expected)
            self.assertGreater(np.abs(y).max(), 1e-5)
            self.assertLess(np.abs(np.asarray(design).T @ y/len(y)).max(), 1e-10)

    def test_no_receiver_or_incident_leak(self):
        b = checks.witness()
        t = local_inputs(b)
        edges = chronological(b)
        u = t.x.double().detach().requires_grad_(True)
        v = residuals(t, *edges[:2], u)
        for i in (0, 3, 11):
            for q in (v.pair, v.linear):
                grad = torch.autograd.grad(q[i].sum(), u, retain_graph=True)[0]
                self.assertLess(checks.peak(grad[i]), 1e-12)
                self.assertGreater(checks.peak(grad), 0.)

    def test_centered_against_shift_and_free(self):
        b = Batch.from_data_list([generated(n, 9, 4) for n in (1, 4, 12, 20)])
        t = local_inputs(b)
        u = t.x
        new = u[cyclic(t)]
        c, d = residuals(t, *chronological(b)[:2], u, diagnostics=True, meta=u, shifted=new)
        torch.testing.assert_close(c.pair, d["free"], atol=1e-12, rtol=0)
        self.assertTrue(torch.equal(d["metadata"], c.pair))
        self.assertTrue((t.owner == t.owner[cyclic(t, prefix=4)]).all())

    def test_empty_payload_and_invalid_input(self):
        b = checks.witness()
        t = local_inputs(b)
        self.assertEqual(t.x[0, 3], 0)
        self.assertEqual(t.x[1, 3], 1)
        self.assertEqual(t.x[1, 4], 1)
        edges = chronological(b)
        with self.assertRaisesRegex(ValueError, "chronological"):
            residuals(t, edges[0][1:], edges[1][1:], t.x)
        for col, value in ((0, 2.), (3, -1.), (1, float("nan"))):
            bad = b.clone()
            bad[FP].edge_attr[0, col] = value
            with self.assertRaises(ValueError):
                local_inputs(bad)
        bad = b.clone()
        bad["packet"].x[0, -1] = 4
        with self.assertRaisesRegex(ValueError, "padding"):
            local_inputs(bad)
        bad = b.clone()
        bad["flow"].x[0, 1] += 1
        with self.assertRaisesRegex(ValueError, "disagree"):
            local_inputs(bad)

    def test_bypass_and_frozen_full_forward(self):
        b = Batch.from_data_list([generated(i, 4, i % 5) for i in range(1, 21)])
        t, edges = local_inputs(b), chronological(b)
        net = checks.synthetic_model()
        stamp = fingerprint(net)
        base = net.message(t, "Z2")
        u = net.message.sender(t.x).tanh()
        c = residuals(t, *edges[:2], u)
        self.assertTrue(torch.equal(inject(net.message, t, base, c.pair, 0), base))
        self.assertTrue(torch.equal(inject(net.message, t, base, c.pair)[~c.varied], base[~c.varied]))
        check = checks.through_ordered(net, net, checks.encode_original(net, b), t, edges, base)
        torch.testing.assert_close(check.logits, net(b, t, edges))
        observe(net, b)
        self.assertEqual(stamp, fingerprint(net))

    def test_missing_or_foreign_prior(self):
        with patch.object(job, "snapshot") as f:
            f.return_value.data.return_value = b"invalid"
            with self.assertRaisesRegex(ValueError, "receipt"):
                job.upstream(None)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "Missing"):
                job.model(Path(root))
            where = Path(root)/"tmp"/("directional_replication_v1-"+job.M2_SOURCE)/"seed42/models/M2"
            where.mkdir(parents=True)
            torch.save({"epoch": 149}, where/"last.pt")
            with self.assertRaisesRegex(ValueError, "Wrong"):
                job.model(Path(root))

    def test_bound_model_roundtrip(self):
        with tempfile.TemporaryDirectory() as p:
            path = Path(p)/"tmp"/("directional_replication_v1-"+job.M2_SOURCE)/"seed42/models/M2"
            path.mkdir(parents=True)
            model = checks.synthetic_model()
            binding = dict(seed=42, source_commit=job.M2_SOURCE)
            torch.save(dict(arm="M2", epoch=150, binding=binding, state=model.state_dict()), path/"last.pt")
            code = job.sha(json.dumps(binding, sort_keys=True).encode())
            with patch.object(job, "STATE", fingerprint(model)), patch.object(job, "BINDING", code):
                restored = job.model(Path(p))
                self.assertEqual(fingerprint(restored), fingerprint(model))
                with patch.object(job, "BINDING", "0"*64), self.assertRaises(ValueError):
                    job.model(Path(p))


class Reader:
    def __init__(self):
        self.rows = [dict(sample_id="unit"+str(i), label=i % 8, n=i+1, partition="train")
                     for i in range(20)]
        self.reads = 0

    def load(self, row):
        assert row["partition"] == "train"
        g = generated(row["n"], 9)
        self.reads += 1
        g.sample_id = row["sample_id"]
        g.y = torch.tensor([row["label"]])
        return g


def noop():
    pass


class Recount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.net = checks.synthetic_model()
        cls.reader = Reader()
        f = np.arange(20)
        cls.meta = dict(group=f, label=f % 8, fold=f % 3)
        dual = sum(int(generated(n, 9)[FP].edge_attr[:, 0].unique().numel() == 2) for n in range(3, 21))
        cls.cfg = dict(job.protocol(REV), batch=8, rows=20, packets=210, edges=190, groups=20,
                       dual3=dual, class_counts=np.bincount(f % 8).tolist(), fold_rows=[7, 7, 6],
                       fold_groups=[7, 7, 6], state_sha256=fingerprint(cls.net))
        cls.args = (cls.work, cls.cfg, cls.reader, cls.meta, cls.net, noop)
        cls.table = job.sweep(*cls.args)
        cls.base = {"config.json": dump(cls.cfg), "mechanics.json": dump(checks.mechanics()),
                    **report.export(cls.table)}
        cls.files = report.rebuild(cls.base, cls.cfg)

    def test_partial_resume_and_corrupt_chunk(self):
        check = Reader()
        with tempfile.TemporaryDirectory() as p:
            def stop():
                if check.reads >= 8:
                    raise InterruptedError()
            with self.assertRaises(InterruptedError):
                job.sweep(Path(p), self.cfg, check, self.meta, self.net, stop)
            self.assertEqual(check.reads, 8)
            data = job.sweep(Path(p), self.cfg, check, self.meta, self.net, noop)
            self.assertEqual(check.reads, 20)
            np.testing.assert_array_equal(data["pair"], self.table["pair"])
            (Path(p)/"blocks/000008.block").write_bytes(b"partial")
            job.sweep(Path(p), self.cfg, check, self.meta, self.net, noop)
            self.assertEqual(check.reads, 28)
            job.sweep(Path(p), dict(self.cfg, source_commit="8"*40), check, self.meta, self.net, noop)
            self.assertEqual(check.reads, 48)

    def test_tamper_refused(self):
        self.assertEqual(report.rebuild(self.files, self.cfg), self.files)
        with self.assertRaisesRegex(ValueError, "Locked"):
            job.audit(self.files, REV)
        for field in ("pair", "eligible_edge", "continuous", "varied", "prefix_witness"):
            bad = copy.deepcopy(self.table)
            bad[field][0] = 1
            with self.assertRaises(ValueError):
                report.validate(bad, self.cfg)
        with self.assertRaisesRegex(ValueError, "Oracle"):
            bad = copy.deepcopy(self.table)
            bad["blocks"][1, 0] = 1.
            report.validate(bad, self.cfg)

    def test_counts_and_grid(self):
        stats = json.loads(self.files["summary.json"])
        self.assertEqual(sum(r[0] for r in stats["cross"]["rows"]), 20)
        self.assertEqual(len(stats["cross"]["rows"]), 840)
        self.assertEqual(set(self.files), set(report.RESULT))
        self.assertFalse(stats["training_authorized"])
        self.assertEqual(sum(self.table["n"]), 210)
        self.assertGreater(self.table["pair"].sum(), 0)
        self.assertGreater(self.table["prefix_witness"].sum(), 0)
        self.assertEqual(len(self.table["blocks"]), 3)
        self.assertEqual(fingerprint(self.net), self.cfg["state_sha256"])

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
        def recount(files, rev):
            self.assertEqual(report.rebuild(files, self.cfg), files)
        with patch.object(job, "audit", recount), \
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
