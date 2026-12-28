"""No dataset access. Publication test must use an isolated file-only Git remote."""
import json
from itertools import product
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Batch

from directional_cf_report import pack, unpack
from directional_loo_checks import FP, PF, toy, fingerprint
from directional_residual_checks import synthetic_model
from dpti_replay import dump
from evidence_scale_checks import mechanics
import evidence_scale_match as match
from evidence_scale_replay import measure
import evidence_scale_report as report
import run_evidence_scales as job
from xgnid.evidence_scales import EPS, contrast, intervals, scalar_residual

torch.set_num_threads(1)
REV = "5"*40
PATTERN = "0011101001"


def noop():
    pass


def example(pattern):
    # '-' is empty, '0' is a real zero byte. Layout follows the availability pattern.
    g = toy(len(pattern), "same")
    g["packet"].x.zero_()
    a = torch.tensor([[0,40+(c!="-"),20+(c!="-"),int(c!="-")] for c in pattern], dtype=torch.float)
    for i,c in enumerate(pattern):
        if c != "-":
            g["packet"].x[i,0] = 16*int(c)
    g[FP].edge_attr = a
    g[PF].edge_attr = a.clone()
    g["flow"].x[0,2] = a[:,1].sum()
    return g


class Reader:
    samples = ["-", "0", "1", "--", "0-", "1-", "00", "01", "10", "-0-", "0-1", "1-0",
               "---", "011", "101", PATTERN, "0101010101", "001"*6+"01"]*3

    def __init__(self):
        self.rows = [dict(sample_id="mock"+str(i),partition="train",label=i%8,idx=i)
                     for i in range(len(self.samples))]
        self.reads = 0

    def load(self, row):
        self.reads += 1
        g = example(self.samples[row["idx"]])
        g.sample_id = row["sample_id"]
        g.y = torch.tensor([row["label"]])
        return g


def meta():
    x = np.arange(len(Reader.samples))
    return dict(group=x, label=x%8, fold=x//(len(x)//3))


class Mechanism(unittest.TestCase):
    def test_independent_window_oracle(self):
        masks = [m for k in range(1,9) for m in product((False, True), repeat=k)]
        g = torch.repeat_interleave(torch.arange(len(masks)), torch.tensor(list(map(len,masks))))
        mask = torch.tensor([bit for m in masks for bit in m])
        values = torch.randn((len(g),8),generator=torch.Generator().manual_seed(42),dtype=torch.double)
        actual = intervals(g,mask,values,True)
        source = values.numpy()
        ref = np.zeros(actual.pure.shape)
        begin = 0
        for m in masks:
            for i in range(len(m)):
                for k in range(1,min(i+1,3)+1):
                    start = i+1-k
                    if not any(m[start:i+1]):
                        continue
                    pieces = [np.roll(source[begin+start+q], step)
                              for q,step in enumerate([0,1,3][:k])]
                    for keep in product((0,1),repeat=k):
                        cell = sum([x*yes for x,yes in zip(pieces,keep)],.5)
                        ref[begin+i,k-1] += (-1)**(k-sum(keep))*np.tanh(cell)
            begin += len(m)
        np.testing.assert_allclose(actual.pure.numpy(),ref,atol=1e-10,rtol=0)

    def test_algebra(self):
        self.assertLess(mechanics()["max_error"], 1e-10)
        x = torch.zeros(1, 2, 8, dtype=torch.double)
        x[:, 0] = .1
        x[:, 1] = -.1
        value, ref = contrast(x)
        self.assertEqual(float(ref.abs().max()), 0)
        self.assertGreater(float(scalar_residual(value, ref).abs().max()), EPS)
        # Identical channels yield a pure but exactly rescalable interaction.
        value, ref = contrast(x.abs())
        self.assertGreater(value.abs().max(), EPS)
        self.assertLess(scalar_residual(value, ref).abs().max(), 1e-10)

    def test_wiring(self):
        g = Batch.from_data_list([example(s) for s in ("0", "1-", "---", "0-1", "01")])
        data = match.extract(g)
        net = synthetic_model()
        before = fingerprint(net)
        hist = torch.from_numpy(data["hist"])
        with patch.object(net.fusion, "forward", side_effect=AssertionError):
            result = measure(net, g, hist, hist)
        self.assertEqual(result["available"].tolist(),[[1,0,0],[1,1,0],[0,0,0],[2,2,1],[2,1,0]])
        self.assertEqual(result["complete"].tolist(),[[1,0,0],[1,0,0],[0,0,0],[2,0,0],[2,1,0]])
        self.assertFalse(result["pairs"][[0,1,4]].any())
        self.assertFalse(result["gaps"][2,1:].any())
        self.assertFalse(result["gaps"][:,6:].any())
        self.assertGreater(result["gaps"][0,1,0], EPS)
        self.assertGreater(result["gaps"][1,4,2], EPS)
        self.assertGreater(result["pairs"][3,3], 0)
        self.assertEqual(before, fingerprint(net))
        with self.assertRaises(ValueError):
            measure(net.train(), g, hist, hist)

    def test_invalid(self):
        g = example("0-1")
        g[FP].edge_attr[0,1] += 1
        with self.assertRaises(ValueError):
            match.extract(Batch.from_data_list([g]))
        with self.assertRaises(ValueError):
            intervals(torch.tensor([1,0]),torch.ones(2,dtype=torch.bool),torch.ones(2,8),True)
        bad = Reader()
        bad.rows[0]["partition"] = "not_train"
        with self.assertRaises(ValueError):
            job.parent.raw_batch(bad, np.array([0]), meta())
        self.assertEqual(bad.reads,0)

    def test_strict_swap(self):
        a = list(PATTERN)
        perm, grade = match.exchange([(1,True)]*len(a), a)
        b = [a[i] for i in perm]
        self.assertEqual(grade, 4)
        self.assertNotEqual(sorted(zip(a,a[1:],a[2:])), sorted(zip(b,b[1:],b[2:])))
        for x,y in ((0,1),(0,2),(1,2)):
            pairs = lambda s:sorted((s[i+x],s[i+y]) for i in range(len(s)-2))
            self.assertEqual(pairs(a),pairs(b))
        g = Batch.from_data_list([example(PATTERN)])
        h = torch.from_numpy(match.extract(g)["hist"])
        res = measure(synthetic_model(),g,h,h[perm])
        self.assertEqual(res["swap_mean"].tolist(), [[0,0,1]])

    def test_matching(self):
        a = np.array([0,0,0,0,1,1])
        group = np.array([0,0,1,2,3,4])
        layout = np.array([1,1,1,2,3,3])
        template = np.array([0,1,1,2,3,3])
        self.assertEqual(match.partners(a,group,layout,template).tolist(), [2,1,0,3,4,5])
        batch = job.parent.raw_batch(Reader(),np.arange(len(group)),meta())
        data = match.extract(batch)
        info,_,_ = match.matching(data,dict(group=np.arange(6),fold=np.zeros(6)),noop)
        self.assertEqual(info["donor"].tolist(), [0,2,1,3,5,4])
        data["protocol"][1] *= 0
        info,_,_ = match.matching(data,dict(group=np.arange(6),fold=np.zeros(6)),noop)
        self.assertEqual(info["donor"][1], 1)

    def test_prior(self):
        job.parent.schema()
        with patch.object(job, "snapshot") as s:
            s.return_value.data.return_value = b"wrong"
            with self.assertRaisesRegex(ValueError, "receipt"):
                job.upstream(None)


class Recount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.work = Path(cls.tmp.name)
        cls.net = synthetic_model()
        sizes = np.array([len(s) for s in Reader.samples])
        cfg = dict(job.protocol(REV), rows=len(sizes), packets=int(sizes.sum()), groups=len(sizes),
                   class_counts=np.bincount(meta()["label"]).tolist(), fold_rows=[18]*3, fold_groups=[18]*3,
                   short=[int((sizes==k).sum()) for k in (1,2)], state_sha256=fingerprint(cls.net),
                   edges=int(sizes.sum()-len(sizes)), batch=8)
        cls.cfg = cfg
        inputs = job.sweep(cls.work,cfg,Reader(),meta(),cls.net,noop,lambda s:None)
        cls.files = report.rebuild({"config.json":dump(cfg),"mechanics.json":dump(mechanics()),**inputs},cfg)

    def test_recompute(self):
        self.assertEqual(report.rebuild(self.files,self.cfg),self.files)
        self.assertEqual(set(self.files),set(report.RESULT))
        s = json.loads(self.files["summary.json"])
        self.assertEqual(s["coverage"]["B/all"]["flows"], 18)
        self.assertEqual(s["coverage"]["C/fixed_margins"]["units"]["swap_mean"][2],1)
        self.assertEqual(s["coverage"]["A/empty"]["units"]["payload_nz"],[0]*3)
        self.assertEqual(s["coverage"]["A/one"]["units"]["pairs"],[0]*8)
        self.assertEqual(s["collisions"]["B"]["template"]["minority"],0)
        self.assertEqual(job.progress(self.work),dict(local=7,replay=7))
        with self.assertRaises(ValueError):
            job.audit(self.files,REV)

    def test_tamper(self):
        n = report.SHARDS[0]
        for key in ("donor", "available", "gaps"):
            z = unpack(self.files[n])
            z[key][0] = 1
            with self.assertRaises(ValueError):
                report.rebuild({**self.files,n:pack(z)},self.cfg)
        with self.assertRaises(ValueError):
            job.receipt(self.files,REV,"short")

    def test_audit_and_receipt(self):
        active = dict(self.cfg,probe_source=job.parent.SOURCE,
                      environment=dict(torch="test",numpy="test",python="test",pyg="test"))
        with patch.object(job,"protocol",return_value=self.cfg):
            files = report.rebuild({**self.files,"config.json":dump(active)},active)
            job.audit(files,REV)
            seal = json.loads(job.receipt(files,REV,"1"*40))
            self.assertEqual(seal["sha256"],{k:job.sha(data) for k,data in files.items()})
            with self.assertRaises(ValueError):
                job.audit({**files,"report.md":b"changed"},REV)

    def test_recovery(self):
        reader = Reader()
        with tempfile.TemporaryDirectory() as root:
            def stop():
                if reader.reads>=8:
                    raise InterruptedError()
            args = (Path(root),self.cfg,reader,meta(),self.net)
            with self.assertRaises(InterruptedError):
                job.sweep(*args,stop,lambda s:None)
            self.assertEqual(reader.reads,8)
            a = job.sweep(*args,noop,lambda s:None)
            self.assertEqual(reader.reads,108)
            self.assertEqual(job.sweep(*args,noop,lambda s:None),a)
            self.assertEqual(reader.reads,108)
            (Path(root)/"replay/000000.block").write_bytes(b"broken")
            self.assertEqual(job.sweep(*args,noop,lambda s:None),a)
            self.assertEqual(reader.reads,116)
            self.assertEqual(fingerprint(self.net),self.cfg["state_sha256"])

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
