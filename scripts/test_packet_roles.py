"""Small CPU graphs, no real data, only the optional disposable local Git remote."""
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

import packet_role_data as data
import packet_role_report as report
import run_packet_roles as job
from directional_cf_report import pack, unpack
from directional_loo_checks import FP, PF, toy, fingerprint
from directional_residual_checks import synthetic_model
from dpti_replay import dump
from packet_role_checks import mechanics
from packet_role_ordered import observe
from xgnid.packet_roles import conditional, probe

torch.set_num_threads(1)
REV = "4"*40


def noop():
    pass


def example(values, k, d=0):
    n = len(values)
    g = toy(n, "reverse" if d else "same")
    g["packet"].x.zero_()
    attr = torch.tensor([[d,v,20,0] for v in values], dtype=torch.float)
    g[FP].edge_attr = attr
    g[PF].edge_attr = attr.clone()
    flow = g["flow"].x[0]
    flow[2+3*d] = sum(values)
    flow[30+8*d] = k
    flow[34+8*d] = n//2
    return g


class Reader:
    samples = [([40],0),([40],0),([44],1),([44],1),([48],0),([48],1),
               ([40,42,44,44],2),([44,42,40,44],1),([40,44],1),([40],1),
               ([40,42,44,44],2),([44,40,42,44],3),([48,44],1),([48,48,48],1)]
    def __init__(self):
        self.rows = [dict(sample_id="toy"+str(i),partition="train",label=i%8,idx=i)
                     for i in range(len(self.samples))]
        self.reads = 0

    def load(self,row):
        self.reads += 1
        g = example(*self.samples[row["idx"]])
        g.sample_id = row["sample_id"]
        g.y = torch.tensor([row["label"]])
        return g


def meta():
    return dict(group=np.arange(14),label=np.arange(14)%8,fold=np.repeat([0,1,2],[6,4,4]))


def synthetic():
    reader = Reader()
    b = job.raw_batch(reader,np.arange(14),meta())
    return dict(data.private_features(b),**meta())


class Algebra(unittest.TestCase):
    def test_exact_dp(self):
        r = mechanics()
        self.assertEqual(r["exact_cases"],1154)
        self.assertLess(r["max_error"],1e-10)
        for n in (2,4,6,20):
            for k in range(n+1):
                loss,q = conditional(torch.zeros(n),k)
                self.assertTrue(torch.isfinite(loss))
                torch.testing.assert_close(q,torch.full_like(q,k/n),atol=1e-12,rtol=0)
        for args in [(torch.tensor([float("nan")]),1),(torch.zeros(5),6),(torch.zeros(0),0)]:
            with self.assertRaises(ValueError):
                conditional(*args)

    def test_identifiability_and_affine(self):
        x = probe(4,2,2,1)
        np.testing.assert_allclose(np.array(x.centered)+.5,np.array([7,19,39])/52)
        self.assertTrue(x.nonlinear and x.forced and x.unique)
        self.assertFalse(probe(4,2,2,2).nonlinear)
        self.assertFalse(probe(2,1,0,0).varies)
        self.assertFalse(probe(4,1,2,1).compatible)
        with self.assertRaises(ValueError):
            probe(2,1,2,2)

    def test_quarantine(self):
        items = [example([40],0) for _ in range(8)]
        items[1]["flow"].x[0,79]=0
        items[2]["flow"].x[0,80]=1
        items[3]["flow"].x[0,38]=1
        items[4]["flow"].x[0,35]=.5
        items[5]["flow"].x[0,33]=2
        items[6]["flow"].x[0,79:81]=torch.tensor([0.,1.])
        items[6]["flow"].x[0,30]=1
        items[7]["flow"].x[0,30]=-1
        v = data.private_features(Batch.from_data_list(items))
        self.assertEqual(v["status"].tolist(),[2,0,4,3,3,3,1,3])
        self.assertTrue(v["non_tcp_nonzero"][6])
        self.assertFalse(v["counts"][1:].any())
        items[0]["packet"].x[0,0]=8
        with self.assertRaises(ValueError):
            data.private_features(Batch.from_data_list(items))

    def test_template_distinguishes_content_and_empty(self):
        items = [example([40],0) for _ in range(3)]
        for g in items[1:]:
            g[FP].edge_attr[0,3]=g[PF].edge_attr[0,3]=1
        items[2]["packet"].x[0,0]=255
        layout,fine = data.key_codes(data.private_features(Batch.from_data_list(items)))
        self.assertEqual(len(set(layout)),2)
        self.assertEqual(len(set(fine)),3)

    def test_extreme_anchors_group_and_fold_isolation(self):
        x = synthetic()
        keys = data.key_codes(x)
        ref = data.references(x,keys,noop)[1]
        self.assertEqual(ref[keys[1][:6],0].tolist(),[1,1,2,2,3,3])
        x["counts"][6:]=0
        x["label"][:]=7
        self.assertTrue(np.array_equal(ref,data.references(x,keys,noop)[1]))
        x["group"][1]=0
        self.assertEqual(data.references(x,keys,noop)[1][keys[1][0],0],0)

    def test_direction_isolation_and_collision(self):
        x = synthetic()
        events,table,delta = data.construct(x,noop)
        self.assertEqual(events["nonlinear"][6],1)
        self.assertEqual(events["collision"][6],1)
        # SYN has two positive anchors for k=1. ACK has three negative
        # anchors for k=2, so the same direction has two conflicts.
        self.assertEqual(events["contradiction"][7],2)
        bag = table[(table[:,0]==1)&(table[:,3]==4)]
        self.assertIn([0,4,1,2,1],bag[:,[2,3,4,8,9]].tolist())
        self.assertIn([1,4,2,0,3],bag[:,[2,3,4,8,9]].tolist())
        self.assertEqual(events["moved"][8],0)
        self.assertFalse(delta[:6].any())
        start = x["n"][:6].sum()
        x["layout"][start:start+4,0]=1
        x["counts"][6]=x["counts"][6,::-1].copy()
        events,_,shift = data.construct(x,noop)
        self.assertFalse(shift[start:start+4].any())
        self.assertFalse(events["collision"][6])

    def test_ordered_only(self):
        net = synthetic_model()
        b = Batch.from_data_list([example([40,42,44,44],2)])
        delta = data.construct(synthetic(),noop)[2][6:10]
        with patch.object(net.fusion,"forward",side_effect=AssertionError):
            output = observe(net,b,delta)
            self.assertTrue(output["beyond_pair"][0])
            self.assertTrue(output["ordered"][0])
            self.assertFalse(any(v.any() for v in observe(net,b,delta*0).values()))
        with self.assertRaises(ValueError):
            observe(net,b,delta+1)
        one = Batch.from_data_list([example([40],0)])
        self.assertFalse(any(v.any() for v in observe(net,one,np.zeros((1,2,5))).values()))

    def test_source_and_frozen_endpoint(self):
        job.schema()
        with patch.object(job,"snapshot") as f:
            f.return_value.data.return_value=b"foreign"
            with self.assertRaisesRegex(ValueError,"receipt"):
                job.upstream(None)
        with tempfile.TemporaryDirectory() as root:
            repo = Path(root)
            with self.assertRaisesRegex(ValueError,"Missing"):
                job.model(repo)
            net = synthetic_model()
            path = repo/"tmp"/("residual_joint_v1-"+job.SOURCE)/"seed42/models/M2/last.pt"
            path.parent.mkdir(parents=True)
            torch.save(dict(epoch=150,arm="M2",binding={},state=net.state_dict()),path)
            with self.assertRaisesRegex(ValueError,"Wrong"):
                job.model(repo)
            with patch.object(job,"BINDING",job.sha(b"{}")),patch.object(job,"STATE",fingerprint(net)):
                loaded,source=job.model(repo)
                self.assertEqual(source,job.SOURCE)
                self.assertEqual(fingerprint(loaded),fingerprint(net))


class Recount(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.work=Path(cls.tmp.name)
        cls.net=synthetic_model()
        cls.cfg=dict(job.protocol(REV),batch=5,rows=14,packets=sum(len(x) for x,k in Reader.samples),
            groups=14,class_counts=np.bincount(meta()["label"]).tolist(),fold_rows=[6,4,4],
            fold_groups=[6,4,4],state_sha256=fingerprint(cls.net))
        cls.cfg["edges"]=cls.cfg["packets"]-14
        cls.files=report.rebuild({"config.json":dump(cls.cfg),"mechanics.json":dump(mechanics()),
            **job.sweep(cls.work,cls.cfg,Reader(),meta(),cls.net,noop,lambda s:None)},cls.cfg)

    def test_recompute(self):
        self.assertEqual(report.rebuild(self.files,self.cfg),self.files)
        self.assertEqual(set(self.files),set(report.RESULT))
        s=json.loads(self.files["summary.json"])
        self.assertEqual(s["bags"]["B/SYN"]["contradiction"],1)
        self.assertEqual(s["bags"]["B/SYN"]["errors"],1)
        self.assertEqual(s["coverage"]["B/all"]["flows_hit"]["beyond_pair"],2)
        self.assertEqual(s["interpretation"]["C"],"structural_response_only")
        self.assertEqual(job.progress(self.work),dict(inputs=3,responses=2))
        with self.assertRaises(ValueError):
            job.audit(self.files,REV)

    def test_tamper(self):
        key="evidence/bags.npz"
        z=unpack(self.files[key])
        z["bags"][0,-1]+=1
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:pack(z)},self.cfg)
        key=report.SHARDS[0]
        z=unpack(self.files[key])
        z["varied"][0]=1
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:pack(z)},self.cfg)

    def test_interruption_and_reuse(self):
        reader=Reader()
        with tempfile.TemporaryDirectory() as root:
            def stop():
                if reader.reads>=5:
                    raise InterruptedError()
            args=(Path(root),self.cfg,reader,meta(),self.net)
            with self.assertRaises(InterruptedError):
                job.sweep(*args,stop,lambda name:None)
            self.assertEqual(reader.reads,5)
            job.sweep(*args,noop,lambda name:None)
            self.assertEqual(reader.reads,22)
            job.sweep(*args,noop,lambda name:None)
            self.assertEqual(reader.reads,22)
            (Path(root)/"responses/000000.block").write_bytes(b"incomplete")
            job.sweep(*args,noop,lambda name:None)
            self.assertEqual(reader.reads,27)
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
