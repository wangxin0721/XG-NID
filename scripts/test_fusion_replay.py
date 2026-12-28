"""CPU-only synthetic replay and optional isolated file:// publication. No optimizer."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from directional_cf_report import pack, unpack
from directional_joint_report import sha, metrics, matrix
from directional_joint_train import digest
from dpti_replay import dump
from fusion_replay_history import attribution, movements
from fusion_replay_stats import effects, bootstrap, standardize, consistency
import fusion_replay_inputs as data
import fusion_replay_probe as probe
import fusion_replay_report as report
import run_fusion_replay as run
from paired_fusion_replay import VIEWS as OLD_VIEWS
from scales_joint_support import structure
from test_directional_joint import noop, REV
from test_scales_joint import graphs, CPU
from xgnid.paired_fusion import PairedOrdered


def seeded(k, epoch):
    torch.manual_seed(epoch+(k=="Pair"))
    net = PairedOrdered(k).eval().requires_grad_(False)
    net.fusion.residual.write.normal_(std=.065)
    net.fusion.residual.scale.normal_(mean=1.,std=.18)
    net.fusion.gate[-1].weight.normal_(std=.17)
    net.message.output.weight.normal_(std=.065)
    net.readout.output.weight.normal_(std=.12)
    return net


def original(net, args, table, y):
    # Previous release's native ablations, evaluated directly without gradients.
    captured = []
    h = net.fusion.register_forward_pre_hook(lambda _,x:captured.append(x))
    try:
        scores = net(*args)
    finally:
        h.remove()
    head, k = net.fusion, net.fusion.arm
    f,p,g,z = head.inputs(*captured[0])
    d = torch.tensor(table[:,-2],dtype=torch.long)
    op = lambda x,w:head.residual(x,w,g,k)
    ij,ji,jj = op(f,p[d]),op(f[d],p),op(f[d],p[d])
    views = [scores,head.classify(z),head.classify(z+ij),head.classify(z+ji),
             head.classify(z+jj),head.classify(z+(ij+(ji-jj)))]
    if k=="Pair":
        views.extend(head.classify(z+head.residual(f,p,g,mode)) for mode in ("Row","Uniform"))
    v = torch.stack(views,1).numpy()
    assert v.shape[1]==len(OLD_VIEWS[k])
    return dict(pred=v.argmax(2).astype("u1"), nll=-v[np.arange(len(y)),:,y])


class Estimands(unittest.TestCase):
    def test_accounting_and_cross_preference(self):
        self.assertEqual(effects(5.,3.,2.,6.),dict(dR=-2.,dP=4.,operator=1.,weights=0.,adaptation=6.,native=1.))
        ep = {"conditions":{"one":{"logp":{"dR":-2.,"dP":4.},"sparse":False},"two":None}}
        result = consistency({"last":ep,"best":ep})
        self.assertEqual(result["one"]["best"], "native_preference")
        self.assertTrue(result["one"]["repeated"])
        self.assertFalse(result["two"]["repeated"])

    def test_support_adjustment(self):
        rows = np.zeros((110,7),int)
        rows[:50,2],rows[50:,2] = 20,17
        rows[20:50,0] = 1
        rows[90:,0] = 1
        x = np.column_stack([rows[:,0],rows[:,0]*.5])
        item = standardize(rows,rows[:,2]==17,x,True)
        self.assertGreater(item["crude"]["difference"]["operator_logp"],0)
        self.assertEqual(item["adjusted"]["difference"]["operator_logp"],0)
        self.assertEqual(item["overlap"],40)
        self.assertIsNone(standardize(rows,rows[:,2]==10,x,False)["adjusted"])
        rows[:,1]=np.arange(len(rows))//2
        bs = bootstrap(rows,{"end":{"operator":np.ones(len(rows))}},17)
        self.assertEqual(bs["twenty"]["ci95"]["end_operator"],[1.,1.])

    def test_trajectory_and_attribution(self):
        y=np.arange(8)
        a=movements(y,np.array([y,y+1,y]),y>=0)
        self.assertEqual((a["repeated"],a["harms"],a["repairs"]),(8,8,8))
        d=attribution(y,np.full(8,20),y,7-y)
        self.assertAlmostEqual(d["twenty_pp"],100.)
        self.assertAlmostEqual(sum(d["twenty_per_class_pp"]),100.)
        self.assertIsNone(d["no20_pp"])


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        val = cls.val = graphs()
        rows = cls.rows = np.asarray(val.conditions(val))
        y = rows[:,0]
        table = cls.table = structure(val,noop,True)[0].table
        cfg = cls.cfg = dict(run.protocol(REV), bootstrap=10, validation=len(y))
        files = {name:b"synthetic" for name in data.REF}
        files["config.json"] = dump(cfg)
        files["environment.json"] = dump(dict(tf32=False,cuda="synthetic",deterministic_warn_only=True))
        args,_ = val.batch(range(val.size),CPU)
        refs = {arm:{} for arm in probe.ARMS}
        old = {}
        gen = np.random.default_rng(5)
        traces = {k:gen.integers(0,8,size=(41,len(rows))) for k in data.TRACES}
        for tag,e in probe.EPOCH.items():
            for arm in probe.ARMS:
                net = seeded(arm,e)
                old[tag,arm] = archived = original(net,args,table,y)
                traces[arm][e] = archived["pred"][:,0]
                ref = refs[arm][tag] = dict(epoch=e,state_sha256=digest(net.state_dict()),
                    predictions_sha256=sha(archived["pred"][:,0].tobytes()),nll=archived["nll"][:,0].mean(dtype=float))
                path = cls.work/(tag+arm+".pt")
                torch.save(dict(epoch=e,arm=arm,binding=cfg,state=net.state_dict()),path)
                loaded = data.model(path,cfg,arm,tag,ref,CPU)
                result = probe.replay(loaded,val,table,ref,CPU,cls.work/"blocks"/tag/arm,"fake",noop)
                data.split(files,tag,arm,result)
        ledger = []
        for e in range(41):
            arms = {}
            for k,p in traces.items():
                entry = metrics(matrix(y,p[e]))
                arms[k] = dict(macro_f1=entry["macro_f1"],wrong=entry["wrong"],val_nll=.05)
            ledger.append(dict(arms=arms))
        cls.ref = (cfg,rows,table,traces,ledger,refs,old)
        with patch.object(data,"reference",return_value=cls.ref):
            cls.files = report.rebuild(files,cfg)

    def test_recount_and_frozen_views(self):
        with patch.object(data,"reference",return_value=self.ref):
            self.assertEqual(report.rebuild(self.files,self.cfg), self.files)
        summary = json.loads(self.files["summary.json"])
        self.assertEqual(summary["model_updates"],0)
        for t,k in data.SHARDS:
            scores,stats = data.read(self.files,t,k,self.rows,self.table,self.ref[-2][k][t],self.ref[-1][t,k])
            self.assertLess(stats[:,-1].max(),2.e-6)
            self.assertGreater(stats[:,9].max(),0)
            self.assertTrue(np.any(scores[:,0]!=scores[:,1]))
            self.assertFalse(np.any(stats[self.rows[:,2]<4,9]))
            self.assertEqual(len(scores),len(self.rows))
        self.assertEqual(run.protocol(REV)["partitions"],["val"])

    def test_collapsed_gate_and_cross_leg(self):
        net = seeded("Pair",40)
        args,_ = self.val.batch(range(self.val.size),CPU)
        inputs,base = probe.ordered_inputs(net,args)
        self.assertTrue(torch.equal(base,net(*args)))
        f,p,g,z,one,roll = inputs
        half=torch.full_like(g,.5)
        out = probe.intervene(net.fusion,(f,p,half,z,one,roll),(f,p))["scores"]
        np.testing.assert_array_equal(out[:,0:2],out[:,5:7])
        r=net.fusion.residual
        a,b = r.messages(f,p,half,"Row")
        c,d = r.messages(f,p,half,"Pair")
        np.testing.assert_array_equal(out[:,2],net.fusion.classify(z+r.project(c,b)).numpy())
        np.testing.assert_array_equal(out[:,3],net.fusion.classify(z+r.project(a,d)).numpy())
        self.assertFalse(any(m.training for m in net.modules()))
        self.assertFalse(any(x.requires_grad or x.grad is not None for x in net.parameters()))

    def test_block_restart_and_corruption(self):
        net = seeded("Pair",40)
        ref = self.ref[-2]["Pair"]["last"]
        path = self.work/"recovery"
        calls = []
        def stop():
            calls.append(True)
            if len(calls) == 9:
                raise InterruptedError
        def replay(hook):
            return probe.replay(net,self.val,self.table,ref,CPU,path,"token",hook)
        with patch.object(probe,"EVAL",5):
            with self.assertRaises(InterruptedError):
                replay(stop)
            self.assertEqual(len(list(path.glob("*.block"))),1)
            x = replay(noop)
            with patch.object(probe,"intervene",side_effect=AssertionError):
                np.testing.assert_array_equal(x["scores"],replay(noop)["scores"])
            (path/"000000.block").write_bytes(b"damaged")
            np.testing.assert_array_equal(x["scores"],replay(noop)["scores"])

    def test_refuse_drift(self):
        with self.assertRaises(ValueError):
            data.model(self.work/"lastPair.pt",self.cfg,"Row","last",self.ref[-2]["Row"]["last"],CPU)
        with self.assertRaises(ValueError):
            data.model(self.work/"lastPair.pt",{}, "Pair","last",self.ref[-2]["Pair"]["last"],CPU)
        key = data.SHARDS["best","Row"][0]
        raw = unpack(self.files[key])
        raw["scores"][0,0] += .5
        with patch.object(data,"reference",return_value=self.ref):
            with self.assertRaises(ValueError):
                report.rebuild({**self.files,key:pack(raw)},self.cfg)
        with self.assertRaises(ValueError):
            data.reference({**self.files,"reference.npz":pack({"bad":np.zeros(1)})})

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
            with patch.object(data,'reference',return_value=self.ref):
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
