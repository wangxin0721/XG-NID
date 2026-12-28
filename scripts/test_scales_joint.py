"""Stage 26 tests use synthetic graphs and an optional file-only Git remote."""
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

import scales_joint_report as report
import scales_joint_stats as stats
import run_scales_joint as run
from directional_cf_report import pack, unpack
from directional_joint_data import Packed
from directional_joint_train import digest
from run_scales_joint import ScaleRace as Race
from directional_replication_stats import draws
from dpti_replay import dump
from scales_joint_replay import ARMS, VIEWS, TAGS, SEEDS, alternatives
from scales_joint_support import structure, validate_flags
from test_directional_joint import tiny_config, noop, REV
from test_directional_residual import generated
from xgnid.directional_joint import JointOrdered
from xgnid.directional_loo import encode_original, through_ordered
from xgnid.evidence_scales import factors, intervals
from test_evidence_scales import example,PATTERN
from xgnid.scales_joint import ScaleOrdered, DEPTH, windows, write

CPU = torch.device("cpu")


def graphs():
    result = []
    for i, n in enumerate(list(range(1, 21))+[12, 10]):
        item = generated(n, 30+i, {7: 1, 8: 2, 11: 3, 14: 4}.get(i, 0))
        item.y = torch.tensor([i % 8])
        result.append(item)
    for i,seq in enumerate(["0","1","00","01","0-1","1-0","---","0-",PATTERN]):
        item = example(seq)
        item.y = torch.tensor([(i+1)%8])
        result.append(item)
    return Packed([Batch.from_data_list(result[:9]), Batch.from_data_list(result[9:])])


def fixture(data):
    rows = data.conditions(data)
    flags, summary = structure(data, noop, True)
    cfg = dict(run.protocol(REV), **tiny_config(data, rows))
    cfg.update(arms=ARMS, tail=2, protocol=run.LOCK, prior_results=run.FINAL,
               preparation_seconds=0., support=dict(train=summary, val=summary))
    return cfg, flags, rows


class Model(unittest.TestCase):
    def setUp(self):
        self.graphs = graphs()
        self.args, _ = self.graphs.batch(range(self.graphs.size), CPU)
        self.plan,self.info = structure(self.graphs, noop, True)

    def test_stage25_and_epoch_zero(self):
        batch, t, edges = self.args
        base = JointOrdered("M2").eval()
        with torch.no_grad():
            base.message.output.weight.normal_(generator=torch.Generator().manual_seed(17))
            base.readout.output.weight.fill_(.05)
            l,z = factors(base.message.query,t.x,t.d,t.x[:,4:])
            a = t.x[:,3].bool()
            layout = intervals(t.owner,a,l,False)
            content = intervals(t.owner,a,z,True)
            l2 = windows(base.message.query,t,3)
            for block,x,y in ((l2.j,layout.pure,content.pure),(l2.u,layout.ordinary,content.ordinary)):
                torch.testing.assert_close(block,torch.stack((x,y),1),atol=1e-12,rtol=0)
            trunk = encode_original(base,batch)
            msg = base.message(t,"Z2")
            for arm,k in DEPTH.items():
                net = ScaleOrdered(arm).eval()
                self.assertEqual(digest(net.state_dict()),digest(JointOrdered("M2").state_dict()))
                net.load_state_dict(base.state_dict())
                net.strength = 0.
                self.assertTrue(torch.equal(net(*self.args),base(*self.args)))
                net.strength = 1.
                ref = msg.clone()
                for j,x in enumerate((layout,content)):
                    part = x.ordinary if arm=="U2" else x.pure
                    ref[:,j*24:j*24+k*8] += part[:,:k].flatten(1).float()
                self.assertTrue(torch.equal(net.packet_message(*self.args),ref))
                self.assertTrue(torch.equal(through_ordered(base,base,trunk,t,edges,ref).logits,net(*self.args)))

    def test_isolated_gradients(self):
        _,t,_ = self.args
        for arm in VIEWS:
            net = ScaleOrdered(arm)
            w = windows(net.message.query,t,DEPTH[arm])
            for lane in (0,1):
                v = (w.u if arm=="U2" else w.j)[:,lane,-1]
                loss = v.square().sum()
                grad = torch.autograd.grad(loss,net.message.query.weight,retain_graph=True)[0]
                self.assertGreater(grad.norm(),0.)
                self.assertFalse(grad[8:].any())
                self.assertEqual(bool(grad[:,4:20].any()),lane==1)
                self.assertIsNone(net.message.output.weight.grad)

    def test_support_and_controls(self):
        batch,t,edges = self.args
        net = ScaleOrdered("S3")
        h = t.x[:,4:]
        alt = [h[torch.from_numpy(q)] for q in (self.plan.donor,self.plan.swap)]
        self.assertEqual(self.plan.table[-1,-1],4)
        self.assertTrue((self.plan.table[:,-2]!=np.arange(self.graphs.size)).any())
        for arm in ("S2","S3"):
            views,x,u,_ = alternatives(net,t,arm,*alt)
            k = DEPTH[arm]
            lane = 8*(k-1)
            self.assertFalse(views["no_L"][:,lane:lane+8].any())
            self.assertFalse(views["no_P"][:,24+lane:32+lane].any())
            self.assertTrue(torch.equal(views[arm][:,:24],views["donor"][:,:24]))
            for key in ("swap","donor"):
                self.assertFalse(torch.equal(views[arm],views[key]))
                self.assertTrue(torch.equal(views[arm][:,:24+lane],views[key][:,:24+lane]))
            norm = views["norm_U"][:,:48].reshape(-1,2,3,8)[:,:,k-1]
            torch.testing.assert_close(norm.norm(dim=-1),x.norm(dim=-1),rtol=1e-6,atol=1e-7)
        self.assertTrue(torch.equal(views["S3"][t.owner==1],views["S2"][t.owner==1]))
        self.assertTrue(torch.equal(views["S3"][t.owner==28],views["no_P"][t.owner==28]))

    def test_no_label_routing_and_bad_chain(self):
        self.graphs.v["y"].fill_(7)
        self.assertEqual(structure(self.graphs,noop,True)[1],self.info)
        self.assertTrue(all(self.info["counts"].values()))
        self.graphs.v["dst"][0] = 0
        with self.assertRaisesRegex(ValueError, "chain"):
            structure(self.graphs, noop)

    def test_length_attribution_and_joint_draws(self):
        y = np.tile(np.arange(8),3)
        n = np.repeat([10,20,3],8)
        a,b = y.copy(),y.copy()
        a[10],a[19],b[0],b[1] = 5,7,6,6
        g = np.arange(len(y))
        g[-1] = 7
        v = stats.lengths(y,n,a,b)
        self.assertGreater(v["ten_pp"],0)
        self.assertLess(v["twenty_pp"],0)
        self.assertLess(v["other_pp"],0)
        self.assertLess(v["no10_20_pp"],0)
        self.assertAlmostEqual(v["ten_pp"]+v["twenty_pp"]+v["other_pp"],stats.f1(y,a)-stats.f1(y,b))
        self.assertEqual(stats.lengths(y,n*0+5,a,b)["ten_pp"],0.)
        self.assertIsNone(stats.lengths(y,n*0+10,a,b)["no10_pp"])
        sims = draws(np.stack([y, g], 1), {0:a, 1:b}, 5)
        rng = np.random.default_rng(42)
        for j in range(5):
            subset = np.concatenate([np.flatnonzero(g == t) for t in rng.integers(23, size=23)])
            for k, p in enumerate((a, b)):
                self.assertAlmostEqual(stats.f1(y[subset], p[subset]), sims[k][j])

    def test_locked_plan_and_invalid_upstream(self):
        cfg = run.protocol(REV)
        self.assertEqual((cfg["seeds"], list(cfg["arms"])), ([42, 43, 44], ["M2", "U2", "S1", "S2", "S3"]))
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
                    seed_value=seed, arms=ARMS, model_factory=ScaleOrdered)

    def test_evidence_and_recount(self):
        self.assertEqual(set(self.files), set(report.RESULT))
        self.assertEqual(report.rebuild(self.files, self.cfg), self.files)
        self.assertTrue(all(x["updates"] == 8 for x in run.progress(self.work).values()))
        audit = json.loads(self.files["audit.json"])
        self.assertEqual(audit["verified_endpoints"], 30)
        self.assertEqual(audit["frozen_endpoints"], 24)
        self.assertEqual(len(audit["sha256"]), len(report.RESULT)-1)
        self.assertEqual(len({json.loads(self.files[f"seed{s}/ledger.json"])[1]["order"] for s in SEEDS}), 3)
        summary = json.loads(self.files["summary.json"])
        for tag in TAGS:
            for key, row in summary["combined"][tag].items():
                by_seed = [r["endpoints"][tag]["contrasts"][key] for r in summary["runs"].values()]
                self.assertEqual(row["mean_pp"], float(np.mean([r["delta_pp"] for r in by_seed])))
                self.assertAlmostEqual(row["mean_pp"], row["ten_pp"]+row["twenty_pp"]+row["other_pp"])
        with self.assertRaises(ValueError):
            run.audit(self.files, REV)  # toy config must never pass the production budget

    @torch.no_grad()
    def test_frozen_swaps_match_independent_forwards(self):
        args,y = self.val.batch(range(self.val.size), CPU)
        batch,t,edges = args
        unit = {k:self.files["seed44/"+k] for k in report.MEMBERS}
        saved = report.interventions(unit,len(y))
        for arm,views in VIEWS.items():
            state = torch.load(self.work/"seed44"/"models"/arm/"last.pt", map_location=CPU,
                               weights_only=True)["state"]
            m = ScaleOrdered(arm,44).eval()
            m.load_state_dict(state)
            k = DEPTH[arm]
            l,z = factors(m.message.query,t.x,t.d,t.x[:,4:])
            present = t.x[:,3].bool()
            A = intervals(t.owner,present,l,False)
            B = intervals(t.owner,present,z,True)
            base = m.message(t,"Z2")
            assert m.strength==1
            p = saved["last",arm]
            for j,view in enumerate(views):
                if view in ARMS:
                    native = ScaleOrdered(view,44).eval()
                    native.load_state_dict(state)
                    logits = native(*args)
                else:
                    cubes = torch.stack((A.pure,B.pure),1)[:,:,:k].clone()
                    raw = torch.stack((A.ordinary,B.ordinary),1)[:,:,:k]
                    if view=="U3":
                        cubes = raw
                    elif view=="U_top":
                        cubes[:,:,-1] = raw[:,:,-1]
                    elif view=="no_mixed":
                        active = (B.support[:,k-1]>0)&(B.support[:,k-1]<k)
                        cubes[active,1,-1]=0
                    elif view in ("no_L","no_P"):
                        cubes[:,int(view=="no_P"),-1]=0
                    elif view=="norm_U":
                        u = raw[:,:,-1]
                        ok = u.norm(dim=-1)>0
                        cubes[:,:,-1][ok]=torch.nn.functional.normalize(u[ok],dim=-1)*cubes[:,:,-1][ok].norm(dim=1,keepdim=True)
                    elif view=="x10":
                        cubes[:,:,-1]*=10
                    elif view in ("donor","swap"):
                        hist = t.x[torch.from_numpy(getattr(self.flags,view)),4:]
                        z1 = factors(m.message.query,t.x,t.d,hist)[1]
                        cubes[:,1,-1] = intervals(t.owner,present,z1,True).pure[:,k-1]
                    else:
                        self.fail(view)
                    trunk = encode_original(m,batch)
                    logits = through_ordered(m,m,trunk,t,edges,base+write(cubes)).logits
                nll = -logits[torch.arange(len(y)),y].numpy()
                np.testing.assert_allclose(nll,p["nll"][:,j],atol=1e-6,rtol=0)
                np.testing.assert_array_equal(logits.argmax(1).numpy(),p["pred"][:,j])
                if not j:
                    prob = logits.exp()
                else:
                    dp = (prob-logits.exp()).abs().amax(1).numpy()
                    np.testing.assert_allclose(dp,p["prob_change"][:,j-1],atol=1e-7,rtol=0)

    def test_ramp(self):
        race = self.race("ramp")
        observed = []
        for arm,net in race.nets.items():
            self.assertEqual(net.strength,0.)
            net.register_forward_pre_hook(lambda m,args:observed.append((m.arm,m.strength)))
        race.fit()
        for arm in ARMS:
            values = [v for k,v in observed if k==arm]
            self.assertEqual(values[:4],[0.,.25,.50,.75])
            self.assertTrue(all(x==1. for x in values[4:]))

    def test_tamper_refused(self):
        for key in (report.FLAGS,"seed44/validation/S2.u8.gz"):
            bad = dict(self.files)
            bad[key] = gzip.compress(bytes([255])+gzip.decompress(bad[key])[1:])
            with self.assertRaises(ValueError):
                report.rebuild(bad,self.cfg)
        frozen = "seed42/"+report.PARTS["last","S3"][0]
        z = unpack(self.files[frozen])
        z["peak"][0,1] = 1.
        with self.assertRaisesRegex(ValueError,"Unsupported"):
            report.rebuild({**self.files,frozen:pack(z)},self.cfg)
        checks = "seed42/checks.json"
        bad = json.loads(self.files[checks])
        bad["initial"]["parameters"]["S2"] += 1
        with self.assertRaisesRegex(ValueError,"parameter"):
            report.rebuild({**self.files,checks:dump(bad)},self.cfg)
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,frozen:self.files[frozen.replace("seed42","seed43")]},self.cfg)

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
            if race.updates == 2 and k == "S2":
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
