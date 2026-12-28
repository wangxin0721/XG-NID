"""Synthetic CPU-only training, rollback, paired analyses and optional file:// release."""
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

from directional_cf_report import pack, unpack
from directional_joint_train import digest
from dpti_replay import dump
import row_replication_replay as replay
from row_replication_replay import SEEDS, ARMS, TAGS, PARTS
import row_replication_report as report
import row_replication_stats as stats
import run_row_replication as run
from test_directional_joint import tiny_config, noop, REV
from test_scales_joint import graphs, CPU
from xgnid.directional_joint import JointOrdered
from xgnid.paired_fusion import PairedOrdered


class Design(unittest.TestCase):
    def test_frozen_protocol(self):
        cfg = run.protocol(REV)
        self.assertEqual((cfg["epochs"],cfg["batch"],cfg["seeds"]),(150,512,[42,43,44]))
        self.assertEqual(list(cfg["arms"]),["M2","Add","Row","Pair"])
        self.assertEqual(cfg["partitions"],["train","val"])
        self.assertEqual(cfg["added_parameters"],dict(M2=0,Add=2304,Row=2304,Pair=2304))
        self.assertEqual(run.UPDATES,31650)
        self.assertEqual(run.UPDATES*len(SEEDS)*len(ARMS),379800)
        self.assertEqual(len(PARTS)*len(SEEDS),24)
        with self.assertRaises(ValueError):
            run.verify_prior({}, {}, b"wrong")

    def test_identical_to_previous_models(self):
        data = graphs()
        args,_ = data.batch(range(data.size),CPU)
        for seed in SEEDS:
            baseline = JointOrdered("M2",seed).eval()
            net = PairedOrdered("M2",seed).eval()
            original = {k:v for k,v in net.state_dict().items() if not k.startswith("fusion.residual.")}
            self.assertEqual(digest(original),digest(baseline.state_dict()))
            with torch.no_grad():
                y = baseline(*args)
                for k in ARMS:
                    self.assertTrue(torch.equal(PairedOrdered(k,seed).eval()(*args),y))
            self.assertEqual(sum(p.numel() for p in baseline.parameters()),866696)

    def test_no_selection_on_familiar_seed(self):
        runs = {}
        scores = {"last":{},"tail":{}}
        for k in stats.CONTROLS:
            scores["last"]["Row-"+k] = stats.describe([.04,.01,.02])
            scores["tail"]["Row-"+k] = stats.describe([.01,.03,.02])
        for seed in SEEDS:
            values = {k:dict(sd_pp=.1 if k=="Row" else .2,churn_rate=.01 if k=="Row" else .04) for k in ARMS}
            v = {k:dict(nll_gain=.002) for k in stats.USAGE}
            runs[str(seed)] = dict(tail=dict(arms=values),endpoints=dict(last=dict(frozen=dict(Row=dict(views=v)))))
        ok = stats.verdict(scores,runs)
        self.assertTrue(ok["core_candidate"] and ok["stability"]["Pair"]["supported"])
        scores["last"]["Row-Add"] = stats.describe([.1,.002,-.01])
        self.assertFalse(stats.verdict(scores,runs)["independent"])
        runs["44"]["endpoints"]["last"]["frozen"]["Row"]["views"]["ij"]=None
        self.assertFalse(stats.verdict(scores,runs)["usage"])

    def test_fixed_gate_and_leg_swap(self):
        torch.manual_seed(79)
        f,p,fd,pd,g,z = torch.randn(6,13,32)
        g = g.sigmoid()
        for k in ("Row","Add","Pair"):
            head = PairedOrdered(k).fusion.requires_grad_(False).eval()
            head.residual.write.normal_(std=.07)
            score, norms = replay.compare(head,(f,p,g,z),(fd,pd))
            r = lambda x,y: head.residual(x,y,g,k)
            ii,ij,ji,jj = r(f,p),r(f,pd),r(fd,p),r(fd,pd)
            values = [ii,ii*0,ij,ji,jj,ij+(ji-jj)]
            if k!="Add":
                values.append(head.residual(f,p,g,"Pair" if k=="Row" else "Row"))
                self.assertGreater(norms[:,1].max().item(),.005)
            else:
                self.assertLess(norms[:,1].max().item(),1.e-5)
            for j,a in enumerate(values):
                torch.testing.assert_close(score[:,j],head.classify(z+a),rtol=0,atol=0)


class Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        data = cls.data = graphs()
        rows = cls.rows = data.conditions(data)
        plan, desc = run.structure(data,noop,True)
        cls.plan = plan
        cfg = cls.cfg = dict(run.protocol(REV), **tiny_config(data,rows))
        cfg.update(arms=ARMS,tail=2,protocol=run.LOCK,prior_results=run.FINAL,
                   preparation_seconds=0.,support=dict(train=desc,val=desc))
        # Use the same evaluation batch shape in validation, encoding and replay.
        for name in ("directional_joint_train.EVAL","paired_fusion_replay.EVAL"):
            change = patch(name,5)
            change.start()
            cls.addClassCleanup(change.stop)
        cfg["eval_batch"] = 5
        cls.files = run.paired_runs(cls.work/"done",cfg,data,data,rows,plan,graphs,CPU,noop,lambda _:None)

    def race(self, folder, seed=43):
        return run.race_for(self.work/folder,self.cfg,self.data,self.data,CPU,noop,seed)

    def test_rebuild_and_independent_f1(self):
        self.assertEqual(report.rebuild(self.files,self.cfg), self.files)
        self.assertEqual(set(self.files),set(report.RESULT))
        with self.assertRaises(ValueError):
            run.verify_config(self.cfg,REV)
        summary = json.loads(self.files["summary.json"])
        self.assertEqual(summary["updates_per_seed_arm"],8)
        y = np.array(self.rows)[:,0]
        fn = lambda p: 100*sum(2*np.sum((p==y)&(y==j))/max(1,np.sum(y==j)+np.sum(p==j)) for j in range(8))/8
        for seed in SEEDS:
            details = json.loads(self.files[f"seed{seed}/metrics.json"])
            for k in ARMS:
                raw = self.files[f"seed{seed}/"+report.TRACES[k]]
                preds = np.frombuffer(gzip.decompress(raw),np.uint8).reshape(3,-1)
                values = [fn(p) for p in preds]
                arm = details["arms"][k]
                self.assertAlmostEqual(100*arm["last"]["macro_f1"],values[-1])
                self.assertEqual(arm["best"]["epoch"],1+int(np.argmax(values[1:])))
                self.assertAlmostEqual(details["tail"]["arms"][k]["mean_pct"],np.mean(values[1:]))
            for tag in TAGS:
                obj = details["endpoints"][tag]
                self.assertAlmostEqual(obj["row_minus_pair"]["operator"]+obj["row_minus_pair"]["weights"],
                                       obj["contrasts"]["Row-Pair"]["nll_gain"])
                ids = self.plan.table[:,-2]!=np.arange(len(y))
                chunks = [unpack(self.files[f"seed{seed}/"+path]) for path in PARTS[tag,"Row"]]
                logits = np.concatenate([p["scores"] for p in chunks]).astype(float)
                true = logits[np.arange(len(y)),:,y]
                expected = (true[ids,0]-true[ids,5]).mean()
                self.assertAlmostEqual(expected,obj["frozen"]["Row"]["views"]["additive"]["nll_gain"])

    def test_rollback_and_finished_seeds(self):
        race = self.race("broken")
        def stop():
            if race.updates==1:
                raise InterruptedError("SIGTERM")
        race.stop = stop
        with self.assertRaises(InterruptedError):
            race.fit()
        race = self.race("broken")
        self.assertEqual(race.updates,1)
        step = race.step
        def abort(k,args,y):
            step(k,args,y)
            if race.updates==2 and k=="Row":
                raise RuntimeError("partial")
        race.step = abort
        with self.assertRaisesRegex(RuntimeError,"partial"):
            race.fit()
        pos = run.progress(self.work/"broken")
        self.assertEqual(pos["43"]["updates"],2)
        self.assertIsNone(pos["44"])
        recovered = self.race("broken")
        recovered.fit()
        finished = self.race("done")
        self.assertEqual(recovered.s["history"],finished.s["history"])
        for k in ARMS:
            self.assertEqual(digest(recovered.nets[k].state_dict()),digest(finished.nets[k].state_dict()))
            self.assertEqual(digest(recovered.s["best"][k]["state"]),digest(finished.s["best"][k]["state"]))
        with patch.object(run.RowRace,"step",side_effect=AssertionError):
            for seed in SEEDS:
                end = self.race("done",seed)
                end.fit()
                self.assertEqual(end.updates,8)
        with self.assertRaisesRegex(ValueError,"drift"):
            run.race_for(self.work/"broken",dict(self.cfg,source_commit="b"*40),
                         self.data,self.data,CPU,noop,43)

    def test_tamper_rejected(self):
        for key in (report.FLAGS,"seed43/"+report.TRACES["Pair"]):
            raw = gzip.decompress(self.files[key])
            with self.assertRaises(ValueError):
                report.rebuild({**self.files,key:gzip.compress(bytes([255])+raw[1:])},self.cfg)
        key = "seed42/"+PARTS["last","Row"][0]
        piece = unpack(self.files[key])
        piece["scores"][0,0] += .01
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:pack(piece)},self.cfg)
        key = "seed42/checks.json"
        checks = json.loads(self.files[key])
        checks["gradients"]["M2"][0]["fusion_update"][0] = 1
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:dump(checks)},self.cfg)
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:self.files["seed44/checks.json"]},self.cfg)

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
