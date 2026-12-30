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
from pair_confirmation_stats import SEEDS, ARMS, TAGS, PARTS, VIEWS
import pair_confirmation_report as report
import pair_confirmation_stats as stats
import run_pair_confirmation as run
from scales_joint_support import structure
from test_directional_joint import tiny_config, noop, REV
from test_scales_joint import graphs, CPU
from xgnid.directional_joint import JointOrdered
from xgnid.paired_fusion import PairedOrdered


class Design(unittest.TestCase):
    def test_frozen_protocol(self):
        cfg = run.protocol(REV)
        self.assertEqual((cfg["epochs"],cfg["batch"],cfg["seeds"]),(150,512,[45,46,47]))
        self.assertEqual(list(cfg["arms"]),["M2","Add","Pair"])
        self.assertEqual(cfg["partitions"],["train","val"])
        self.assertEqual(cfg["added_parameters"],dict(M2=0,Add=2304,Pair=2304))
        self.assertEqual(run.UPDATES,31650)
        self.assertEqual(run.UPDATES*len(SEEDS)*len(ARMS),284850)
        self.assertEqual(len(PARTS)*len(SEEDS),18)
        self.assertEqual((cfg['primary'],cfg['capacity_control']), ('Pair-M2@150','Pair-Add@150'))
        self.assertEqual((cfg['tail'],cfg['bootstrap'],cfg['group_seed']),(30,2000,42))
        self.assertEqual(len(report.RESULT),78)
        self.assertFalse(any('Row' in name or name.endswith('.pt') for name in report.RESULT))
        self.assertEqual(cfg['replay_views']['Pair'], list(replay.BASE))
        self.assertFalse(cfg['test_reads'] or cfg['automatic_followup'])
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

    def test_independent_signals_and_robustness(self):
        pairs = {"last": {}, "tail": {}}
        for control in stats.CONTROLS:
            name = "Pair-" + control
            pairs["last"][name] = dict(stats.describe([.01, .03, .02]), group_ci95_pp=[.001, .1])
            pairs["tail"][name] = stats.describe([.02, -.01, .03])
        runs = []
        for seed in SEEDS:
            tail = {k: dict(sd_pp=.1 if k == "Pair" else .2, churn_rate=.01 if k == "Pair" else .02)
                    for k in ARMS}
            fresh = dict(views={k: dict(nll_gain=.02, fixed=4, lost=2) for k in replay.BASE[1:]},
                         strata={k: dict(n=4, layouts=2, distinct_donors=3, mean_four_norm=.4,
                                         gain=dict(additive=dict(mean=.003, equal_layout=.002,
                                                                 delete_min=-.01, delete_max=.02)))
                                 for k in ("matched", "unique", "other", "twenty")})
            # Each endpoint and control is independent. Only the fixed last Pair may pass the gate.
            runs.append(dict(tail=dict(arms=tail), endpoints={
                tag: dict(frozen={k: json.loads(json.dumps(fresh)) for k in ("Pair", "Add")}) for tag in TAGS}))
        def verdict():
            return stats.verdict(pairs, runs)
        self.assertTrue(verdict()["strong_confirmation"])
        self.assertEqual(pairs["last"]["Pair-M2"]["omit_seed_mean_pp"]["45"], .025)
        # Better marginal means alone cannot substitute for joint wins on the same seed.
        x, y, z = [r["endpoints"]["last"]["frozen"]["Pair"] for r in runs]
        x["views"]["ij"]["nll_gain"] = -.001
        y["views"]["ji"]["nll_gain"] = -.001
        self.assertTrue(verdict()["independent"])
        self.assertFalse(verdict()["usage"] or verdict()["core_candidate"])
        x["views"]["ij"]["nll_gain"] = .01
        self.assertTrue(verdict()["core_candidate"])
        z["views"]["additive"] = None
        self.assertFalse(verdict()["usage"])
        z["views"]["additive"] = dict(nll_gain=.01, fixed=3, lost=1)
        x["strata"]["unique"]["gain"]["additive"]["mean"] = -.08
        self.assertFalse(verdict()["strong_confirmation"])
        self.assertTrue(verdict()["core_candidate"])
        x["strata"]["unique"]["gain"]["additive"]["mean"] = .003
        for run in runs:
            run["tail"]["arms"]["Pair"]["churn_rate"] = .03
        self.assertFalse(verdict()["stability"]["M2"]["supported"])
        self.assertTrue(verdict()["strong_confirmation"])
        for key in ("Pair-Add", "Pair-M2"):
            original = pairs["last"][key]
            pairs["last"][key] = dict(stats.describe([.06, -.04, .03]), group_ci95_pp=[.001, .1])
            self.assertTrue(verdict()["core_candidate"])
            self.assertFalse(verdict()["strong_confirmation"])
            pairs["last"][key] = dict(stats.describe([.2, -.04, -.03]), group_ci95_pp=[-.1, .1])
            self.assertFalse(verdict()["independent"])
            pairs["last"][key] = original
            pairs["tail"][key] = stats.describe([-.02, .01, -.03])
            self.assertFalse(verdict()["core_candidate"])
            pairs["tail"][key] = stats.describe([.02, -.01, .03])

    def test_fixed_gate_and_leg_swap(self):
        torch.manual_seed(79)
        f,p,fd,pd,g,z = torch.randn(6,13,32)
        g = g.sigmoid()
        for k in ("Add","Pair"):
            head = PairedOrdered(k).fusion.requires_grad_(False).eval()
            head.residual.write.normal_(std=.07)
            score, norms = replay.compare(head,(f,p,g,z),(fd,pd),view_names=VIEWS)
            self.assertEqual(tuple(score.shape),(13,6,8))
            r = lambda x,y: head.residual(x,y,g,k)
            ii,ij,ji,jj = r(f,p),r(f,pd),r(fd,p),r(fd,pd)
            values = [ii,ii*0,ij,ji,jj,ij+(ji-jj)]
            if k!="Add":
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
        plan, desc = structure(data,noop,True)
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

    def race(self, folder, seed=46):
        return run.race_for(self.work/folder,self.cfg,self.data,self.data,CPU,noop,seed)

    def test_rebuild_and_independent_f1(self):
        self.assertEqual(report.rebuild(self.files,self.cfg), self.files)
        self.assertEqual(set(self.files),set(report.RESULT))
        with self.assertRaises(ValueError):
            run.verify_config(self.cfg,REV)
        summary = json.loads(self.files["summary.json"])
        self.assertEqual(summary["updates_per_seed_arm"],8)
        self.assertEqual(summary["total_updates"],72)
        self.assertEqual(summary["seeds"],list(SEEDS))
        self.assertTrue(json.loads(self.files["audit.json"])["passed"])
        self.assertNotIn("usage", summary["assessment"]["replay"]["last"]["Add"])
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
                self.assertEqual(set(obj["contrasts"]), {"Pair-M2","Pair-Add","Add-M2"})
                self.assertEqual(set(obj["frozen"]),set(ARMS))
                ids = self.plan.table[:,-2]!=np.arange(len(y))
                chunks = [unpack(self.files[f"seed{seed}/"+path]) for path in PARTS[tag,"Pair"]]
                logits = np.concatenate([p["scores"] for p in chunks]).astype(float)
                true = logits[np.arange(len(y)),:,y]
                expected = (true[ids,0]-true[ids,5]).mean()
                self.assertAlmostEqual(expected,obj["frozen"]["Pair"]["views"]["additive"]["nll_gain"])
                self.assertEqual(logits.shape,(len(y),6,8))
                for i,name in enumerate(replay.BASE[1:],1):
                    subset = np.ones_like(ids) if name=="off" else ids
                    view = obj["frozen"]["Pair"]["views"][name]
                    self.assertAlmostEqual(view["nll_gain"],(true[subset,0]-true[subset,i]).mean())
                    p = logits[subset].argmax(-1)
                    net = (p[:,0]==y[subset]).sum()-(p[:,i]==y[subset]).sum()
                    self.assertEqual(net,view["fixed"]-view["lost"])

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
            if race.updates==2 and k=="Add":
                raise RuntimeError("partial")
        race.step = abort
        with self.assertRaisesRegex(RuntimeError,"partial"):
            race.fit()
        pos = run.progress(self.work/"broken")
        self.assertEqual(pos["46"]["updates"],2)
        self.assertIsNone(pos["47"])
        recovered = self.race("broken")
        recovered.fit()
        finished = self.race("done")
        self.assertEqual(recovered.s["history"],finished.s["history"])
        for k in ARMS:
            self.assertEqual(digest(recovered.nets[k].state_dict()),digest(finished.nets[k].state_dict()))
            self.assertEqual(digest(recovered.s["best"][k]["state"]),digest(finished.s["best"][k]["state"]))
        with patch.object(run.previous.RowRace,"step",side_effect=AssertionError):
            for seed in SEEDS:
                end = self.race("done",seed)
                end.fit()
                self.assertEqual(end.updates,8)
        with self.assertRaisesRegex(ValueError,"drift"):
            run.race_for(self.work/"broken",dict(self.cfg,source_commit="b"*40),
                         self.data,self.data,CPU,noop,46)

    def test_tamper_rejected(self):
        for key in (report.FLAGS,"seed46/"+report.TRACES["Pair"]):
            raw = gzip.decompress(self.files[key])
            with self.assertRaises(ValueError):
                report.rebuild({**self.files,key:gzip.compress(bytes([255])+raw[1:])},self.cfg)
        key = "seed45/"+PARTS["last","Pair"][0]
        piece = unpack(self.files[key])
        piece["scores"][0,0] += .01
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:pack(piece)},self.cfg)
        key = "seed45/checks.json"
        checks = json.loads(self.files[key])
        checks["gradients"]["M2"][0]["fusion_update"][0] = 1
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:dump(checks)},self.cfg)
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:self.files["seed47/checks.json"]},self.cfg)

    def test_order_and_receipt(self):
        key = "seed47/ledger.json"
        record = json.loads(self.files[key])
        record[1]["order"] = record[2]["order"]
        with self.assertRaises(ValueError):
            report.rebuild({**self.files,key:dump(record)},self.cfg)
        with self.assertRaises(ValueError):
            run.receipt(self.files, REV, "abc")
        with self.assertRaises(ValueError):
            run.receipt({**self.files, "leak.pt": b"unregistered"}, REV, "b"*40)
        with self.assertRaises(ValueError):
            run.receipt({**self.files, "report.md": b"modified"}, REV, "b"*40)
        with self.assertRaises(ValueError):
            self.race("unknown",seed=42)
        with self.assertRaises(ValueError):
            with patch.object(run.previous, "prepare_joint", side_effect=AssertionError), \
                    patch.object(run, "upstream", side_effect=ValueError("bad seal")):
                run.compute(self.work,self.work,REV,noop,lambda _:None)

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
            path = f"outputs/{state['directory']}/{run.RECEIPT}"
            raw = subprocess.check_output(["git","--git-dir",str(bare),"show",state["final"]+":"+path])
            end = json.loads(raw)
            self.assertEqual(end["result_commit"],state["first"])
            self.assertEqual(end["sha256"],state["ready"])
            self.assertEqual(end["verified_endpoints"],18)
            self.assertEqual(end["total_updates"],72)
            self.assertTrue(end["recomputed_from_evidence"])
            self.assertEqual(end["seeds"],list(SEEDS))
            with run.FileLock(str(repo/"tmp"/(run.OUT+".lock"))):
                with patch.object(run, "publish_run", side_effect=AssertionError):
                    run.main(repo, REV)


if __name__ == "__main__":
    unittest.main(verbosity=2)
