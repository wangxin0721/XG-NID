import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Batch

import difficulty
import screen
from test_packet_transition_readout import fixture
from test_flow_query_joint_packet2 import TinyGraphs
from xgnid.joint_transition_fusion import JointTransitionFusion


class FlowHeadTests(unittest.TestCase):
    def test_group_exclusion_and_class_mass(self):
        rng = np.random.default_rng(7)
        n = 1600
        x = rng.normal(size=(n,32))
        x[:,0] = np.arange(n)
        ids = ["id-"+str(i) for i in range(n)]
        groups = ["group-"+str(i//2) for i in range(n)]
        y = np.arange(n)%8
        folds = difficulty.folds_for(groups)
        with patch.object(difficulty,"fit_head",wraps=difficulty.fit_head) as fitted:
            heads,rows,mass = difficulty.fit_tables(ids,y,x,groups)
        for k in range(5):
            seen = fitted.call_args_list[k].args[0][:,0].astype(int)
            self.assertEqual(set(seen),set(np.flatnonzero(folds!=k)))
            self.assertTrue(set(np.array(groups)[seen]).isdisjoint(np.array(groups)[folds==k]))
        self.assertEqual(len(fitted.call_args_list[-1].args[0]),n)
        self.assertEqual(set(r["sample_id"] for r in rows),set(ids))
        self.assertTrue(all(abs(r["weight_sum"]-r["samples"])<1e-8 for r in mass))
        self.assertTrue(all(0 < r["weight"]<=2 for r in rows))
        self.assertEqual(difficulty.table(ids,y,x,groups,heads),(rows,mass))


class SpecialistTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.source,self.graphs = fixture()
        self.ordered = JointTransitionFusion(self.source.fusion,"joint_ordered",42)
        self.rows = {s:[{"partition":s,"sample_id":g.sample_id,"label":int(g.y)} for g in self.graphs]
                     for s in ("train","val")}
        self.data = TinyGraphs(self.graphs)
        self.device = torch.device("cpu")

    def models(self):
        return {n:screen.Specialist(self.source,self.ordered,n) for n in screen.ARMS}

    def test_matching_and_gradient_path(self):
        models = self.models()
        weights = np.linspace(.6,1.4,len(self.graphs))
        probe = screen.verify_probe(models,self.data,self.rows["train"],weights,self.device)
        self.assertEqual(probe["M1"]["trainable_parameters"],probe["M2"]["trainable_parameters"])
        batch = Batch.from_data_list(self.graphs)
        links = screen.training.topology(batch,self.device)
        a,b = models["M1"],models["M2"]
        a.train()
        self.assertFalse(any(m.training for m in a.modules()))
        torch.testing.assert_close(a(batch,links),b(batch,links),rtol=0,atol=0)
        screen.objective(a,batch,links).backward()
        screen.objective(b,batch,links,np.ones(len(weights))).backward()
        for p,q in zip(a.parameters(),b.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
        initial = a(batch,links)
        with torch.no_grad():
            a.aux.weight.add_(9.)
        torch.testing.assert_close(initial,a(batch,links),rtol=0,atol=0)
        fused,aux = b.losses(batch,links)
        want = fused+screen.SETTINGS["aux_lambda"]*(aux*aux.new_tensor(weights)).mean()
        torch.testing.assert_close(screen.objective(b,batch,links,weights),want)

    def test_paired_resume(self):
        models = self.models()
        cfg = {**screen.SETTINGS,"epochs":1,"batch_size":3,"eval_batch_size":4}
        weights = np.linspace(.6,1.4,len(self.graphs))
        def loss(n,m,b,l,idx):
            return screen.objective(m,b,l,weights[idx] if n=="M2" else None)
        def fit(current,output,stop=None):
            return screen.training.fit(current,self.data,self.rows,cfg,{"demo":1},self.device,output,
                                       loss_fn=loss,optimizer_fn=screen.optimizer,stop_after_updates=stop)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = fit(models,root/"full")
            fit(self.models(),root/"resume",1)
            resumed = fit(self.models(),root/"resume")
            self.assertEqual(full["history"],resumed["history"])
            for n in models:
                self.assertEqual(screen.raw.state_digest(full["models"][n]),screen.raw.state_digest(resumed["models"][n]))

    def test_pair_counts(self):
        records = [{"label":i,"flow_group":"flow_wrong","predictions":{n:i for n in ("Ordered",*screen.ARMS)}}
                   for i in range(8)]
        records[0]["predictions"]["M1"]=2
        records[1]["predictions"]["M2"]=3
        result = screen.summarize(records)
        self.assertEqual(result["pairs"]["M2-M1"]["groups"]["hard"],{"n":8,"repaired":1,"regressed":1,"net":0})
        self.assertFalse(result["eligible_for_shuffled_control"])


if __name__=="__main__":
    unittest.main()
