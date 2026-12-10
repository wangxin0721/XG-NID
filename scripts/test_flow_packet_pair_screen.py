"""Regressions for live triplet gradients, deduplicated reads and recovery accounting."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch_geometric.data import Batch

from flow_packet_pair_objective import ARMS, DIRECTIONS, PacketModel, SETTINGS, objective, optimizer, training
from run_flow_packet_pair_screen import probe
from test_flow_query_joint_packet2 import TinyGraphs
from test_packet_transition_readout import fixture
from xgnid.joint_transition_fusion import JointTransitionFusion


class LiveTripletTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = torch.device('cpu')
        self.source, graphs = fixture()
        self.ordered = JointTransitionFusion(self.source.fusion,'joint_ordered',42)
        self.graphs = graphs
        self.by_id = {g.sample_id:g for g in graphs}
        self.data = TinyGraphs(graphs)
        a,b,c,d = [g.sample_id for g in graphs[:4]]
        self.pairs = {a:{'positive':c,'H':d,'C':d,'direction':DIRECTIONS[0]},
                      b:{'positive':c,'H':d,'C':d,'direction':DIRECTIONS[1]}}
        self.rows = {part:[{'partition':part,'sample_id':g.sample_id,'label':int(g.y)} for g in graphs]
                     for part in ('train','val')}

    def models(self):
        return {n:PacketModel(self.source,self.ordered) for n in ARMS}

    def load(self,sid):
        return self.by_id[sid].clone()

    def test_dedup_matching_and_disposable_gradient(self):
        models = self.models()
        check = probe(models,self.data,self.rows['train'],self.pairs,self.load,self.device)
        self.assertEqual(check['same_input_max_abs_difference'],0)
        self.assertTrue(all(c['triplet_only_packet_gradient_l2']>0 for c in check['arms'].values()))
        main = Batch.from_data_list(self.graphs[:2])
        links = training.topology(main,self.device)
        reads = []
        def load(sid):
            reads.append(sid)
            return self.load(sid)
        p0,p0_counts = objective('P0',models['P0'],main,links,self.pairs,load,self.device)
        self.assertFalse(reads)
        c,counts = objective('C',models['C'],main,links,self.pairs,load,self.device)
        self.assertEqual(reads,[g.sample_id for g in self.graphs[2:4]])
        self.assertEqual([counts[k][1] for k in DIRECTIONS],[1,1])
        torch.testing.assert_close(c,p0+.25*sum(counts[k][0] for k in DIRECTIONS)/2)
        no_anchor,counts = objective('H',models['H'],main,links,{},load,self.device)
        torch.testing.assert_close(no_anchor,p0,atol=0,rtol=0)
        self.assertEqual(counts[DIRECTIONS[0]],(0.,0))
        self.assertEqual(set(p0_counts),{'nll'})

    def test_triplet_counts_survive_mid_epoch_restart(self):
        cfg = {**SETTINGS,'epochs':1,'batch_size':2,'eval_batch_size':4}
        def loss(n,m,b,l,_idx):
            return objective(n,m,b,l,self.pairs,self.load,self.device)
        def fit(out,stop=None):
            return training.fit(self.models(),self.data,self.rows,cfg,{'test':'triplet counts'},self.device,out,
                                optimizer_fn=optimizer,loss_fn=loss,stop_after_updates=stop)
        scratch = Path(__file__).resolve().parents[1]/'tmp'
        scratch.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            full = fit(root/'full')
            fit(root/'resume',1)
            resumed = fit(root/'resume')
        self.assertEqual(full['history'],resumed['history'])
        components = resumed['history'][1]['loss_components']
        self.assertEqual([components['H'][d]['count'] for d in DIRECTIONS],[1,1])
        for arm in ARMS:
            self.assertEqual(training.raw.state_digest(full['models'][arm]),training.raw.state_digest(resumed['models'][arm]))


if __name__=='__main__':
    unittest.main()
