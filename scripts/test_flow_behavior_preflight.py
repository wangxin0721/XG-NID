"""Small synthetic checks for the train-only preflight and the graph audit."""
import itertools
import json
import unittest
from unittest.mock import patch
from copy import deepcopy
from pathlib import Path

import torch
from torch_geometric.data import Batch

from xgnid import flow_behavior as b
import flow_behavior_preflight as g
import launch_flow_behavior_preflight as publish
import audit_flow_behavior_paths as paths
from xgnid.attention_operator_pair import OperatorClassifier


def small():
    ids,groups,y = [],[],[]
    for i in range(90):
        name = 'group'+str(i)
        for k in range(8):
            ids.append(name+'-'+str(k))
            groups.append(name)
            y.append(k)
    rng = torch.Generator().manual_seed(691)
    flow = torch.randn(len(ids),82,dtype=torch.double,generator=rng)
    flow[:,1] = 1.
    n = torch.arange(len(ids))%5
    blocks = []
    for i,m in enumerate(n.tolist()):
        if not m:
            continue
        d = torch.randint(0,2,(m+1,),generator=rng)
        codes = d[:-1]*2+d[1:]
        block = torch.zeros(m,7)
        block[torch.arange(m),codes] = 1
        block[:,4] = torch.rand(m,generator=rng)
        block[:,5] = torch.randn(m,generator=rng)
        block[:-1,6] = 1
        blocks.append(block)
    return ids,groups,y,flow,n,torch.cat(blocks),torch.ones_like(n,dtype=torch.bool)


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_permutation_identity(self):
        for m in range(3,7):
            x = torch.tensor([[2.,1.,2.,5.,0.,2.],[1.,1.,1.,1.,1.,1.]],dtype=torch.double)[:,:m]
            for fixed in (False,True):
                perms = list(itertools.permutations(range(int(fixed),m)))
                orders = [[0]+list(p) if fixed else list(p) for p in perms]
                actual, ref = b.expectation(x,fixed)
                brute = x[:,orders].diff(dim=2).abs().mean((1,2))
                torch.testing.assert_close(actual,x.diff(dim=1).abs().mean(1))
                torch.testing.assert_close(brute,ref,atol=1e-12,rtol=1e-12)
                torch.testing.assert_close(b.expectation(x+4,fixed)[1],ref)

    def test_zero_single_break(self):
        ids,groups,y,flow,n,x,c = small()
        actual,ref,valid = b.behavior(x,n,c)
        self.assertFalse(valid[n<2].any())
        self.assertFalse(valid[n==2,2].any())
        self.assertFalse(actual[~valid].any() or ref[~valid].any())
        x[1,6] = 0
        with self.assertRaisesRegex(ValueError,'Broken'):
            b.behavior(x,n,c)
        c[2] = False
        self.assertFalse(b.behavior(x,n,c)[2][2].any())

    def test_hand_sequence(self):
        x = torch.tensor([[0.,1,0,0,0,4,1],[0,0,1,0,1,-4,0]])
        a,ref,v = b.behavior(x,torch.tensor([2]),torch.tensor([True]))
        self.assertEqual(v.tolist(),[[True,True,False]])
        self.assertEqual(a.tolist(),[[1.,4.,0.]])
        self.assertEqual(ref.tolist(),[[.75,3.,0.]])

    def test_same_length_derangement(self):
        groups = list('aaaabbcd'+'eeef')
        ids = list(map(str,range(len(groups))))
        n = torch.tensor([3]*8+[4]*4)
        idx = b.donors(ids,groups,n,torch.full_like(n,4)).tolist()
        self.assertEqual(sorted(idx[:8]),list(range(8)))
        self.assertTrue(all(groups[i]!=groups[j] for i,j in enumerate(idx[:8])))
        self.assertEqual(idx[8:],[-1]*4)

    def test_no_target_or_label_leak(self):
        ids,groups,y,flow,n,x,c = small()
        rows,plan = b.analyze(ids,groups,y,flow,n,x,c)
        self.assertGreater(len(rows),40)
        self.assertGreater(plan['splits']['B']['matched'],0)
        folds = torch.tensor(list(map(b.fold,groups)))
        swapped = [(k+1)%8 if folds[i]!=3 else k for i,k in enumerate(y)]
        alt,_ = b.analyze(ids,groups,swapped,flow,n,x,c)
        self.assertEqual([r['pred'] for r in rows],[r['pred'] for r in alt])
        a,ref,v = b.behavior(x,n,c)
        got = b.fit_behavior(flow,n,a-ref,v,folds)
        altered = a-ref
        altered[folds>=3] += 9
        changed = b.fit_behavior(flow,n,altered,v,folds)
        for left,right in zip(got[:4],changed[:4]):
            self.assertTrue(torch.equal(left,right))
        self.assertEqual(got[-1],changed[-1])
        clean = g.summarize(rows)
        self.assertEqual(clean,g.summarize(json.loads(g.dump(rows))))
        self.assertEqual(clean['held_rows'],int((folds==4).sum()))
        bad = deepcopy(rows)
        r = next(r for r in bad if r['donor'])
        r['donor'] = r['sample_id']
        with self.assertRaisesRegex(ValueError,'wrong-context'):
            g.summarize(bad)

    def test_graph_and_path(self):
        result = paths.probe(OperatorClassifier('GAT').eval().requires_grad_(False))
        self.assertEqual(result['contain_zero_grad_params'],4544)
        self.assertEqual(result['contain_only'],[0.]*4)
        rng = torch.Generator().manual_seed(42)
        batch = Batch.from_data_list([paths.chain(i,rng) for i in (1,2,4)])
        src,dst,meta,n,_ = g.inp.chronological_edges(batch)
        m = torch.cat((torch.from_numpy(meta),torch.tensor([[0.],[1.],[1.],[0.]])),1)
        f,complete = g.batch_inputs(batch,torch.as_tensor(n),m)
        self.assertTrue(complete.all() and f.shape==(3,82))
        counts = g.relation_support(batch)
        self.assertEqual(counts['/'.join(g.FLOW_TO_PACKET)].tolist(),[0,7,0])
        self.assertEqual(counts['/'.join(g.PACKET_TO_PACKET)].tolist(),[1,4,2])
        self.assertEqual(counts['/'.join(g.PACKET_TO_FLOW)].tolist(),[0,1,2])
        bad = batch.clone()
        bad[g.FLOW_TO_PACKET].edge_index[0,0] = 2
        with self.assertRaisesRegex(ValueError,'Cross-graph'):
            g.relation_support(bad)
        m[0,4] += 1
        with self.assertRaisesRegex(ValueError,'metadata'):
            g.batch_inputs(batch,torch.as_tensor(n),m)

    def test_readback(self):
        ids,groups,y,flow,n,x,c = small()
        rows = list(zip(ids,groups,y))
        class Mock:
            reads = len(rows)
        with patch.object(g,'read_train',return_value=(rows,n,x)), \
                patch.object(g.inp,'TrainingGraphs',return_value=Mock()), \
                patch.object(g,'original',return_value=(flow,c,{})):
            data = g.compute(Path('.'),'synthetic')
            self.assertEqual(data,g.compute(Path('.'),'synthetic'))
        class View:
            def data(self,name):
                return data[name]

            def json(self,name):
                return json.loads(data[name])
        with self.assertRaisesRegex(ValueError,'Audit or protocol'):
            publish.verify(View(),data,'synthetic')
        with patch.object(publish,'TRAIN_SIZE',len(rows)):
            count,paired = publish.verify(View(),data,'synthetic')
            self.assertGreater(count,paired)
            self.assertGreater(paired,0)
        tampered = dict(data)
        tampered['report.md'] = b'bad'
        with self.assertRaisesRegex(ValueError,'bytes differ'):
            publish.verify(View(),tampered,'synthetic')


if __name__=='__main__':
    unittest.main()
