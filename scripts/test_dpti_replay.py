"""Synthetic checks for the archive-only Ordered mechanism diagnostic."""
import unittest
import numpy as np
import torch
from dpti_replay import plan, midpoint, verify_frozen, masked, restore_models
from xgnid.transition_pair_shuffle import PairFusion
from xgnid.fusion_dimension import FusionHead


def chain(ds):
    x=np.zeros((len(ds)-1,71),np.float32)
    for k,(d,e) in enumerate(zip(ds,ds[1:])):
        x[k,64+2*d+e]=1
        x[k,[0,68,69]]=k+1
    x[:-1,70]=1
    return x


class TestReplay(unittest.TestCase):
    def test_no_support(self):
        for n in (1,2,3,4,5):
            m,row=plan('short',chain([0]*n))
            self.assertEqual(m['D0'],m['D4'])
            self.assertIsNone(row['swaps']['D4'])
        x=chain([0]*9)
        x[:,:70]=x[0,:70]
        self.assertIsNone(plan('flat',x)[1]['swaps']['D4'])

    def test_break(self):
        x=chain([0]*9)
        x[3,70]=0
        with self.assertRaises(ValueError):
            plan('gap',x)
        x[3,70]=1
        x[3,64:68]=[0,0,0,1]
        with self.assertRaises(ValueError):
            plan('bad',x)

    def test_budget_and_direction(self):
        x=chain([0,0,1,0,0,1,1,1,1,0,1,0,0,1])
        maps,r=plan('flow',x)
        self.assertEqual((maps,r),plan('flow',x))
        d=x[:,64:68].argmax(1)
        for arm,pair in r['swaps'].items():
            i,j=pair
            right=np.asarray(maps[arm])
            self.assertEqual(sorted(right),maps['D0'])
            self.assertEqual(sum(right!=maps['D0']),2)
            if arm!='D1m':
                self.assertEqual(sum(d[:-1]%2!=d[right]//2),2 if arm=='opp' else 0)
            if arm in ('D3','D4','gap2'):
                self.assertFalse(any(right==np.arange(len(right))))
        self.assertEqual(np.diff(r['swaps']['opp']),np.diff(r['swaps']['same']))

    def test_center(self):
        x=torch.tensor(chain([0]*7))
        y=midpoint(x,torch.tensor([6]),[{'swaps':{'D4':(0,4)}}])
        self.assertTrue(torch.equal(y[:,64:69],x[:,64:69]))
        self.assertEqual(y[1:5,0].sum(),0)
        for k in (0,4):
            self.assertTrue(torch.equal(y[k:k+2].sum(0),x[k:k+2,:70].sum(0)))

    @torch.inference_mode()
    def test_unmasked(self):
        model=PairFusion(FusionHead(32,dict.fromkeys(
            ('flow_projection','packet_projection','gate_hidden','gate_output','head_hidden','head_output'),42)),
            'pair_true',42).eval()
        model.readout.output.weight.fill_(.01)
        x=torch.tensor(chain([1]*7))
        f,p,q=torch.randn(3,2,64)
        n=torch.tensor([0,6])
        right=torch.tensor([5,2,3,4,1])
        delta=model.readout(q,x,n,context_right=right)[0]
        self.assertTrue(torch.equal(model.fusion(f,p+delta)[0],masked(model,f,p,q,x,n,right,None)))


if __name__=='__main__':
    unittest.main()
