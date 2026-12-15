"""Small CPU controls, independent of archived samples."""
import unittest
import numpy as np
import torch

from ordered_flow_context import reconstruct, packet_delta, mapping, close
from ordered_flow_context_stats import group, contrast, ARMS
from xgnid.flow_query_pooling import QueryPacketPool


class FrozenReplayTests(unittest.TestCase):
    def test_chain_full_mean(self):
        generator = torch.Generator().manual_seed(91)
        for n in (1, 2, 3, 20):
            x = torch.randn(n, 64, generator=generator)
            torch.testing.assert_close(reconstruct(x.mean(0), x.diff(dim=0)), x,
                                       atol=2e-6, rtol=2e-6)

    def test_query_and_projection(self):
        g = torch.Generator().manual_seed(17)
        pool = QueryPacketPool('flow')
        with torch.no_grad():
            pool.query.weight.copy_(torch.randn(8,64,generator=g))
        layer = torch.nn.Linear(128,64)
        with torch.no_grad():
            layer.weight.copy_(torch.randn(64,128,generator=g) / 10)
            layer.bias.fill_(1.5)
        x = torch.randn(9,64,generator=g)
        flow = torch.randn(3,64,generator=g)
        ids = torch.tensor([0,1,1,1,1,2,2,2,2])
        h1 = torch.randn(3,64,generator=g)
        native, _ = pool(flow, x, ids, 3)
        base = layer(torch.cat((h1, native), dim=1))
        reconstructed = torch.cat([reconstruct(x[ids==k].mean(0), x[ids==k].diff(dim=0))
                                   for k in range(3)])
        q, _ = pool(flow, reconstructed, ids, 3)
        other, _ = pool(flow.flip(0), reconstructed, ids, 3)
        actual = packet_delta(layer, base, q, other)
        direct = layer(torch.cat((h1, pool(flow.flip(0), x, ids, 3)[0]),dim=1))
        torch.testing.assert_close(actual, direct, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(base[:2], actual[:2]))
        self.assertGreater(float((base[2] - actual[2]).abs().max()), .001)

    def test_donors(self):
        ids = list('abcdefgh')
        size = [1,1,8,8,8,8,8,2]
        support = [False,False,True,False,True,False,True,False]
        donors = mapping(ids, size, support)
        self.assertEqual(sorted(donors), list(range(8)))
        for i,j in enumerate(donors):
            self.assertEqual((size[i],support[i]), (size[j],support[j]))
            self.assertEqual(i == j, i == 7)
        reverse = mapping(ids[::-1], size[::-1], support[::-1])
        self.assertEqual(donors, [7-j for j in reverse[::-1]])
        with self.assertRaises(ValueError):
            mapping(['a','a'],[1,1],[True,True])

    def test_contrast_sign(self):
        z = dict(E0=7, E2=2, E3=4, E4=0)
        self.assertEqual(contrast(z, 'E2', 'E4'),1)
        z['E0'] -= 1
        self.assertEqual(contrast(z, 'E2', 'E4'),0)

    def test_fixed_rival(self):
        scores = {k:[3,2,0]+[-8]*5 for k in ARMS}
        scores['E2'] = [1,2,5]+[-8]*5
        row = dict(label=0,logp=scores,pred={k:int(np.argmax(v)) for k,v in scores.items()},
                   same_flow_vector=False,attention_l1=.3,uniform_l1=.5,query_shift_l2=.1,
                   packet_shift_l2=.01,transition_shift_l2=.1)
        g = group([row])
        self.assertEqual(g['comparisons']['E0-E2']['repairs'],1)
        self.assertEqual(g['joint']['misaligned']['true_vs_fixed_rival']['mean'],2.)
        self.assertEqual(g['joint']['misaligned']['net_correct_contrast'],1)

    def test_bad_reconstruction_rejected(self):
        with self.assertRaises(ValueError):
            close({}, 'corrupt', torch.zeros(2), torch.ones(2))


if __name__ == '__main__':
    unittest.main()
