"""Offline structural checks with small synthetic heterographs. No model fitting."""
from copy import deepcopy
import gzip
import json
import unittest
from unittest.mock import patch

import torch
from torch_geometric.data import Batch

import conditional_pair_preflight as g
import conditional_pair_inputs as inp
from test_packet_transition_readout import fixture
from xgnid.conditional_pair import Correction, auxiliary, mixed
from xgnid.ordered_transition_readout import attach_continuity
from xgnid.transition_pair_shuffle import PairFusion


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_balanced_disjoint_pairs(self):
        data = [(str(i), gid, 1) for i, gid in enumerate('aaabbbccd')]
        h = [[1, 0, 0, 0]]*8+[[0, 0, 0, 0]]
        pairs = inp.match(data, h)
        inp.validate_pairs(data, h, pairs)
        self.assertEqual(len(pairs), 4)
        self.assertEqual(pairs, inp.match(data, h))
        for bad in [[(0,1)], [(0,3),(0,4)], [(0,8)]]:
            with self.assertRaises(ValueError):
                inp.validate_pairs(data, h, bad)

    def test_forbid_non_train(self):
        data = object.__new__(inp.TrainingGraphs)
        for part in ('val', 'test'):
            with self.assertRaisesRegex(ValueError, 'Only training'):
                data.load(dict(partition=part))

    def test_initialization_and_no_windows(self):
        state = torch.get_rng_state().clone()
        head = Correction()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in head.parameters() if p.requires_grad), 3200)
        args = torch.randn(5, 64), torch.randn(6, 70), torch.tensor([0, 1, 0, 3, 2])
        self.assertEqual(head(*args).abs().max().item(), 0)
        with torch.no_grad():
            head.live.out.weight.add_(.05)
        self.assertEqual(head(*args)[[0,2]].abs().max().item(), 0)
        self.assertGreater(head(*args)[[1,3,4]].abs().max().item(), 0)
        with self.assertRaises(ValueError):
            head(args[0], args[1], args[2]+1)

    def test_additive_and_sign_control(self):
        result = g.checks.synthetic(Correction().live)
        self.assertEqual(result['mixed'], -6.)
        self.assertEqual(max(result['errors'].values()), 0.)
        s = torch.tensor([[3., -2., 6., 1.], [1., 0., 2., 4.]])
        self.assertEqual(mixed(s).tolist(), [0., 3.])
        self.assertGreater(auxiliary('G4', s, torch.tensor([1., -1.])), auxiliary('G3', s))
        self.assertTrue(torch.equal(auxiliary('G4', s, torch.ones(2)), auxiliary('G3', s)))
        with self.assertRaises(ValueError):
            auxiliary('G4', s, torch.tensor([1., 0.]))
        shifted = s + torch.tensor([[3.,3.,0.,0.]])
        self.assertTrue(torch.equal(auxiliary('G3', s), auxiliary('G3', shifted)))
        self.assertFalse(torch.equal(auxiliary('G2', s), auxiliary('G2', shifted)))

    def test_graph_extraction_and_metadata_tamper(self):
        _, samples = fixture()
        batch = Batch.from_data_list(samples)
        src, dst, meta, lengths, _ = inp.chronological_edges(batch)
        x = torch.cat((torch.zeros(len(src), 64), torch.from_numpy(meta)), 1)
        n = torch.as_tensor(lengths)
        f = dict(lengths=n, transitions=attach_continuity(x, src, dst, n))
        wg = torch.randn(64,82), torch.randn(64,1500)

        class Mini:
            reads = 0
            rows = [dict(sample_id=s.sample_id, index=i) for i, s in enumerate(samples)]

            def load(self, r):
                self.reads += 1
                return samples[r['index']]

        flow, packet = inp.extract(Mini(), f, wg)
        torch.testing.assert_close(flow, batch['flow'].x @ wg[0].T)
        torch.testing.assert_close(packet, (batch['packet'].x[dst]-batch['packet'].x[src]) @ wg[1].T)
        f['transitions'][0, 68] += 1
        with self.assertRaisesRegex(ValueError, 'edge drift'):
            inp.extract(Mini(), f, wg)

    def test_heterogeneous_batch_and_pair_gradients(self):
        base, _ = fixture()
        model = PairFusion(base.fusion, 'pair_true', 42).eval().requires_grad_(False)
        rows = [(str(i), str(i), i % 8) for i in range(72)]
        n = torch.tensor([0]*8 + [1]*32 + [2]*32)
        x = torch.randn(int(n.sum()), 71)
        x[:, 64:68] = torch.tensor([1., 0., 0., 0.])
        x[:, 70] = 0
        x[32::2, 70] = 1
        f = dict(lengths=n, offsets=n.cumsum(0)-n, transitions=x, flow=torch.randn(len(n),64),
                 packet=torch.randn(len(n),64), packet_mean=torch.randn(len(n),64))
        hist = [[int(i), 0, 0, 0] for i in n]
        pairs = inp.match(rows, hist)
        ij = torch.tensor(pairs)
        plan = ij, hist, [False]*len(ij)
        clean_flow, clean_packet = torch.randn(len(n),64), torch.randn(len(x),64)
        with patch.object(inp, 'COUNT', [9]*8):
            records, s = g.evaluate(rows, f, model, plan, clean_flow, clean_packet)
            self.assertTrue(s['mechanism_supported'])
            self.assertEqual(s['zero']['opened_empty_exact'], 8)
            self.assertEqual(s['gradient']['plus'], 16)
            self.assertEqual(s['gradient']['results']['G3_additive']['gradient_l2']['flow'], 0.)
            self.assertEqual(s['pairs'], g.reduce_pairs(list(map(json.loads, gzip.decompress(g.pack(records)).splitlines()))))
            self.assertFalse(any(p.grad is not None for p in model.parameters()))
            bad = deepcopy(records)
            bad[0]['sign'] *= -1
            with self.assertRaises(ValueError):
                g.verify_records(bad)
            bad = deepcopy(records)
            bad[0]['left'] = bad[1]['right']
            with self.assertRaises(ValueError):
                g.verify_records(bad)
            # A collapsed Flow view must stop with a report, not pass or start fitting.
            rejected, fail = g.evaluate(rows, f, model, plan, clean_flow*0, clean_packet)
            self.assertFalse(fail['mechanism_supported'])
            self.assertIsNone(fail['gradient'])
            self.assertEqual(fail['pairs']['discarded'], len(rejected))
            self.assertIn('停止', g.report(fail))


if __name__ == '__main__':
    unittest.main()
