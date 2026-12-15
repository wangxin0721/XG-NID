"""Synthetic only. No network, graph corpus, or experimental updates."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import conditional_pair_screen as s
import launch_conditional_pair_screen as launcher
from test_packet_transition_readout import fixture
from xgnid.transition_pair_shuffle import PairFusion


def example():
    base, _ = fixture()
    model = PairFusion(base.fusion, 'pair_true', 42).eval().requires_grad_(False)
    n = torch.tensor([0]*8+[1]*256+[2]*256)
    d = dict(lengths=n, offsets=n.cumsum(0)-n, clean_flow=torch.randn(len(n),64),
             clean_x=torch.randn(int(n.sum()),70), flow=torch.randn(len(n),64),
             base=torch.randn(len(n),64), ids=list(map(str,range(len(n)))),
             y=torch.arange(len(n))%8, q=torch.randn(8,64)/8,
             pairs=torch.arange(8,len(n)).reshape(2,2,128).transpose(1,2).reshape(-1,2),
             signs=torch.tensor([1,-1]*128))
    return model, d


class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_train_only_normalization(self):
        x = torch.tensor([[0.,3.],[2.,3.]])
        _, stats = s.sources.inp.standardize(x)
        y = torch.tensor([[2.,6.],[20.,3.]])
        z = s.sources.transform(x,y,stats)
        torch.testing.assert_close(z,torch.tensor([[1.,3.],[8.,0.]]))
        with self.assertRaises(ValueError):
            s.sources.transform(y,y,stats)
        vg = object.__new__(s.sources.ValidationGraphs)
        for split in ('train','test'):
            with self.assertRaises(ValueError):
                vg.load(dict(partition=split))

    def test_schedule(self):
        first = next(s.schedule(107621,42923))
        for epoch, data, pairs, digest in s.schedule(107621,42923):
            self.assertEqual(len(data.unique()),107621)
            self.assertEqual(len(pairs.unique()),42923)
            self.assertEqual(len(data.split(512)),211)
            self.assertEqual(set(map(len,torch.tensor_split(pairs,211))),{203,204})
            self.assertEqual(digest == first[-1], epoch==1)
        self.assertEqual(epoch*211,6330)

    def test_direction(self):
        model, d = example()
        p = s.Correction()
        ix = torch.arange(len(d['pairs']))
        l3, gap = s.pair_loss(d,'G3',p,ix)
        l4, same = s.pair_loss(d,'G4',p,ix)
        self.assertTrue(torch.equal(gap,same))
        self.assertNotEqual(l3.item(), l4.item())
        d['signs'].fill_(1)
        self.assertTrue(torch.equal(l3,s.pair_loss(d,'G4',p,ix)[0]))
        d['y'][8] = 1
        with self.assertRaises(ValueError):
            s.pair_loss(d,'G3',p,ix)
        z = s.predict(model,d,None)
        self.assertTrue(torch.equal(z,s.predict(model,d,p,False)))

    def test_decision(self):
        delta = {'G3-'+arm: .0001 for arm in ('G0','G1','G2','G4')}
        self.assertTrue(all(s.decision(delta,dict(x=-.2)).values()))
        self.assertFalse(all(s.decision(delta,dict(x=-.201)).values()))
        for k in delta:
            self.assertFalse(all(s.decision({**delta,k:0.},dict(x=0.)).values()))

    def test_interrupted_snapshot(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as t:
            root = Path(t)
            out = root/'outputs'/s.OUT

            class Local:
                def data(self, name):
                    return (out/name).read_bytes()

            def stopped(repo, folder):
                s.save(folder/'recovery.pt', b'last complete')
                (folder/'recovery.pt.partial').write_bytes(b'broken')
                raise InterruptedError()

            with patch.object(launcher,'lfs_environment',return_value=launcher.os.environ.copy()), \
                    patch.object(launcher.signal,'signal'), \
                    patch.object(launcher.subprocess,'check_output',return_value='local'), \
                    patch.object(launcher,'train',side_effect=stopped), \
                    patch.object(launcher,'publish_snapshot',return_value='stopped-commit') as push, \
                    patch.object(s,'snapshot',return_value=Local()) as fetch:
                with self.assertRaises(InterruptedError):
                    launcher.run(root,'fake')
            self.assertEqual(push.call_args.args[-1],'stopped')
            self.assertEqual(push.call_args.kwargs['output_name'],s.OUT)
            self.assertEqual(fetch.call_args.args[2],'stopped-commit')
            self.assertFalse((out/'recovery.pt.partial').exists())
            self.assertEqual((out/'recovery.pt').read_bytes(),b'last complete')
            self.assertEqual(json.loads((out/'status.json').read_bytes())['status'],'stopped')
            self.assertFalse((out/'publication/github_audit.json').exists())

    @patch.object(s,'EPOCHS',2)
    def test_resume_and_readback(self):
        model, d = example()
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as t:
            out = Path(t)
            hist, weights = s.run_epochs(model,d,d,out,'lock')
            expected = s.results(model,d,hist,weights)
            self.assertEqual(len(gzip.decompress(expected['selected.jsonl.gz']).splitlines()),520)
            self.assertEqual(hist[-1]['updates'],4)
            self.assertEqual(hist[0]['validation']['G3'],s.measure(d['y'],s.predict(model,d,None)))
            self.assertFalse(any(p.grad is not None for p in model.parameters()))
            for arm in s.ARMS:
                for layer in ('live.flow.weight','live.packet.weight','live.out.weight'):
                    self.assertFalse(torch.equal(weights[0][arm][layer], weights[-1][arm][layer]))
            resume = out/'interrupted'
            resume.mkdir()
            with patch.object(s,'EPOCHS',1):
                s.run_epochs(model,d,d,resume,'lock')
            with self.assertRaises(ValueError):
                s.run_epochs(model,d,d,resume,'stale')
            got, values = s.run_epochs(model,d,d,resume,'lock')
            self.assertEqual(hist,got)
            self.assertEqual(s.results(model,d,got,values),expected)
            self.assertEqual(s.run_epochs(model,d,d,resume,'lock')[0],hist)

            class View:
                def data(self,n):
                    return expected[n]

                def tensor(self,n):
                    return torch.load(resume/n,map_location='cpu',weights_only=True)

                def json(self,n):
                    return json.loads((resume/n).read_bytes())

            launcher.verify_result(View(),model,d,'lock',size=520,pairs=256)
            expected['summary.json'] = b'corrupt'
            with self.assertRaisesRegex(ValueError,'Selected result mismatch'):
                launcher.verify_result(View(),model,d,'lock',size=520,pairs=256)


if __name__ == '__main__':
    unittest.main()
