"""Offline synthetic checks. No XG-NID samples or weights."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
import dpti_screen as s
import launch_dpti_screen as launcher


class Toy:
    def fusion(self,flow,packet):
        return (torch.log_softmax((flow+packet)[:,:8],dim=1),None)


def data(n):
    mask=torch.arange(n)%2==0
    return dict(flow=torch.randn(n,64),base=torch.randn(n,64),y=torch.arange(n)%8,
                ids=list(range(n)),pair=[(0,3) if m else None for m in mask],eligible=mask,
                **{a:torch.randn(n,16)*mask[:,None] for a in s.ARMS})


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model=Toy()
        self.val=data(32)
        self.heads={a:s.projection() for a in s.ARMS}

    def test_orders(self):
        hashes=[]
        for o in s.orders(107621):
            self.assertEqual(len(o.split(512)),211)
            self.assertEqual(len(o.split(512)[-1]),101)
            self.assertTrue(torch.equal(o.sort().values,torch.arange(107621)))
            hashes.append(s.sha(o.numpy().tobytes()))
        self.assertEqual(len(set(hashes)),30)
        self.assertEqual(hashes,[s.sha(o.numpy().tobytes()) for o in s.orders(107621)])

    def test_bypass_and_probe(self):
        grads=s.probe(self.model,self.val,torch.arange(32))
        self.assertTrue(all(t['gradient']>0 for t in grads.values()))
        with self.assertRaises(ValueError):
            s.probe(self.model,self.val,torch.arange(1,32,2))

    def test_paired_counts(self):
        counts=s.compare(torch.tensor([1,2,1,0,1]),torch.tensor([1,3,2,0,1]),
                         torch.tensor([2,2,3,0,0]),torch.tensor([1,1,1,1,0]).bool())
        self.assertEqual(counts,dict(n=4,repairs=1,regressions=1,wrong_switch=1,net=0))

    def test_equal_scores_and_audit(self):
        v=s.score(self.model,self.val,self.heads)
        w={a:p.state_dict() for a,p in self.heads.items()}
        orders=[None]+[s.sha(o.numpy().tobytes()) for o in s.orders(107621)]
        history=[dict(epoch=i,updates=i*211,validation=v,order=h) for i,h in enumerate(orders)]
        state=dict(weights=[w]*31,history=history,binding='fixture',optim={})
        for a,p in self.heads.items():
            opt=s.optimizer(p)
            p.weight.grad=torch.zeros_like(p.weight)
            opt.step()
            opt.state[p.weight]['step'].fill_(6330)
            state['optim'][a]=opt.state_dict()
        files=s.results(self.model,self.val,history,state['weights'])
        self.assertEqual(set(json.loads(files['summary.json'])['best'].values()),{0})
        self.assertFalse(json.loads(files['summary.json'])['recommend_review'])

        class View:
            def json(self,n): return history
            def tensor(self,n): return state
            def data(self,n): return files[n]

        with redirect_stdout(io.StringIO()):
            launcher.verify_result(View(),self.model,self.val,'fixture')
            files['selected.jsonl.gz']=b'corrupt'
            with self.assertRaisesRegex(ValueError,'Selected result'):
                launcher.verify_result(View(),self.model,self.val,'fixture')
            history[3]['order']='wrong'
            with self.assertRaisesRegex(ValueError,'Epoch sequence'):
                launcher.verify_result(View(),self.model,self.val,'fixture')

    def test_resume(self):
        # Two short synthetic epochs with 211 steps apiece, indexed into a 32-row fixture.
        orders=[torch.randint(32,(107621,)) for _ in range(2)]
        def run(folder,seq,binding='fixture'):
            with patch.object(s,'orders',return_value=seq),redirect_stdout(io.StringIO()):
                return s.run_epochs(self.model,self.val,self.val,folder,binding)
        with TemporaryDirectory(dir='tmp') as f:
            root=Path(f)
            orig=root/'orig'
            orig.mkdir()
            expected,params=run(orig,orders)
            run(root,orders[:1])
            with self.assertRaisesRegex(ValueError,'Resume binding'):
                run(root,orders,'unrelated')
            actual,saved=run(root,orders)
            self.assertEqual(expected,actual)
            for a in s.ARMS:
                self.assertTrue(torch.equal(params[-1][a]['weight'],saved[-1][a]['weight']))

    def test_stopped_publication(self):
        with TemporaryDirectory(dir='tmp') as folder:
            root=Path(folder)
            out=root/'outputs'/s.OUT
            class LocalView:
                def data(self,name):
                    return (out/name).read_bytes()
            def stop(repo,directory):
                self.assertEqual(out,directory)
                s.save(directory/'recovery.pt',b'intact')
                (directory/'recovery.pt.partial').write_bytes(b'torn')
                raise KeyboardInterrupt
            with patch.object(launcher,'lfs_environment',return_value=dict(launcher.os.environ)), \
                 patch.object(launcher.subprocess,'check_output',return_value='fixture'), \
                 patch.object(launcher.signal,'signal'),patch.object(launcher,'train',side_effect=stop), \
                 patch.object(launcher,'publish_snapshot',return_value='fixture') as pub, \
                 patch.object(s,'snapshot',return_value=LocalView()),redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):
                    launcher.run(root,'fixture')
                self.assertEqual(pub.call_args.args[5],'stopped')
                self.assertEqual(pub.call_args.kwargs['output_name'],s.OUT)
                self.assertEqual((out/'recovery.pt').read_bytes(),b'intact')
                self.assertFalse((out/'recovery.pt.partial').exists())
                self.assertEqual(json.loads((out/'status.json').read_bytes())['status'],'stopped')
                self.assertFalse((out/'publication/github_audit.json').exists())


if __name__=='__main__':
    unittest.main()
