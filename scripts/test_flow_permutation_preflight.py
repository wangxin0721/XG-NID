"""Synthetic controls, prior alignment and upload/restart tests. No external services."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_flow_edge_deviation import Fixture, MemoryView
from xgnid import flow_permutation as k
import flow_permutation_preflight as run
import flow_permutation_stats as stats
import launch_flow_permutation_preflight as launch
from launch_flow_permutation_preflight import driver


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        f = cls.f = Fixture()
        prev = run.prev
        older = prev.stage3.diagnose(f.flow,f.n,f.meta,f.complete,f.inputs,f.prior,
                                     f.plan['single_columns'],f.diagnose()[0],[])[0]
        cls.archived = prev.diagnose(f.flow,f.n,f.meta,f.complete,f.inputs,f.prior,older)[0]
        with patch.object(run.flow_mean_stats,'DRAWS',10):
            cls.summary4 = dict(splits=f.plan['splits'],held=run.flow_mean_stats.summarize(cls.archived))
        cls.local,cls.peaks,_,cls.structure = k.construct(f.n,f.meta,f.complete,f.inputs)
        with patch.object(run,'check_recon'):
            cls.rows,cls.technical,cls.coverage = run.diagnose(
                f.flow,f.n,f.n+1,f.meta,f.complete,f.inputs,f.prior,cls.archived)

    def test_permutation_including_ties_and_fixed_first(self):
        for v,fixed in (([0.,1.,0.,1.],True),([0.,1.,4.,3.],True),([1.,2.,4.],False)):
            t = torch.tensor([v],dtype=torch.double)
            actual,ref = k.edge.local_reference(t,fixed)
            orders = [([0] if fixed else []) + list(x)
                      for x in itertools.permutations(range(int(fixed),len(v)))]
            brute = t[:,orders].diff(dim=-1).abs().mean(1)
            torch.testing.assert_close(ref,brute,atol=1e-12,rtol=0)
            torch.testing.assert_close(actual,t.diff(dim=1).abs())

    def test_transform_oracles(self):
        code = torch.tensor([[1,3,2]])
        a = torch.tensor([[[1.,2.,0.],[0.,0.,4.],[1.,3.,2.]]],dtype=torch.double)
        ref = torch.tensor([[[.8,2.,0.],[.5,3.,4.],[.5,3.,4.]]],dtype=a.dtype)
        pos, donor = a*.5,ref*.2
        f = k.summarize_block(code,a,ref,pos,donor,{})[0]
        for c in range(3):
            t,b,p,z = [u[0,int(c==2):,c] for u in (a,ref,pos,donor)]
            signed = [t,t-b,t,t-t.mean(),t-p,t,t-z,t-b.mean(),t-b,t-b,t-b]
            magnitude = [v.abs() for v in signed]
            magnitude[2] = magnitude[8] = torch.zeros_like(t)
            magnitude[5],magnitude[9],magnitude[10] = t*t,magnitude[3],magnitude[6]
            basis = k.geometry(code)[0,int(c==2):,c,1:]
            for i,(r,m) in enumerate(zip(signed,magnitude)):
                start = 3+10*c
                torch.testing.assert_close(f[i,c],m.mean())
                torch.testing.assert_close(f[i,start:start+5],(r[:,None]*basis).mean(0))
                torch.testing.assert_close(f[i,start+5:start+10],(m[:,None]*basis).mean(0))

    def test_duplicate_compensation_and_invariant_paths(self):
        l = self.local
        for mode in k.j.WIDTH:
            self.assertLess(self.technical['diagnostics'][mode]['compact_score_error'],1e-9)
        for i in (2,3,5,7):
            self.assertTrue(torch.equal(l[:,0,k.j.SIGNED],l[:,i,k.j.SIGNED]))
        for i in (8,9,10):
            self.assertTrue(torch.equal(l[:,1,k.j.SIGNED],l[:,i,k.j.SIGNED]))
        for i in (2,8):
            self.assertFalse(l[:,i,[0,1,2]+k.MAG].any())
        for i,j in ((3,9),(6,10)):
            self.assertTrue(torch.equal(l[:,i,[0,1,2]+k.MAG],l[:,j,[0,1,2]+k.MAG]))
        self.assertGreater((l[:,1]-l[:,6]).abs().max().item(),1e-4)
        self.assertEqual(self.structure['max_abs_error']['one_window'],0.)

    def test_position_center_only_uses_A_and_donor_uses_no_labels(self):
        f = self.f
        n = f.n
        folds,mapping = f.inputs[3:5]
        which = int(torch.where((folds==4)&(n==3))[0][0])
        meta = f.meta.clone()
        meta[int(n[:which].sum()),5] += 3.75
        inputs = (*f.inputs[:6],*k.b.behavior(meta,n,f.complete))
        after = k.construct(n,meta,f.complete,inputs)[0]
        selected = torch.where(mapping>=0)[0]
        affected = selected==which
        partner = mapping[selected]==which
        self.assertTrue(torch.equal(self.local[~affected,4],after[~affected,4]))
        self.assertTrue(torch.equal(self.local[~affected,1],after[~affected,1]))
        self.assertTrue(torch.equal(self.local[~(affected|partner)],after[~(affected|partner)]))
        self.assertFalse(torch.equal(self.local[partner,6],after[partner,6]))

    def test_refuse_broken_chain_invalid_timing_and_self_donor(self):
        f = self.f
        bad = f.meta.clone()
        ix = int(torch.where(f.n>=2)[0][0])
        bad[int(f.n[:ix].sum()),6]=0
        with self.assertRaisesRegex(ValueError,'Broken'):
            k.construct(f.n,bad,f.complete,f.inputs)
        donor = f.inputs[4].clone()
        i = int(torch.where(donor>=0)[0][0])
        donor[i]=i
        with self.assertRaisesRegex(ValueError,'donor'):
            k.construct(f.n,f.meta,f.complete,(*f.inputs[:4],donor,*f.inputs[5:]))
        with self.assertRaisesRegex(ValueError,'mask'):
            k.summarize_block(torch.zeros(1,2,dtype=torch.long),*[torch.ones(1,2,3)]*4,{})

    def test_no_short_or_missing_channel_scores(self):
        for r in self.rows:
            if r['windows']<2:
                self.assertIsNone(r['pred'])
                self.assertIsNone(r['gap'])
                self.assertEqual(r['peak'],[None,None,None])
            if r['windows']==2:
                self.assertIsNone(r['peak'][2])
        self.assertEqual(stats.validate(self.rows),self.coverage['C'])
        bad = deepcopy(self.rows)
        next(r for r in bad if r['windows']==1)['pred']={}
        with self.assertRaisesRegex(ValueError,'Unpaired'):
            stats.validate(bad)
        bad = deepcopy(self.rows)
        next(r for r in bad if r['windows']==2)['peak'][2]=0.
        with self.assertRaisesRegex(ValueError,'masked peak'):
            stats.validate(bad)

    def test_recon_denominators_are_not_imputed(self):
        y = [3]*6
        counts = stats.coverage(y,[0,1,2,3,1,2],[1,2,3,4,3,3],
                                [True,True,True,True,False,True],
                                [False,False,True,True,False,False],[[0.]*3]*6)['Recon']
        self.assertEqual([counts[v] for v in ('zero','one','two','at_least_three','incomplete',
                                             'eligible','timing','matched','unpaired')],[1,1,2,1,1,3,1,2,1])
        self.assertAlmostEqual(counts['matched_rate'],2/6)
        with self.assertRaisesRegex(ValueError,'denominator'):
            run.check_recon({'Recon':counts})
        with self.assertRaisesRegex(ValueError,'packets'):
            stats.coverage([3],[1],[1],[True],[False],[[0.]*3])

    def test_held_labels_cannot_affect_probes_and_anchors_stop_drift(self):
        f = self.f
        a,b = deepcopy(f.prior),deepcopy(self.archived)
        for x in a+b:
            x['label'] = (x['label']+1)%8
        labels = [(y+1)%8 if part==4 else y for y,part in zip(f.inputs[2],f.inputs[3])]
        inputs = (*f.inputs[:2],labels,*f.inputs[3:])
        with patch.object(run,'check_recon'):
            after = run.diagnose(f.flow,f.n,f.n+1,f.meta,f.complete,inputs,a,b)[0]
            self.assertTrue(all(u['pred']==v['pred'] and u['label']!=v['label'] for u,v in zip(self.rows,after)))
            value = next(r for r in b if r['pred'])['pred']['given_mu']
            value['J1'] = (value['J1']+1)%8
            with self.assertRaisesRegex(ValueError,'replay drift'):
                run.diagnose(f.flow,f.n,f.n+1,f.meta,f.complete,inputs,a,b)

    def test_equal_inputs_replay_and_all_controls_gate(self):
        rows = deepcopy(self.rows)
        for row in rows:
            if row['pred'] is None:
                continue
            label = row['label']
            for mode,p in row['pred'].items():
                p.update({key:(label+1)%8 for key in p})
                p['K1'] = label
                for arm in k.SWAPS:
                    p['fixed.'+arm] = label
                if mode=='no_mu':
                    p['K3']=label
        with patch.object(stats,'DRAWS',10):
            summary = stats.summarize(rows)
        self.assertEqual(summary['decision']['no_mu']['not_ahead_of'],['K3'])
        self.assertTrue(summary['decision']['given_mu']['above_all_controls'])
        self.assertFalse(summary['decision']['consistent_over_controls'])
        r = next(r for r in rows if r['pred'])
        r['gap']['K3']=0.
        r['pred']['given_mu']['fixed.K3']=(r['label']+1)%8
        with self.assertRaisesRegex(ValueError,'Identical input'):
            stats.validate(rows)

    @contextmanager
    def experiment(self):
        f = self.f
        class Graphs:
            reads = len(f.rows)
            packets = (f.n+1).tolist()
        rec = self.coverage['C']['Recon']
        counts = tuple(rec[k] for k in ('total','zero','one','two','at_least_three','matched','unpaired'))
        with f.mocked(),ExitStack() as stack:
            for obj,name,value in ((run,'CountedGraphs',lambda *args:Graphs()),
                                   (run,'RECON_COUNTS',counts),
                                   (launch,'FIT',f.plan['splits']['B']['matched']),
                                   (launch,'SIZES',[f.plan['splits'][z]['n'] for z in 'ABC']),
                                   (launch,'ANCHORS',launch.anchors(self.rows)),(stats,'DRAWS',20)):
                stack.enter_context(patch.object(obj,name,value))
            stack.enter_context(patch.object(run,'prior_run',return_value=(f.audit,self.summary4,self.archived)))
            yield

    def test_full_recount_and_tampering(self):
        with self.experiment():
            files = run.compute(Path('.'),'test')
            self.assertEqual(files,run.compute(Path('.'),'test'))
            launch.verify(MemoryView(files),files,'test')
            wrong = dict(files)
            wrong['summary.json']+=b' '
            with self.assertRaisesRegex(ValueError,'bytes differ'):
                launch.verify(MemoryView(wrong),files,'test')
            with self.assertRaisesRegex(ValueError,'hash'):
                launch.verify(MemoryView(wrong),wrong,'test')
            with patch.object(launch,'ANCHORS',{}):
                with self.assertRaisesRegex(ValueError,'binding'):
                    launch.verify(MemoryView(files),files,'test')

    def test_both_snapshots_restart_and_interruption(self):
        with self.experiment(),tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp,ExitStack() as stack:
            repo = Path(tmp)
            (repo/'tmp').mkdir()
            payload = run.compute(repo,'test')
            snapshots = {}
            def publish(code,working,logs,env,remote,stage,*,output_name):
                snapshots[stage] = MemoryView({p.relative_to(logs.parent).as_posix():p.read_bytes()
                                              for p in logs.parent.rglob('*') if p.is_file()})
                return stage
            def replay(cmd,**kw):
                self.assertEqual(Path(cmd[3]),Path(run.__file__).resolve())
                dest = Path(cmd[-1])
                dest.mkdir()
                for name,data in payload.items():
                    (dest/name).write_bytes(data)
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(driver,'lfs_environment',return_value=os.environ.copy()))
            stack.enter_context(patch.object(driver,'publish_snapshot',side_effect=publish))
            stack.enter_context(patch.object(driver.subprocess,'check_output',return_value='local'))
            stack.enter_context(patch.object(driver.subprocess,'run',side_effect=replay))
            stack.enter_context(patch.object(run,'snapshot',side_effect=lambda r,o,h,d,n:snapshots[h]))
            stack.enter_context(patch('builtins.print'))
            job = stack.enter_context(patch.object(run,'compute',return_value=dict(payload)))
            driver.execute(repo,'test',run,launch.verify)
            self.assertTrue(snapshots['receipt'].json(run.RECEIPT)['passed'])
            driver.execute(repo,'test',run,launch.verify)
            self.assertEqual(job.call_count,1)
            job.side_effect = InterruptedError('test termination')
            with self.assertRaises(InterruptedError):
                driver.execute(repo,'stop',run,launch.verify)
            self.assertFalse(snapshots['failed'].json('failure.json')['passed'])
            self.assertEqual(json.loads((repo/'outputs'/run.OUT/run.RECEIPT).read_bytes())['source_commit'],'test')


if __name__=='__main__':
    unittest.main()
