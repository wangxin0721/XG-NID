"""Synthetic-only checks with local mocks for both GitHub transfers and clean replay."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_flow_edge_deviation import Fixture, MemoryView
from xgnid import flow_mean as j
import flow_edge_message_stats as old_stats
import flow_mean_preflight as run
import flow_mean_stats as stats
import launch_flow_mean_preflight as launch
from launch_flow_mean_preflight import driver


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        f = Fixture()
        cls.f = f
        cls.old = run.stage3.diagnose(f.flow,f.n,f.meta,f.complete,f.inputs,f.prior,
                                      f.plan['single_columns'],f.diagnose()[0],[])[0]
        with patch.object(old_stats,'DRAWS',10):
            cls.anchor = old_stats.summarize(cls.old)['subsets']['all']['metrics']['local.template']
        cls.cohort,cls.technical = run.diagnose(f.flow,f.n,f.meta,f.complete,f.inputs,f.prior,cls.old)
        cls.mu,cls.length = j.behavior.fit_behavior(f.flow,f.n,f.target(),f.inputs[-1],f.inputs[3])[:2]

    def construct(self,mu=None,donor=None):
        f = self.f
        return j.construct(f.n,f.meta,f.complete,f.inputs[3],f.inputs[4] if donor is None else donor,
                           self.mu if mu is None else mu,self.length,f.inputs[-1])

    def test_all_five_equations(self):
        a = torch.tensor([[2.,3.,4.]],dtype=torch.double)
        b = torch.tensor([[1.,1.,1.]],dtype=torch.double)
        m = torch.tensor([[.1,.1,-.2]],dtype=torch.double)
        base = torch.tensor([[1.,1.5,2.]],dtype=torch.double)
        result = j.residuals(a,b,m,base,{})
        for k,expected in enumerate((a,a-b,a-b-1-m,a-b-1.5-m,a-b-2-m,a-b-m)):
            torch.testing.assert_close(result[:,:,k],expected)

    def test_no_mu_and_given_mu_width_and_isolation(self):
        f = self.f
        n = f.n
        u = f.inputs
        inputs = j.public_inputs(f.flow,n,u[-1],u[-2],f.target(),self.mu)
        changed = j.public_inputs(f.flow,n,u[-1],u[-2],f.target(),self.mu+99)
        self.assertEqual(inputs['no_mu'].shape[1],111)
        self.assertEqual(inputs['given_mu'].shape[1],114)
        self.assertTrue(torch.equal(inputs['no_mu'],changed['no_mu']))
        self.assertTrue(torch.equal(inputs['given_mu'][:,-6:-3],self.mu))
        self.assertTrue(torch.equal(inputs['given_mu'][:,-3:],f.target()))
        self.assertFalse(torch.equal(inputs['given_mu'],changed['given_mu']))

    def test_single_flow_perturbation_cannot_touch_other_arms(self):
        f = self.f
        mapping = f.inputs[4]
        index = torch.where(mapping>=0)[0]
        i = int(index[0])
        altered = self.mu.clone()
        altered[i,0] += 100.
        a,_,_,_ = self.construct()
        b,_,_,_ = self.construct(altered)
        diff = (a!=b).any(2)
        self.assertFalse(diff[:,:3].any())
        self.assertTrue(torch.equal(diff[:,3],mapping[index]==i))
        self.assertTrue(torch.equal(diff[:,4],index==i))
        self.assertTrue(torch.equal(a[:,2:,j.SIGNED],b[:,2:,j.SIGNED]))

    def test_constant_offset_cancellation_and_mask(self):
        f = self.f
        x,_,gaps,checks = self.construct(self.length)
        self.assertTrue(torch.equal(x[:,2],x[:,4]))
        self.assertFalse(gaps[:,0].any())
        self.assertLess(max(checks['max_abs_error'].values()),1e-9)
        n = f.n[f.inputs[4]>=0]
        self.assertFalse(x[n==2][:,:,[2]+list(range(23,33))].any())
        bad = torch.zeros(1,3,6,3,dtype=torch.double)
        bad[0,0,1,2] = 1
        with self.assertRaisesRegex(ValueError,'Masked'):
            j.summarize_block(torch.zeros((1,3),dtype=torch.long),bad,{})

    def test_donor_self_or_cross_partition_rejected(self):
        f = self.f
        donor = f.inputs[4].clone()
        rows = torch.where(donor>=0)[0]
        bad = donor.clone()
        bad[rows[0]] = rows[0]
        with self.assertRaisesRegex(ValueError,'donors'):
            self.construct(donor=bad)
        pair = [int(torch.where((f.inputs[3]==k)&(f.n==3)&(donor>=0))[0][0]) for k in (3,4)]
        donor[pair] = donor[pair[::-1]]
        with self.assertRaisesRegex(ValueError,'donors'):
            self.construct(donor=donor)

    def test_held_labels_cannot_change_predictions(self):
        f = self.f
        a,z = deepcopy(f.prior),deepcopy(self.old)
        for r in a+z:
            r['label'] = (r['label']+1)%8
        labels = [(y+1)%8 if part==4 else y for y,part in zip(f.inputs[2],f.inputs[3])]
        inputs = (*f.inputs[:2],labels,*f.inputs[3:])
        rows,_ = run.diagnose(f.flow,f.n,f.meta,f.complete,inputs,a,z)
        self.assertTrue(all(before['pred']==after['pred'] and before['label']!=after['label']
                            for before,after in zip(self.cohort,rows)))

    def test_c_features_do_not_fit_scaler_and_fixed_weights(self):
        rng = torch.Generator().manual_seed(12)
        fit = torch.arange(120)<80
        public = {m:torch.randn(120,v-33,generator=rng,dtype=torch.double) for m,v in j.WIDTH.items()}
        features = torch.randn(120,5,33,generator=rng,dtype=torch.double)
        features[~fit,2] = features[~fit,4]
        labels = torch.arange(80)%8
        p = j.probes(public,features,fit,~fit,labels)
        features[fit,2] += 90
        features[-1,3] -= 123
        q = j.probes(public,features,fit,~fit,labels)
        for mode in j.WIDTH:
            self.assertTrue(torch.equal(p[mode][:,4],p[mode][:,5]))
            self.assertTrue(torch.equal(p[mode][:,4:6],q[mode][:,4:6]))
            self.assertTrue(torch.equal(p[mode][:-1,6],q[mode][:-1,6]))

    def test_earlier_expectations_and_anchor_must_reproduce(self):
        f = self.f
        a = deepcopy(f.prior)
        next(r for r in a if r['donor'])['expected'][0] += .1
        with self.assertRaisesRegex(ValueError,'expected error'):
            run.check_estimates(f.inputs,f.n,f.complete,self.mu,self.length,a,self.old)
        z = deepcopy(self.old)
        row = next(r for r in z if r['donor'])
        row['pred']['local.template'] = (row['pred']['local.template']+1)%8
        with self.assertRaisesRegex(ValueError,'prior template'):
            run.diagnose(f.flow,f.n,f.meta,f.complete,f.inputs,f.prior,z)

    def test_paired_counts_and_no_false_joint_signal(self):
        rows = deepcopy(self.cohort)
        for r in rows:
            if r['pred']:
                for mode,p in r['pred'].items():
                    p.update({k:r['label'] for k in j.DECISIONS})
                    p['J2'] = (r['label']+1)%8
                    if mode=='no_mu':
                        p['J3'] = (r['label']+1)%8
        with patch.object(stats,'DRAWS',20):
            held = stats.summarize(rows)
        self.assertEqual(held['positive_over_both'],dict(no_mu=True,given_mu=False))
        self.assertFalse(held['supports_local_contribution'])
        self.assertEqual(held['tables']['given_mu']['all']['J4_minus']['J2']['net'],held['matched'])
        self.assertEqual(held['intervals']['paired_pp']['given_mu']['J3'],[0.,0.])
        row = next(r for r in rows if r['donor'])
        row['movement']['J2'] = [0.,0.]
        row['pred']['given_mu']['fixed.J2'] = (row['label']+1)%8
        with self.assertRaisesRegex(ValueError,'Fixed prediction'):
            stats.verify(rows)

    @contextmanager
    def experiment(self):
        f = self.f
        class Graphs:
            reads = len(f.rows)
        with f.mocked(),ExitStack() as stack:
            for obj,name,value in ((run,'TrainingGraphs',lambda *args:Graphs()),
                                   (launch,'FIT',f.plan['splits']['B']['matched']),
                                   (launch,'SIZES',[f.plan['splits'][k]['n'] for k in 'ABC']),
                                   (launch,'ANCHOR',launch.anchor(self.cohort)),(stats,'DRAWS',20)):
                stack.enter_context(patch.object(obj,name,value))
            stack.enter_context(patch.object(run,'previous',return_value=(
                f.audit,f.plan['splits'],self.old,self.anchor)))
            yield

    def test_end_to_end_and_tampered_report(self):
        with self.experiment():
            files = run.compute(Path('.'),'test')
            self.assertEqual(files,run.compute(Path('.'),'test'))
            launch.verify(MemoryView(files),files,'test')
            bad = dict(files)
            bad['report.md'] += b'!'
            with self.assertRaisesRegex(ValueError,'bytes differ'):
                launch.verify(MemoryView(bad),files,'test')
            with self.assertRaisesRegex(ValueError,'hash'):
                launch.verify(MemoryView(bad),bad,'test')
            with patch.object(launch,'ANCHOR','wrong'):
                with self.assertRaisesRegex(ValueError,'binding'):
                    launch.verify(MemoryView(files),files,'test')

    def test_two_snapshots_replay_restart_and_interruption(self):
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
