"""Synthetic X contract and replay tests. Never open a dataset or a model."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_flow_edge_deviation import MemoryView
import launch_residual_evidence as launch
import residual_evidence_preflight as run
from residual_evidence_preflight import stats,x

torch.set_num_threads(1)


def synthetic():
    groups = iter('xg'+str(i) for i in range(100000))
    b,c = [],[]
    for part,rows,count in [(3,b,160),(4,c,80)]:
        for i in range(count):
            g = next(v for v in groups if x.u.b.fold(v)==part and
                     (part==4 or x.u.bucket(v)==(i+i//5)%5))
            # exact receiver matches, mixed classes, and some empty rows
            d = i%5
            p = (i//5)%2 if d else 2
            f = (i//10)%2
            s = (i//20)%2
            r = dict(group_id=g,sample_id=str(part)+'-'+str(i),filled=int(d!=0),
                     d=d,x=f,y=s,p=p,label=int((p+2*f+4*s)%8))
            if part==4:
                r.update(windows=d,scope={},seen=[False]*3,shared_hist=False,
                         shared_prefix=False,template_seen=False)
            rows.append(r)
    items = b+c
    n = len(items)
    w = torch.tensor([r['d'] for r in items])
    code = torch.nn.functional.one_hot(w,20).double()
    t = torch.zeros((n,68),dtype=torch.double)
    t[:,:20] = code
    content = w>0
    t[:,45] = t[:,65] = content.double()
    t[:,67] = content.double()/(1.+w.double())
    p = torch.zeros((n,32),dtype=torch.double)
    z = torch.zeros((n,33),dtype=torch.double)
    y = torch.zeros((n,60),dtype=torch.double)
    for i,r in enumerate(items):
        if r['filled']:
            p[i,r['p']] = 1
        z[i,0] = r['x']
        y[i,0] = r['y']+1
        y[i,2] = r['filled']
    cat = lambda *a:torch.cat(a,1)
    slots = torch.cat((t[:,25:45,None],y.reshape(n,20,3),t[:,45:65,None]),2)
    table = dict(N=code,M=t[:,-3:],D=t,DF=cat(t,z),DL=cat(t,y),DLP=cat(t,y,p),
                 DFL=cat(t,z,y),J=cat(t,z,y,p),Flow=cat(code,z,t[:,20:25]),
                 Packet=cat(code,slots.flatten(1),t[:,65:67],p))
    return table,b,c


def infer(t,b,c):
    ids = [{k:r[k] for k in ('sample_id','group_id')} for r in b+c]
    return x.infer(t,ids,torch.tensor([r['label'] for r in b]))


class ResidualTests(unittest.TestCase):
    def test_b_mask_no_missing_correction_and_held_blindness(self):
        t,b,c = synthetic()
        panels,folds = infer(t,b,c)
        self.assertEqual([s['held'] for s in folds],[32]*5+[80])
        for r in c:
            r['label'] ^= 3
        altered,_ = infer(t,b,c)
        for family,(errors,z) in panels.items():
            np.testing.assert_array_equal(altered[family][0],errors)
            np.testing.assert_array_equal(altered[family][1],z)
            self.assertTrue((z[::5,0]==z[::5,0,:1]).all())
            self.assertTrue(np.isfinite(errors).all())
            self.assertEqual(stats.overlap(errors)['flags']['r2']['D'],None)
            self.assertEqual(stats.overlap(errors)['P']['included'],2*192)
        with self.assertRaisesRegex(ValueError,'Identifiers'):
            x.infer(t,b+c,torch.zeros(len(b),dtype=torch.long))
        c[0]['group_id'] = b[-1]['group_id']
        with self.assertRaisesRegex(ValueError,'overlap'):
            infer(t,b,c)

    def test_crossfit_real_mask_and_no_self_influence(self):
        t,b,c = synthetic()
        ids = [{k:r[k] for k in ('sample_id','group_id')} for r in b+c]
        splits,_ = x.plan(ids,torch.tensor([r['label'] for r in b]))
        # The source and held outcome cannot influence its own predicted value.
        raw,valid = x.planes(t)
        target = raw['P'].clone()
        a = x.cross(t,'P',target,valid['P'],splits,'linear')
        target[4,0] += 3
        target[len(b):] += 9
        a2 = x.cross(t,'P',target,valid['P'],splits,'linear')
        self.assertTrue(torch.equal(a[0][4],a2[0][4]))
        self.assertTrue(torch.equal(a[1][4],a2[1][4]))
        # Injecting a signal in padding must fail before projections.
        t['J'][0,-1] = t['DLP'][0,-1] = t['Packet'][0,-1] = 1.
        with self.assertRaisesRegex(ValueError,'mask'):
            x.planes(t)

    def test_predictable_vs_unpredictable_and_negative_r2(self):
        t,b,c = synthetic()
        ids = [{k:r[k] for k in ('sample_id','group_id')} for r in b+c]
        splits,_ = x.plan(ids,torch.tensor([r['label'] for r in b]))
        raw,valid = x.planes(t)
        src = raw['X'].clone()
        src[:,0] = t['D'][:,1]*3+1
        *_,terms = x.cross(t,'X',src,valid['X'],splits,'linear')
        self.assertLess(float(terms[:,3].sum()/terms[:,2].sum()),1e-4)
        data = np.ones((3,sum(3+len(s) for _,s in x.BLOCKS)))
        data[:,3] = 2.
        self.assertEqual(stats.overlap(data)['X']['r2']['D'],-1.)
        raw['X'].zero_()
        zero = x.message(raw['X'],torch.ones((len(b),8),dtype=torch.double),
                         valid['X'],valid['X'].any(1))
        self.assertFalse(zero.any())

    def test_exchange_support_and_sign(self):
        items = [dict(sample_id=str(i),group_id=str(i),d=i//2,x=0,y=0,p=i%2)
                 for i in range(8)]
        y = np.arange(8)%2
        m = np.eye(8)[y]
        support,assignment = stats.exchange(items,'payload',y,np.ones(8,bool))
        self.assertEqual(support['mixed_effective'],4)
        audit = stats.pairing(y,np.zeros_like(m),m,assignment)
        self.assertEqual((audit['gain'],audit['min_delete']),(2.,2.))
        for row in items:
            row['p'] = 0
        self.assertIsNone(stats.exchange(items,'payload',y,np.ones(8,bool))[1])
        self.assertIsNone(stats.pairing(y,m,m,None))
        self.assertIsNone(stats.cluster(np.array([1.,2.]),['a','a'])['ci'])
        self.assertEqual(stats.cluster(np.ones(5),list('abcde'))['without_three'],1.)

    def test_no_c_calibration(self):
        t,b,c = synthetic()
        baseline,_ = infer(t,b,c)
        t['DF'][-1,68] += 10
        t['DFL'][-1,68] += 10
        t['J'][-1,68] += 10
        t['Flow'][-1,20] += 10
        perturbed,_ = infer(t,b,c)
        for name,(e,z) in baseline.items():
            np.testing.assert_array_equal(e[:-1],perturbed[name][0][:-1])
            np.testing.assert_array_equal(z[:-1],perturbed[name][1][:-1])

    def test_replay_two_pass_and_tamper(self):
        t,b,c = synthetic()
        cache = json.loads(run.CACHE.read_bytes())
        cache['c_sha256'] = run.W.V.U.T.S.R.c_hash(c)
        for key,rows in (('B',b),('C',c)):
            cache['splits'][key].update(n=len(rows),ids_sha=run.W.V.U.T.S.stats.binding(rows))
        with patch.object(run,'CACHE') as data, patch.object(run,'OBS',64), \
             patch.object(launch.driver,'HELD',len(c)),patch.object(run,'reproduce') as pre:
            data.read_bytes.return_value = run.dump(cache)
            pre.side_effect = lambda repo:(t,copy.deepcopy(b),copy.deepcopy(c))
            files = run.compute(Path('.'),'synthetic')
            self.assertEqual(files,run.compute(Path('.'),'synthetic'))
            launch.verify(MemoryView(files),files,'synthetic')
            s = json.loads(files['summary.json'])
            self.assertEqual(s['paths']['payload']['models']['linear']['scopes']['empty']
                             ['arms']['double']['net'],0)
            self.assertEqual(s['support']['classes'],np.bincount([r['label'] for r in c]).tolist())
            receipt = dict(passed=True,recomputed=True,source_commit='synthetic',protocol=run.LOCK,
                           result_commit='e'*40,passes=2,prior_results=run.REF,
                           train_graphs_per_pass=cache['train_rows'],held_training_rows=len(c),
                           matched_diagnostic_rows=64,sha256={k:run.sha(v) for k,v in files.items()},**run.ZERO)
            files[run.RECEIPT] = run.dump(receipt)
            launch.verify(MemoryView(files),files,'synthetic')
            receipt['test_reads'] = 1
            files[run.RECEIPT] = run.dump(receipt)
            with self.assertRaisesRegex(ValueError,'receipt'):
                launch.verify(MemoryView(files),files,'synthetic')
            with self.assertRaisesRegex(ValueError,'bytes'):
                launch.verify(MemoryView(dict(files,**{'report.md':b'tampered'})),files,'synthetic')

    def test_u_design_two_directions_empty_and_long(self):
        from xgnid.packet_content import PacketBlocks
        count = 5
        box = PacketBlocks(count)
        nums = [0,1,2,9,19]
        for k in nums:
            values = np.zeros((k+1,1500))
            attrs = np.zeros((k+1,4))
            if k:
                attrs[:,0] = np.arange(k+1)%2
                attrs[:,3] = 1
                values[:,0] = np.arange(k+1)
            box.add(values,np.stack((np.zeros(k+1,dtype=int),np.arange(k+1))),attrs)
        table,*_ = x.u.designs(torch.ones((count,82)),box,torch.tensor(nums),torch.tensor([3,3,3,4,4]))
        raw,seen = x.planes(table)
        self.assertEqual(seen['P'].sum(1).tolist(),[0,32,32,32,32])
        self.assertEqual(seen['Y'].sum(1).tolist(),[3,6,9,30,60])
        self.assertEqual(float(raw['P'][1,0]),1.)
        table['DFL'][0,0] += 1.
        with self.assertRaisesRegex(ValueError,'source'):
            x.planes(table)

    def test_no_swap_support_is_not_a_failure_or_a_win(self):
        panel = {'scopes':{'active':None,'all':{'macro_pp':0.,'arms':{'double':{'net':0}}}},
                 'paired':None,'matched':None}
        flags = stats.evidence(panel,{'mixed_effective':0})
        self.assertIsNone(flags['correspondence'])
        self.assertIsNone(flags['method'])
        self.assertIsNone(flags['direction'])
        self.assertFalse(flags['classification'])

    def test_bad_prior_receipt(self):
        with patch.object(run,'snapshot',return_value=MemoryView({run.RECEIPT:b'{}'})), \
                self.assertRaisesRegex(ValueError,'receipt'):
            run.previous(Path('.'))


if __name__=='__main__':
    unittest.main()
