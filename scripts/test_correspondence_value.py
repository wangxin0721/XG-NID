"""Y contract, leakage, support, archival replay and sensitivity tests on synthetic inputs."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_residual_evidence import synthetic,infer
from test_flow_edge_deviation import MemoryView
import correspondence_value_preflight as run
import launch_correspondence_value as launch
from correspondence_value_preflight import y,stats,anomaly,X

torch.set_num_threads(1)


def block(n):
    return [dict(d=0,y=0,x=0,p=i,sample_id=i,group_id=i//2,label=i%3,fold=0,filled=1)
            for i in range(n)]


class ValueTests(unittest.TestCase):
    def test_exact_leave_group_out_including_repeated_values(self):
        b = block(9)
        b[0]['p'] = b[2]['p']
        q = np.zeros((9,8))
        z = np.random.default_rng(42).normal(size=(9,8))
        z[0] = z[2]
        a,count,g,s = y.values(b,'payload',q,z,np.ones(9,bool))
        self.assertEqual(len(g),1)
        target = np.eye(8)[[r['label'] for r in b]]
        for i,r in enumerate(b):
            j = [h for h,t in enumerate(b) if t['group_id']!=r['group_id']]
            self.assertEqual(count[i],len(j))
            def gap(y0):
                return np.square(z[j]-y0).sum(1).mean()-np.square(z[i]-y0).sum()
            v = gap(target[i])
            prior = gap(target[j].mean(0))
            np.testing.assert_allclose(a[i,1:],[v,prior,v-prior],atol=1e-12)
        self.assertEqual(s['legal_directed_pairs'],int(count.sum()))
        q[-1,0] = 1.
        with self.assertRaisesRegex(ValueError,'Receiver'):
            y.values(b,'payload',q,z,np.ones(9,bool))

    def test_unsupported_or_homogeneous_anchors(self):
        b = block(4)
        q = np.zeros((4,8))
        z = np.eye(8)[:4]
        for r in b:
            r.update(label=3,p=0)
        a,n,m,s = y.values(b,'payload',q,z,np.ones(4,bool))
        self.assertTrue(np.isnan(a[:,1:]).all())
        self.assertEqual(s['same_sender'],4)
        b[0]['p'] = 1
        z[1:] = z[1]
        a,n,m,s = y.values(b,'payload',q,z,np.ones(4,bool))
        self.assertEqual(n.tolist(),[2,0,2,2])
        self.assertFalse(m)
        self.assertTrue((a[n>0,3]==0.).all())
        b[0]['fold'] = b[1]['fold'] = 1
        self.assertFalse(y.values(b,'payload',q,z,np.ones(4,bool),True)[1].any())
        self.assertIsNone(stats.auc(np.ones(4),z,np.ones(4)))

    def test_weighted_auc_ties_and_no_class_shortcut(self):
        a = np.array([1.,-1.,1.,-1.,0.,1.])
        labels = np.array([0,1,1,1,1,0])
        p = np.array([1.,1.,0.,0.,1.,1.+5e-13])
        w = y.weights(labels)
        mass,score = 0.,0.
        for i in np.flatnonzero(a>0):
            for j in np.flatnonzero(a<0):
                mass += w[i]*w[j]
                score += w[i]*w[j]*(.5 if abs(p[i]-p[j])<=1e-12 else float(p[i]>p[j]))
        np.testing.assert_allclose(stats.auc(a,p[:,None],w),[score/mass])
        t = stats.panel_metric([np.arange(6)],labels,a,np.tile(p[:,None],(1,38)),[])
        self.assertEqual(t['same_class_cells'],1)
        self.assertLess(t['same_class']['Y'],.5)
        self.assertEqual(t['signs'],[3,2,1])
        self.assertIsNone(t['delta']['Chance']['drop_best_three'])
        self.assertEqual(stats.stability([1,1,1,-1])['drop_best_three'],-1.)

    def test_synthetic_null_message_and_blind_permutations(self):
        c = block(8)
        labels = np.array([r['label'] for r in c])
        q = np.zeros((8,8))
        z = np.eye(8)[labels]
        active = np.ones(8,bool)
        _,a = stats.xs.exchange(c,'payload',labels,active)
        _,b = stats.xs.exchange(c,'payload',7-labels,active)
        np.testing.assert_array_equal(a[1],b[1])
        t = stats.decomposition(labels,q,z,a)
        self.assertGreater(t['sse']['real_vs_wrong'],0.)
        self.assertEqual(stats.decomposition(labels,q,q,a)['sse']['real_vs_wrong'],0.)
        self.assertIsNone(stats.decomposition(labels,q,q,None))

    def test_purge_label_blind_features_and_both_endpoint_filtering(self):
        b = block(80)
        for i,r in enumerate(b):
            r.update(d=i//4,group_id=i)
        q = np.zeros((80,8))
        z = np.eye(8)[[r['label'] for r in b]]
        keys = [{k:r[k] for k in y.PATHS['payload'][2]} for r in b]
        p,spec = y.forecasts(b,keys,q,z,q,z,'payload')
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(all(not u['overlap'] for u in spec['fits'][1:]))
        bad = deepcopy(keys)
        bad[0]['label'] = 0
        with self.assertRaisesRegex(ValueError,'metadata'):
            y.forecasts(b,bad,q,z,q,z,'payload')
        kept = np.arange(80)%4!=0
        old = y.values(b,'payload',q,z,kept)[0]
        z[~kept] = 1.e6
        np.testing.assert_array_equal(old,y.values(b,'payload',q,z,kept)[0])
        q2 = q.copy()
        q2[0] = -10.
        p2,_ = y.forecasts(b,keys,q,np.eye(8)[[r['label'] for r in b]],q2,z,'payload')
        np.testing.assert_allclose(p[kept],p2[kept],atol=1e-12,rtol=0)

    def test_outer_and_inner_leakage(self):
        table,b,c = synthetic()
        table = {k:t[:len(b)] for k,t in table.items()}
        for r in b:
            r['fold'] = y.x.u.bucket(r['group_id'])
        labels = torch.tensor([r['label'] for r in b])
        before,plan = y.nested(table,b,labels)
        self.assertEqual([a['held'] for a in plan],[32]*5)
        held = np.array([r['fold']==1 for r in b])
        labels[held] ^= 3
        after,_ = y.nested(table,b,labels)
        np.testing.assert_array_equal(before[held],after[held])
        self.assertTrue((before[::5,:,0,0]==before[::5,:,0,1]).all())
        b[0]['group_id'] = b[1]['group_id']
        with self.assertRaisesRegex(ValueError,'group leak'):
            y.plan(b)

    def test_recon_decomposition_with_single_sparse_flag(self):
        t,b,c = synthetic()
        for k,j in [('DF',68),('DFL',68),('J',68),('Flow',20)]:
            t[k][[1,len(b)+1],j+16] = torch.tensor([1.,40.],dtype=torch.double)
        outputs,_ = infer(t,b,c)
        z = np.stack([outputs[f][1][:,:,[0,4]] for f in y.FAMILIES],axis=1)
        data = anomaly.trace(t,b,c,z,[1,2])
        for v in data.values():
            r = v['cases'][0]
            self.assertEqual(r['most_extreme']['index'],30)
            self.assertEqual(r['most_extreme']['b_nonzero'],1)
            self.assertTrue(r['most_extreme']['outside_b'])
            self.assertLess(r['sum_error'],1e-9)
            self.assertEqual(v['sensitivity']['remaining'],78)
        z[0,0,1,1,0] += 1.
        with self.assertRaisesRegex(ValueError,'message drift'):
            anomaly.trace(t,b,c,z,[1,2])

    def test_unsupported_gate_and_no_promotion_on_concentration(self):
        entry = dict(two_sign_cells=8,same_class_cells=2,weighted={'Y':.6},same_class={'Y':.6},
                     delta={k:stats.stability([.09]*8) for k in ('Chance','M','Raw','Null')})
        panels = {k:{t:deepcopy(entry) for t in ('t','v')} for k in
                  ('all','strict','template','purged_all','purged_template')}
        swap = dict(support=dict(mixed_effective=2),models=dict(linear=dict(sse=dict(
            real_vs_wrong=.1,rate_per_structure=stats.stability([.1,.1])))))
        self.assertTrue(stats.gate(swap,'linear',panels)['eligible'])
        panels['template']['t']['two_sign_cells'] = 1
        self.assertIsNone(stats.gate(swap,'linear',panels)['shortcut_checks'])
        panels['all']['v']['delta']['M'] = stats.stability([.5]*3+[-.01]*5)
        res = stats.gate(swap,'linear',panels)
        self.assertFalse(res['eligible'])
        self.assertFalse(res['independent'])

    def test_full_two_pass_recount_and_tampering(self):
        table,b,c = synthetic()
        for i in (0,5):
            c[i]['label'] = 3
        locked = {i:(0,run.sha(c[i]['sample_id'].encode())) for i in (0,5)}
        cache = json.loads(run.CACHE.read_bytes())
        cache['c_sha256'] = X.W.V.U.T.S.R.c_hash(c)
        for key,rows in (('B',b),('C',c)):
            cache['splits'][key].update(n=len(rows),ids_sha=X.W.V.U.T.S.stats.binding(rows))
        legacy = [dict(V=0.,W_base=[0.]*8,W_pair=[0.]*8) for _ in c]
        with patch.object(X,'CACHE') as data,patch.object(X,'OBS',64),\
             patch.object(X,'reproduce',side_effect=lambda _: (table,deepcopy(b),deepcopy(c))),\
             patch.object(run,'CACHE',data),patch.object(run,'OBS',64),\
             patch.object(launch.driver,'HELD',80),patch.object(run,'historical',return_value=legacy),\
             patch.object(run,'COUNTS',dict(payload=64,flow=80,layout=80)),patch.object(anomaly,'LOCKED',locked):
            data.read_bytes.return_value = run.dump(cache)
            xfiles = X.compute(Path('.'),run.BASE)
            prior = (run.unpack(xfiles[run.FIT]),run.unpack(xfiles[run.HELD]),json.loads(xfiles['summary.json']))
            with patch.object(run,'previous',return_value=prior):
                files = run.compute(Path('.'),'test')
                self.assertEqual(files,run.compute(Path('.'),'test'))
                prior[1][0]['scores']['linear'][1][0][0] += 1.
                with self.assertRaisesRegex(ValueError,'drift'):
                    run.compute(Path('.'),'test')
            launch.verify(MemoryView(files),files,'test')
            rows = run.unpack(files[run.HELD])
            self.assertTrue(all(type(v['sample_id']) is int and type(v['group_id']) is int for v in rows))
            seal = dict(passed=True,recomputed=True,source_commit='test',protocol=run.LOCK,
                        result_commit='e'*40,passes=2,prior_results=run.REF,
                        train_graphs_per_pass=cache['train_rows'],held_training_rows=80,
                        matched_diagnostic_rows=64,sha256={k:run.sha(v) for k,v in files.items()},**run.ZERO)
            files[run.RECEIPT] = run.dump(seal)
            launch.verify(MemoryView(files),files,'test')
            seal['test_reads'] = 1
            files[run.RECEIPT] = run.dump(seal)
            with self.assertRaisesRegex(ValueError,'receipt'):
                launch.verify(MemoryView(files),files,'test')
            with self.assertRaisesRegex(ValueError,'bytes'):
                launch.verify(MemoryView(dict(files,**{'forecasts.jsonl.gz':b'x'})),files,'test')

    def test_single_mixed_cell_has_no_value_fit(self):
        b = block(8)
        # Even many eligible rows in a single structure cannot support the fit.
        q = np.zeros((8,8))
        z = np.eye(8)[[r['label'] for r in b]]
        keys = [{k:r[k] for k in y.PATHS['payload'][2]} for r in b]
        p,spec = y.forecasts(b,keys,q,z,q,z,'payload')
        self.assertEqual(spec['support']['mixed'],1)
        self.assertTrue(np.isnan(p).all())
        use = np.ones(8,bool)
        panels = stats.evaluate(b,np.array([r['label'] for r in b]),q,z,'payload',p,
                                 dict(all=use,template=use),dict(V=np.ones(8)))
        self.assertEqual(panels['all']['t']['missing_fit'],1)
        self.assertIsNone(panels['all']['v']['weighted']['Y'])
        self.assertFalse(b'NaN' in run.dump(panels))

    def test_refuse_unbound_archive(self):
        with patch.object(run,'snapshot',return_value=MemoryView({run.RECEIPT:b'{}'})),\
             self.assertRaisesRegex(ValueError,'receipt hash'):
            run.previous(Path('.'))


if __name__=='__main__':
    unittest.main()
