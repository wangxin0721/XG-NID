"""V train-only mechanics using synthetic, disposable data and in-memory readback."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_flow_edge_deviation import MemoryView
import launch_within_structure_utility as launch
import within_structure_utility as run
from within_structure_utility import stats, v, U

torch.set_num_threads(1)


def example():
    # Enough same-fold pairs for each of five structure exclusions.
    rng = np.random.default_rng(32)
    items, groups, labels = [], iter('g'+str(i) for i in range(500000)), []
    for part in (3,4):
        for h in range(20):
            for j in range(16 if part==3 else 6):
                group = next(g for g in groups if v.u.b.fold(g)==part and
                             (part==4 or v.u.bucket(g)==(h+j//4)%5))
                items.append(dict(sample_id='i'+str(len(items)),group_id=group,filled=1,
                                  d=h//2,x=h,y=h//2,p=j%4))
                # Include a deliberately mismatched row per C cell for a two-sign AUC.
                labels.append(((j%4)+h%2+int(part==4 and j==0))%4)
    d = torch.from_numpy(rng.normal(size=(10,68)))[[z['d'] for z in items]]
    y = torch.from_numpy(rng.normal(size=(10,60)))[[z['y'] for z in items]]
    x = torch.from_numpy(rng.normal(size=(20,33)))[[z['x'] for z in items]]
    p = torch.from_numpy(rng.normal(size=(4,32)))[[z['p'] for z in items]]
    cat = lambda *a:torch.cat(a,1)
    table = dict(D=d,DL=cat(d,y),DF=cat(d,x),DLP=cat(d,y,p),DFL=cat(d,x,y),J=cat(d,x,y,p))
    return table,items,torch.tensor(labels[:320]),labels[320:]


def prior_fixture():
    table,items,lab,y = example()
    n = len(lab)
    scores = {k:v.u.readout(table[k][:n],torch.nn.functional.one_hot(lab,8).double(),
                            table[k][n:])[0].tolist() for k in ('J','DFL')}
    pred,oof = v.u.forecast(table,lab,items[:n],np.ones(n,bool))
    archive = []
    for i,r in enumerate(items[n:]):
        archive.append(dict(r, scope={}, label=y[i],windows=1,present=[True,False],
                            shared_prefix=False,shared_hist=False,template_seen=i==5,seen=[0,0,0],
                            file=i%2,scores={k:z[i] for k,z in scores.items()},
                            forecasts={'matched':pred['matched'][i]}))
    rows = archive
    z = {k:torch.tensor(a,dtype=torch.double).numpy() for k,a in scores.items()}
    values = stats.value_parts(rows,np.array(y,dtype=np.int64),z,np.ones(len(rows),bool))[1]
    mse = ((np.array(pred['matched'])-values[:,None])**2).mean(0).tolist()
    return archive,oof,table,items,lab,dict(verified=True,rows=len(rows),forecasts=dict(mse=mse))


class VTests(unittest.TestCase):
    def test_counterfactual_identity_and_exclusions(self):
        z = np.random.default_rng(4).normal(size=(6,8))
        y = np.array([0,1,0,1,2,1])
        g,p = np.array([0,1,2,3,2,1]),np.array([1,2,1,3,2,1])
        res = stats.reciprocal(np.arange(6),y,g,p,dict(D=z))
        expected = []
        l = lambda i,j:np.sum((z[j]-np.eye(8)[y[i]])**2)
        for i in range(6):
            for j in range(i):
                if y[i]!=y[j] and p[i]!=p[j] and g[i]!=g[j]:
                    expected.append((l(i,j)+l(j,i)-l(i,i)-l(j,j))/2)
        self.assertEqual(len(expected),res['pairs'])
        self.assertAlmostEqual(np.mean(expected),res['D'][0])
        self.assertIsNone(stats.reciprocal(np.arange(6),y,g,np.zeros(6),dict(D=z)))

    def test_boot_auc_and_deletion(self):
        self.assertEqual(stats.auc(np.array([1.,2.]),np.array([1.,3.])),.375)
        a = stats.contrast([.3,-.05,-.05])
        self.assertAlmostEqual(a['min_delete'],-.05)
        self.assertIsNone(stats.contrast([1])['ci'])
        self.assertEqual(stats.contrast([0.,0.])['ci'],[0.,0.])

    def test_single_sign_means_unidentified(self):
        archive,_,_,_,_,_ = prior_fixture()
        mock_scores = np.eye(8)[[r['label'] for r in archive]]
        for r,z in zip(archive,mock_scores.tolist()):
            r.update(main=dict(J=z,DFL=z,direct={k:z for k in v.DIRECT},
                               forecasts={k:[0.,0.] for k in v.HEADS}),
                     shard=v.shard(r),known=True,isolated=None,u6=[0.,0.,0.])
            for k in ('forecasts','scores','filled'):
                r.pop(k)
        result = stats.summarize(archive)
        self.assertEqual(result['panels']['all']['mixed'],0)
        self.assertIsNone(result['decision']['interaction'])
        self.assertIsNone(result['panels']['isolated']['signal'])
        self.assertIn('未辨识',stats.report(dict(results=result)))

    def test_two_sided_cleanup_does_not_create_zeros(self):
        rows = [dict(d=0,x=1,y=0,p=k,group_id=str(k)) for k in [1,2,3]]
        y = np.array([1,2,3],dtype=np.int64)
        z = dict(J=np.eye(8)[y],DFL=np.zeros((3,8)))
        for allow,n in [([True,False,False],0),([True,False,True],2)]:
            a,m,use = stats.value_parts(rows,y,z,np.array(allow))
            self.assertEqual(np.isfinite(m).sum(),n)
            self.assertEqual(use.sum(),n)
            self.assertTrue(np.isnan(m[1]) and np.isnan(a[1]))
        rows[2].update(p=1)
        a,m,use = stats.value_parts(rows,y,z,np.array([True,False,True]))
        self.assertFalse(use.any())
        self.assertEqual(m[0],0.)

    def test_contrast_objective(self):
        rows = [dict(d=0,x=i//3,y=0) for i in range(5)]
        weights,within,n = v.centering(rows,[0]*5)
        self.assertEqual(n,2)
        self.assertAlmostEqual(weights[:3].sum().item(),.5)
        x = torch.tensor([[0.],[1.],[2.],[3.],[4.],[1.5]],dtype=torch.double)
        y = torch.tensor([[0.],[1.],[2.],[4.],[3.]],dtype=torch.double)
        ids = torch.arange(5)
        z = v.normalized(x,ids)
        pred,slope,_ = v.fit_readout(x,ids,y,torch.tensor([5]),(weights,within,n))
        b = (slope*x[ids].std(0,unbiased=False)).detach().requires_grad_()
        e = z[ids]@b-y
        e = e-(weights*e).sum(0)
        ((weights*(e.square()+within(e).square())).sum()+v.u.b.RIDGE*b.square().sum()).backward()
        self.assertLess(float(b.grad.abs().max()),1e-10)
        self.assertTrue(torch.isfinite(pred).all())

    def test_no_held_labels_or_held_scaling(self):
        t,items,lab,_ = example()
        a,b = v.estimates(t,items,lab)
        for r in items[len(lab):]:
            r['label'] = 7
        for z in t.values():
            z[-1] += 1234
        c,d = v.estimates(t,items,lab)
        self.assertEqual(a[:-1],c[:-1])
        self.assertEqual(b['forecasts']['D']['mixed_max'],0.)
        self.assertEqual(d['direct']['LxP']['mixed_max'],0.)
        self.assertGreater(b['forecasts']['E']['mixed_max'],1e-8)
        self.assertGreater(b['direct']['E']['mixed_max'],1e-8)
        items[-1]['group_id'] = items[0]['group_id']
        with self.assertRaisesRegex(ValueError,'overlap'):
            v.estimates(t,items,lab)

    def test_isolated_target_recomputation(self):
        t,items,lab,_ = example()
        rows,meta = v.infer(t,items,lab,None)
        self.assertTrue(all(h['overlap']==0 for h in meta['isolation']))
        target = rows[0]['shard']
        mask = [i for i,r in enumerate(items[:len(lab)]) if v.shard(r)==target]
        self.assertTrue(mask)
        lab[mask] = (lab[mask]+1)%8
        alt = v.infer(t,items,lab,None)[0]
        self.assertIsNotNone(rows[0]['isolated'])
        self.assertEqual(rows[0]['isolated'],alt[0]['isolated'])
        self.assertNotEqual(rows[0]['main'],alt[0]['main'])

    def test_receipt_rejects_corruption(self):
        with patch.object(run,'snapshot',return_value=MemoryView({run.RECEIPT:b'{}'})):
            with self.assertRaisesRegex(ValueError,'receipt'):
                run.previous(Path('.'))
        with self.assertRaises(ValueError):
            run.compare({'a':[0.9]},{'a':[0.8]},'changed')
        with self.assertRaises(ValueError):
            run.compare([0],[1],'changed')

    def test_v_two_pass_and_readback(self):
        prev,oof,t,items,lab,replay = prior_fixture()
        def reproduce(repo):
            return prev,oof,t,items,lab,replay
        rows = run.records(prev,v.infer(t,items,lab,oof)[0])
        res = stats.summarize(rows)
        self.assertEqual(res['panels']['all']['attribution']['B']['auc'],.5)
        self.assertFalse(res['decision']['automatic_training'])
        h = res['u6']
        counts = tuple(h[k] for k in ('matched','effective','units','positive','negative','size'))
        cache = json.loads(run.CACHE.read_bytes())
        cache['c_sha256'] = U.T.S.R.c_hash(rows)
        cache['splits']['C'].update(n=len(rows),ids_sha=U.T.S.stats.binding(rows))
        with patch.object(run,'reproduce',reproduce),patch.object(run,'EXPECTED',counts), \
                patch.object(run,'CACHE') as data,patch.object(launch.driver,'HELD',len(rows)):
            data.read_bytes.return_value = run.dump(cache)
            files = run.compute(Path('.'),'local')
            self.assertEqual(files,run.compute(Path('.'),'local'))
            launch.verify(MemoryView(files),files,'local')
            seal = dict(source_commit='local',protocol=run.LOCK,prior_results=run.REF,passed=True,
                        recomputed=True,passes=2,train_graphs_per_pass=cache['train_rows'],
                        held_training_rows=len(rows),matched_diagnostic_rows=counts[0],
                        model_updates=0,validation_reads=0,test_reads=0,formal_predictions_changed=0,
                        automatic_training=False,sha256={k:run.sha(a) for k,a in files.items()})
            files[run.RECEIPT] = run.dump(seal)
            launch.verify(MemoryView(files),files,'local')
            seal['test_reads'] = 1
            files[run.RECEIPT] = run.dump(seal)
            with self.assertRaisesRegex(ValueError,'receipt'):
                launch.verify(MemoryView(files),files,'local')


if __name__=='__main__':
    unittest.main()
