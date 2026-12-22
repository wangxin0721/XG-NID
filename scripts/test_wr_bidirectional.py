"""Synthetic tests only. No graph access, GitHub writes or formal training."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_flow_edge_deviation import MemoryView
from test_within_structure_utility import example
import launch_wr_bidirectional as launch
import wr_bidirectional as run
from wr_bidirectional import stats, w, V

torch.set_num_threads(1)


def fixture():
    table, items, b, c = example()
    # Non-synthetic zero-variance columns also occur in real shards.
    for t in table.values():
        t[:, 0] = 1
    splits = np.array([w.v.shard(r) for r in items])
    old = []
    n = len(b)
    for j, label in enumerate(c):
        r = items[n+j]
        old.append(dict(r, label=label, windows=1, shared_prefix=False, shared_hist=False,
                        template_seen=j%19==0, seen=[0]*3, scope={}, present=[True,False],
                        main=dict(direct={}), isolated=dict(direct={})))
    for part in ('main','isolated'):
        for shard in ([None] if part=='main' else range(5)):
            fit = np.arange(n)
            held = np.arange(n,len(items))
            if shard is not None:
                fit = fit[splits[:n]!=shard]
                held = held[splits[n:]==shard]
            fit = torch.from_numpy(fit)
            feat, _ = w.v.designs(table, fit)
            for arm in w.v.DIRECT:
                pred = w.v.fit_readout(feat[arm],fit,torch.nn.functional.one_hot(b[fit],8).double(),
                                       torch.from_numpy(held))[0]
                for i,x in zip(held,pred):
                    old[i-n][part]['direct'][arm] = x.tolist()
    return old,table,items,b


class TestW(unittest.TestCase):
    def test_pair_legality(self):
        rows = [dict(d=0,x=x,y=4,p=p,group_id=g) for x,p,g in
                [(1,0,'a'),(1,1,'a'),(1,0,'b'),(1,2,'c'),(2,1,'d'),(1,3,'e')]]
        y = np.array([1,3,3,3,3,3])
        mask = np.array([True]*5+[False])
        a, b = w.pairs(rows,y,mask)[0,1,4]
        self.assertEqual((a.tolist(),b.tolist()), ([0],[3]))
        alt = stats.expected_other(rows,mask,np.arange(6.)[:,None])
        self.assertAlmostEqual(alt[0,0],2.5)
        self.assertTrue(np.isnan(alt[4,0]))
        self.assertEqual(w.contexts(rows,mask)[0,1,4][1],[4])
        rows[4]['group_id']='e'
        self.assertNotIn((0,1,4),w.contexts(rows,mask))
        self.assertEqual(w.contexts(rows,mask)[0,2,4][1],[0,1,2,3])

    def test_closed_forms_match_direct_augmented_least_squares(self):
        # Independent stacked design, including two opposite targets for flip.
        torch.manual_seed(41)
        feat = torch.randn(17,5,dtype=torch.double)
        labels = torch.tensor([1,3,1,3,1,3,1,3,2,0,4,5])
        target = torch.nn.functional.one_hot(labels,8).double()
        support = {1:(np.array([0,0,2]),np.array([1,3,1])),2:(np.array([4]),np.array([5]))}
        pred,_,_ = w.readouts(feat,target,support)
        x = w.v.normalized(feat,torch.arange(12))
        x = torch.cat([x,torch.ones_like(x[:,:1])],1)
        axis = torch.zeros(8,dtype=torch.double)
        axis[1],axis[3]=w.C,-w.C
        for mode in w.MODES:
            a = [x[:12]/np.sqrt(12),torch.eye(6,dtype=x.dtype)[:-1]*np.sqrt(w.v.u.b.RIDGE)]
            b = [(target@axis)/np.sqrt(12),x.new_zeros(5)]
            for i,j in support.values():
                k = np.sqrt(w.AUX/len(i)/len(support))
                if mode=='base':
                    continue
                for sign in (1,-1):
                    design = (x[i] if sign==1 else x[j]) if mode=='single' else (x[i]-x[j])*.5
                    a.append(design*k/np.sqrt(2))
                    b.append(x.new_full((len(i),),k*w.C*(1 if mode=='pair' else sign)/np.sqrt(2)))
            expected = x[12:]@torch.linalg.lstsq(torch.cat(a),torch.cat(b)).solution
            torch.testing.assert_close(pred[mode]@axis,expected,rtol=0,atol=1e-10)
            torch.testing.assert_close(pred[mode][:,[0,2,4,5,6,7]],pred['base'][:,[0,2,4,5,6,7]])
            torch.testing.assert_close(pred[mode].sum(1),pred['base'].sum(1))

    def test_x_replacement_keeps_main_effects(self):
        p = torch.tensor([[1.,2.],[3.,4.],[0.,1.],[5.,3.]],dtype=torch.double)
        xr = torch.tensor([[1.,2.],[1.,2.],[2.,3.],[4.,5.]],dtype=p.dtype)
        rows = [dict(d=0,x=t,y=0,group_id=str(i)) for i,t in enumerate([0,0,1,2])]
        mapping = w.contexts(rows,np.ones(4,bool))
        slope = {m:torch.randn(2,8,dtype=p.dtype) for m in w.MODES}
        out = [dict(foreign={}) for r in rows]
        w.replacements(rows,{'all':mapping},p,xr,slope,out)
        for i,r in enumerate(out):
            donors = mapping[w.v.structure(rows[i])][1]
            for h,m in enumerate(w.MODES):
                vals = []
                for j in donors:
                    change = p[i]*(xr[j]-xr[i])@slope[m]
                    vals.append(float(change[1]-change[3]))
                self.assertAlmostEqual(r['foreign']['all']['shift'][h],np.mean(vals))

    def test_held_purge_and_unknown(self):
        old,t,items,b = fixture()
        n=len(b)
        items[n]['filled']=0
        pred,spec = w.infer(t,items,b,old)
        changes = b.clone()
        k = w.v.shard(items[0])
        for i,row in enumerate(items[:n]):
            if w.v.shard(row)==k:
                changes[i] = (changes[i]+1)%8
        for row in old:
            row['label']=7
        altered,_ = w.infer(t,items,changes,old)
        self.assertEqual(pred['inner'][0],altered['inner'][0])
        self.assertNotEqual(pred['main'][0],altered['main'][0])
        for arm,z in pred['main'][0]['base'].items():
            self.assertEqual(z,pred['main'][0]['base']['D'])
            self.assertEqual(pred['main'][0]['delta'][arm],[0.,0.,0.])
        self.assertTrue(all(not a['shared_structures'] for a in spec[1:]))
        items[n]['group_id']=items[0]['group_id']
        with self.assertRaisesRegex(ValueError,'group leak'):
            w.infer(t,items,b,old)

    def test_missing_support_and_ties(self):
        self.assertEqual(stats.order(np.array([0.,1.,-1.,1e-14])),.5)
        units = [dict(pairs=100-i,s=[i]) for i in range(5)]
        self.assertAlmostEqual(stats.sensitivity(units, [1,1,1,.2,.4])['without_three'],.3)
        self.assertIsNone(stats.sensitivity(units[:4],[1]*4)['without_three'])
        rows = [dict(d=0,x=0,y=0,p=k,group_id=str(k),main=dict(foreign={})) for k in range(3)]
        scores = {s:np.zeros((3,8)) for s in stats.NAMES}
        rec,_ = stats.rank(rows,'main','all',scores,np.array([1,3,1]),np.ones(3,bool),w.WR)
        self.assertEqual(rec['x_swap']['groups'],0)
        self.assertEqual(rec['averages']['E_pair']['order'],.5)
        panels = {k:dict(wr=rec) for k in ('isolated','inner','isolated_template')}
        self.assertIsNone(stats.decisions(panels,[dict(supported=True)])['correspondence_pair'])

    def test_preflight_and_receipt(self):
        old,table,items,b = fixture()
        n = len(b)
        with patch.object(run,'COUNTS',(len(old),)), self.assertRaisesRegex(ValueError,'anchor drift'):
            run.anchor(old)
        with patch.object(run,'snapshot',return_value=MemoryView({run.RECEIPT:b'{}'})), \
             self.assertRaisesRegex(ValueError,'receipt'):
            run.previous(Path('.'))
        y = np.array([r['label'] for r in old])
        pools = w.pairs(old,y,np.ones(len(y),bool))
        endpoints = np.unique(np.concatenate([i for ij in pools.values() for i in ij]))
        a = np.array([[r['main']['direct'][k] for r in old] for k in ('D','E')])
        hits = (a[:,endpoints].argmax(2)==y[endpoints]).sum(1)
        counts = (len(y),len(pools),sum(len(i) for i,j in pools.values()),len(endpoints),*map(int,hits))
        orders = [np.mean([stats.order(m[i]-m[j]) for i,j in pools.values()]) for m in a[:,:,1]-a[:,:,3]]
        cache = json.loads(run.CACHE.read_bytes())
        cache['c_sha256'] = V.U.T.S.R.c_hash(old)
        for key,rows in [('B',items[:n]),('C',old)]:
            cache['splits'][key].update(n=len(rows),ids_sha=V.U.T.S.stats.binding(rows))
        with patch.object(run,'CACHE') as data, patch.object(run,'COUNTS',counts), \
             patch.object(run,'ORDERS',orders),patch.object(launch.driver,'HELD',len(y)), \
             patch.object(run,'reproduce') as replay:
            data.read_bytes.return_value = run.dump(cache)
            replay.return_value = old,table,items,b,run.anchor(old)
            files = run.compute(Path('.'),'synthetic')
            self.assertEqual(files,run.compute(Path('.'),'synthetic'))
            launch.verify(MemoryView(files),files,'synthetic')
            receipt = dict(passed=True,recomputed=True,source_commit='synthetic',protocol=run.LOCK,
                           passes=2,prior_results=run.REF,train_graphs_per_pass=cache['train_rows'],
                           held_training_rows=len(y),matched_diagnostic_rows=counts[3],
                           sha256={k:run.sha(v) for k,v in files.items()},**run.ZERO)
            files[run.RECEIPT]=run.dump(receipt)
            launch.verify(MemoryView(files),files,'synthetic')
            receipt['validation_reads']=1
            files[run.RECEIPT]=run.dump(receipt)
            with self.assertRaisesRegex(ValueError,'receipt'):
                launch.verify(MemoryView(files),files,'synthetic')


if __name__=='__main__':
    unittest.main()
