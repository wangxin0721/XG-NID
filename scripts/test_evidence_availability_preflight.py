"""Synthetic CPU tests only, including the isolated U0 -> U6 -> receipt path."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import launch_evidence_availability_preflight as launch
import evidence_availability_preflight as run
from evidence_availability_preflight import T, stats, u
from test_flow_edge_deviation import MemoryView
import test_packet_content_preflight as prior


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_zero_single_partial_and_all_zero_content(self):
        box = T.t.Blocks(5)
        for chunks in ([[]], [[0]], [[15],[]], [[255],[32]], [[14],[20],[]]):
            prior.add(box,chunks,[j%2 for j in range(len(chunks))])
        folds = torch.tensor([3,4,3,4,3])
        n = torch.tensor([0,0,1,1,2])
        raw = torch.zeros(5,82)
        table, x, q, keys = u.designs(raw,box,n,folds)
        self.assertEqual(q.tolist(),[0.,.5,2/3,1.,1.])
        self.assertEqual(keys['filled'],[0,1,2,1,2])
        self.assertEqual(table['J'][3,-32],1)
        self.assertFalse(table['J'][0,-32:].any())
        self.assertEqual((x.shape[1],table['D'].shape[1], table['J'].shape[1]),(33,68,193))
        self.assertTrue(torch.equal(table['J'][:,:-32],table['DFL']))
        raw[:,[0,3,*range(18,30),*range(47,77)]] = 800
        altered = u.designs(raw,box,n,folds)[0]
        self.assertTrue(all(torch.equal(v,altered[k]) for k,v in table.items()))
        raw[:,30:46] = 8
        more = u.designs(raw,box,n,folds)[0]
        self.assertFalse(torch.equal(table['J'],more['J']))
        self.assertTrue(torch.equal(table['NF'],more['NF']))

    def test_standardize_fit_only_and_oof(self):
        gen = torch.Generator().manual_seed(909)
        x = torch.randn(55,8,dtype=torch.double,generator=gen)
        y = torch.arange(50)%8
        g = [str(i//2) for i in range(50)]
        designs = {name:x for name in u.OOF}
        z,k,plan = u.crossfit(designs,y,g)
        self.assertTrue((k[::2]==k[1::2]).all())
        self.assertEqual(sum(a['held'] for a in plan),50)
        y2 = y.clone()
        y2[k==k[0]] = (y2[k==k[0]]+1)%8
        x[50:] += 1000
        other = u.crossfit(designs,y2,g)[0]
        for key in z:
            self.assertTrue(torch.equal(z[key][k==k[0]],other[key][k==k[0]]))
        with self.assertRaisesRegex(ValueError,'Missing fold'):
            u.crossfit(designs,y,['one']*len(y))

    def test_unmatched_null_not_zero_and_other_group_label(self):
        # Two rows share group a. One donor has the same payload, another belongs to another fold.
        z = torch.eye(8,dtype=torch.double)[[0,0,2,0,1,3,4]]
        y = torch.tensor([0,2,2,2,1,3,4])
        keys = dict(d=[1,1,1,1,1,2,3],x=[0]*7,y=[1]*7,p=[0,0,2,0,1,3,4])
        values,changed = u.matched_loss(z,y,list('aabcdef'),keys,[1,1,1,1,1,0,1],[0,0,0,0,1,0,0])
        self.assertTrue(np.allclose(values[:4],[1.,-1.,2.,-2./3]))
        self.assertTrue(np.isnan(values[4:]).all())
        self.assertEqual(changed.tolist(),[True]*4+[False]*3)

    def test_exact_means_against_all_allowed_donors(self):
        rng = np.random.default_rng(12)
        n = 200
        key = {k:rng.integers(2,size=n) for k in 'dxy'}
        key['p'] = np.arange(n)
        groups = [str(i//2) for i in range(n)]
        fold = np.repeat(rng.integers(3,size=n//2),2)
        active = rng.random(n)>.25
        pred = torch.tensor(rng.normal(size=(n,8)))
        labels = torch.tensor(rng.integers(8,size=n))
        values,_ = u.matched_loss(pred,labels,groups,key,active,fold)
        for i in range(n):
            ids = [j for j in range(n) if active[i] and active[j] and groups[i]!=groups[j]
                   and fold[i]==fold[j] and all(key[k][i]==key[k][j] for k in 'dxy')]
            if not ids:
                self.assertTrue(np.isnan(values[i]))
            else:
                target = torch.eye(8,dtype=torch.double)[labels[i]]
                self.assertAlmostEqual(values[i],float((pred[ids]-target).square().sum(1).mean()
                                                      -(pred[i]-target).square().sum()),places=11)

    def test_constant_cells_and_unseen_q_support(self):
        q = torch.tensor([0.,1.,.5,.5,.5,1.,1.,.5,0.],dtype=torch.double)
        z,active = u.q_signal(q,[0,0,0,1,1,1,2,0,0],5)
        self.assertEqual(z.tolist(),[0.,.25,-.25,0.,0.,0.,0.,-.25,0.])
        self.assertEqual(active.tolist(),[False,True,True,False,False,False,False,True,False])

    def test_null_reassignment_is_label_free_and_cross_group(self):
        rows = [dict(sample_id=str(i),group_id=g,slot=i//4) for i,g in enumerate('aabcxxxy')]
        use = np.ones(8,bool)
        choices,ok = stats.moves(rows,'test',('slot',),use,32)
        self.assertEqual(ok.tolist(),[True]*4+[False]*4)
        other = [dict(r,label=i%8) for i,r in enumerate(rows)]
        self.assertTrue(np.array_equal(choices,stats.moves(other,'test',('slot',),use,32)[0]))
        for ix in choices:
            self.assertEqual(sorted(ix.tolist()),list(range(8)))
            self.assertTrue(all(rows[i]['group_id']!=rows[ix[i]]['group_id'] for i in range(4)))

    def test_modulation_frozen_counterfactual_and_no_content_fallback(self):
        gen = torch.Generator().manual_seed(2)
        j = torch.randn(120,40,generator=gen,dtype=torch.double)
        toy = torch.arange(120)%3
        q = toy.double()/2
        rows = [dict(slot=0,sample_id=str(i),group_id='g'+str(i),filled=t.item())
                for i,t in enumerate(toy)]
        scores = dict(DFL=j[60:,:8])
        y = torch.arange(60)%8
        trace,refit,info = run.condition({'J':j},j[:,:33],q,rows,y,scores,{})
        self.assertTrue(min(info['C']['changed'])>0 and min(info['B']['changed'])>0)
        self.assertTrue(torch.equal(scores['Mod'][::3],scores['DFL'][::3]))
        self.assertTrue(torch.equal(refit[::3],scores['DFL'][::3,None,:].expand(-1,u.REPEATS,-1)))
        self.assertTrue(all(not r['signal'] for r in trace[::3]))
        self.assertTrue((refit[1::3,0]!=refit[1::3,1]).any())

    def test_no_group_support_does_not_invent_matched_estimates(self):
        g = [str(i) for i in range(100)]
        rows = [dict(d=i,x=i,y=i,p=i,group_id=v,sample_id=v) for i,v in enumerate(g)]
        table = {k:torch.ones(109,3,dtype=torch.double) for k in u.OOF+('D',)}
        forecast,info = u.forecast(table,torch.arange(100)%8,rows,np.zeros(100,bool))
        self.assertIsNone(forecast['matched'])
        self.assertIsNone(forecast['payload'])
        self.assertEqual(info['targets']['matched']['n'],0)

    def test_conditional_layout_increment_does_not_count_payload(self):
        # J is perfect in this fixture. The predeclared DFL and DF decisions agree.
        rows = [dict(sample_id=str(i),group_id=str(i),label=i%2,d=i//2,x=0,y=i%2,p=0)
                for i in range(4)]
        y = np.array([0,1,0,1])
        groups = np.arange(4)
        score = {'J':np.eye(8)[y]}
        pred = {'J':y,'DFL':np.zeros_like(y),'DF':np.zeros_like(y)}
        risk = {'J':np.zeros(4),'DFL':2*y,'DF':2*y}
        out = stats.exchange(rows,y,groups,score,pred,risk,{'all':y>=0},'layout')['panels']['all']
        self.assertEqual(out['effective'],2)
        self.assertEqual(out['increment']['net'],0)
        self.assertEqual(out['swap']['net'],4)
        self.assertFalse(out['signal'])

    def test_tampered_T_before_U(self):
        with patch.object(run,'snapshot',return_value=MemoryView({run.RECEIPT:b'{}'})):
            with self.assertRaisesRegex(ValueError,'receipt'):
                run.previous(Path('.'))
        a = dict(windows=1,present=[True,False],alternatives={},
                 scores={k:[0.]*8 for k in ('S1','S2',*T.t.ARMS)})
        b = deepcopy(a)
        b['scores']['S1'][1]=1e-6
        with self.assertRaisesRegex(ValueError,'scores'):
            run.check_scores([a],[b])

    def test_t_to_u_two_pass_and_receipt(self):
        fixture = prior.Content()
        fixture.t,fixture.graphs,fixture.data = prior.fixture()
        with fixture.example(),ExitStack() as ctx:
            files = T.S.compute(Path('.'),'S')
            s_rows = T.unpack(files['held_train.jsonl.gz'])
            s_summary = json.loads(files['summary.json'])
            box = fixture.graphs.content
            box.templates = box.prefixes
            box.novelty = T.t.Blocks.novelty.__get__(box)
            for obj,key,value in ((T.t,'Blocks',lambda count:box),(T,'previous',lambda repo:(s_rows,s_summary)),
                    (T.stats,'DRAWS',8),(T.stats,'BOOT',10),(T.stats,'EXPECTED',(2,2,0,0,0,36,36,0,0)),
                    (u,'REPEATS',4),(stats,'BOOT',13)):
                ctx.enter_context(patch.object(obj,key,value))
            t = T.compute(Path('.'),'T')
            t_rows = T.unpack(t['held_train.jsonl.gz'])
            summary = json.loads(t['summary.json'])
            ids = [dict(sample_id=i,group_id=g,label=v) for i,g,v in zip(*fixture.t.inputs[:3])]
            count = []
            for active in (True,False):
                good = np.asarray([[np.argmax(r['scores'][k])==r['label'] for k in ('S1','S2')]
                                   for r in t_rows if r['windows']==1 and any(r['present'])==active])
                count.append([len(good),int((good[:,1]&~good[:,0]).sum()),int((good[:,0]&~good[:,1]).sum())])
            ctx.enter_context(patch.object(run,'EXPECTED',count))
            ctx.enter_context(patch.object(run,'PRIOR',summary['replay']['predictions']))
            ctx.enter_context(patch.object(run,'previous',return_value=(t_rows,summary)))
            ctx.enter_context(patch.object(run,'identifiers',return_value=ids))
            first = run.compute(Path('.'),'U')
            self.assertEqual(first,run.compute(Path('.'),'U'))
            rows = T.unpack(first['held_train.jsonl.gz'])
            self.assertEqual(len(rows),160)
            self.assertTrue(all('scores' in r and not {'hist','keys','prefixes','layout','bytes','templates'}
                                .intersection(r) for r in rows))
            s = json.loads(first['summary.json'])
            self.assertEqual(s['results']['panels']['empty']['paired']['mod']['changed'],0)
            self.assertEqual(s['results']['panels']['zero_both']['n'],0)
            self.assertIsNone(s['results']['modulation']['signal'])
            self.assertFalse(s['results']['automatic_promotion'])
            launch.verify(MemoryView(first),first,'U')
            seal = dict(source_commit='U',protocol=run.LOCK,prior_results=run.REF,passed=True,
                        recomputed=True,passes=2,train_graphs_per_pass=480,held_training_rows=160,
                        matched_diagnostic_rows=160,model_updates=0,validation_reads=0,test_reads=0,
                        formal_predictions_changed=0,automatic_training=False,
                        sha256={k:run.sha(v) for k,v in first.items()})
            first[run.RECEIPT] = run.dump(seal)
            launch.verify(MemoryView(first),first,'U')
            seal['test_reads'] = 1
            first[run.RECEIPT] = run.dump(seal)
            with self.assertRaisesRegex(ValueError,'receipt'):
                launch.verify(MemoryView(first),first,'U')
            rows[0]['scores']['Guard'][0] += 1.
            with self.assertRaisesRegex(ValueError,'Missing-payload'):
                stats.summarize(rows,s['design'])


if __name__=='__main__':
    unittest.main()
