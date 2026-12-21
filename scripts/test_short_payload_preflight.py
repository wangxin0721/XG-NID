"""Synthetic CPU checks. No graph files, optimizer, publication or network."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import launch_short_payload_preflight as launch
import short_payload_preflight as run
from short_payload_preflight import S, stats, t
from test_flow_edge_deviation import MemoryView
import test_packet_content_preflight as prior


def score(y):
    out = np.zeros(8)
    out[y] = 1.
    return out.tolist()


def series(labels, group, layout=0):
    result = []
    for i,(y,g) in enumerate(zip(labels,group)):
        token = len(result)%2
        arms = dict(S1=score(1), S2=score(y), layout_payload=score(1),
                    extra=score(y), additive=score(1), interaction=score(y))
        result.append(dict(sample_id=f'{layout}_{i}', group_id=g, label=y, windows=1,
                           keys=dict(joint=layout,layout=layout,content=token),
                           scores=arms, x=token, ref=3, present=[True,False],
                           seen=[0,0,0], file=i%2, shared_prefix=False,
                           shared_hist=False,template_seen=False,
                           alternatives={str(1-token):dict(extra=score(1), interaction=score(1),
                                                               changes=[True]*3)}))
    return result


class Short(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pool = series([0,2,0,2,1,3], 'aabcde')+series([0,2,0,2], 'qrst',1)

    def test_exchange_bijection_group_separation_and_label_independence(self):
        d = stats.rotate(self.pool,'fixed',4)
        self.assertEqual(d.shape,(128,10))
        other = [dict(v,label=7) for v in self.pool]
        self.assertTrue(np.array_equal(d,stats.rotate(other,'fixed',4)))
        for draw in d:
            self.assertEqual(sorted(draw.tolist()),list(range(10)))
            self.assertTrue(all(self.pool[i]['group_id']!=self.pool[j]['group_id']
                                for i,j in enumerate(draw)))
        self.assertIsNone(stats.rotate(self.pool[:3],'fixed',4))

    def test_dedup_before_rotation_on_both_ends(self):
        pool = deepcopy(self.pool)
        for v in pool[1:6]:
            v['shared_prefix']=True
        pool[-1]['template_seen']=True
        strict = stats.panel(pool,'strict','joint','strict')
        template = stats.panel(pool,'template','joint','template')
        self.assertEqual((strict['counts']['eligible'],strict['counts']['matched']),(5,4))
        self.assertEqual(template['counts']['matched'],3)
        self.assertIsNone(strict['tests']['Benign-Spoofing']['S2']['stable'])
        self.assertFalse(stats.include(dict(pool[0],present=[False,False]),'packets'))

    def test_novelty_counts_distinct_receivers_not_repeated_positions(self):
        box = t.Blocks(7)
        for content in ([[18]],[[33]],[[19]],[[49],[49]],[[66]],[[66]],[[]]):
            prior.add(box,content)
        flags = box.novelty(torch.tensor([0,3,4,4,4,4,4]))
        self.assertTrue(flags[0]['template_seen'])
        self.assertFalse(flags[1]['shared_prefix'])
        self.assertTrue(flags[2]['shared_prefix'] and flags[3]['shared_hist'])
        self.assertFalse(any(flags[4].values()))

    def test_A_only_residuals_and_unsupported_layout(self):
        x = torch.tensor([[0],[4],[1],[2],[3],[5],[9]],dtype=torch.double)
        folds = torch.tensor([0,0,1,3,4,4,3])
        actual = torch.zeros(7,32,dtype=torch.double)
        actual[:,0] = x[:,0]/10
        present = torch.tensor([[True, False]]*7)
        n = torch.ones_like(folds)
        def predict(p):
            r,delta,c = t.center([1,1,2,1,1,2,2],x,p,folds)
            self.assertEqual(c.tolist(),[2,2,1,2,2,1,1])
            self.assertEqual(r.flatten().tolist(),[-2,2,0,0,1,0,0])
            return t.expectation(n,r,delta,present,c,folds)[0]
        expected = predict(actual)
        actual[3:] += .01
        self.assertTrue(torch.equal(expected,predict(actual)))
        self.assertTrue(expected[4,0]>0)
        self.assertFalse(expected[5:].any() or expected[:,16:].any())

    def test_equal_context_implies_no_attribution(self):
        sub = [dict(v,x=1) for v in self.pool]
        res = stats.panel(sub,'equal','layout','all')
        for z in res['tests']['Benign-Spoofing'].values():
            self.assertEqual(z['effective'],0)
            self.assertIsNone(z['stable'])
            self.assertEqual(z['swap']['net'],0)

    def test_context_readouts_and_donor_locality(self):
        panel = stats.panel(self.pool,'ctx','layout','all')
        test = panel['tests']['Benign-Spoofing']['interaction']
        self.assertEqual((test['effective'],test['n'],test['pairs']),(2,8,8))
        self.assertEqual(test['comparisons']['additive']['net'],8)
        self.assertGreater(test['swap']['net'],0)
        self.assertEqual(len(test['swap']['draws_net']),128)
        self.assertEqual(test['auc']['interaction']['balanced'],1.)
        self.assertIsNone(stats.panel(self.pool,'P','same_P','all')['tests']['Benign-Spoofing']['extra']['stable'])

    def test_empty_stratum_and_tied_auc(self):
        v = stats.panel([], 'all','joint','all')['tests']['Benign-Spoofing']['S2']
        self.assertIsNone(v['stable'])
        self.assertIsNone(v['swap'])
        self.assertEqual(stats.auc(np.array([[1e-13,0]]),np.array([0,2]),(0,2))[0],.5)

    def test_unchanged_interaction_undetermined_despite_different_X(self):
        pool = deepcopy(self.pool)
        for v in pool:
            for e in v['alternatives'].values():
                e['changes'][2] = False
                e['interaction'] = v['scores']['interaction']
        z = stats.panel(pool,'zero','layout','all')['tests']['Benign-Spoofing']
        self.assertEqual((z['extra']['effective'],z['interaction']['effective']),(2,0))
        self.assertEqual(z['interaction']['swap']['mean_changed'],0)
        self.assertIsNone(z['interaction']['stable'])

    def test_no_support_for_A_mean_does_not_enable_context(self):
        pool = [dict(v,ref=1) for v in self.pool]
        z = stats.panel(pool,'missing','layout','all')
        self.assertEqual(z['counts']['missing_reference'],len(pool))
        self.assertIsNone(z['tests']['Benign-Spoofing']['extra']['stable'])

    def test_uninformative_stratum_retained_in_denominator(self):
        pool = [dict(v,x=1) if v['keys']['layout']==1 else v for v in self.pool]
        z = stats.panel(pool,'one','layout','all')['tests']['Benign-Spoofing']['extra']
        self.assertEqual((z['n'],z['units'],z['effective'],z['rows_in_effective_units']),(8,2,1,4))
        self.assertEqual(z['swap']['min_leave_one_out'],0.)
        self.assertIsNone(z['stable'])

    def test_raw_r_swap_equals_direct_scoring(self):
        rand = torch.Generator().manual_seed(312)
        f = torch.randn(90,21,generator=rand,dtype=torch.double)
        q = torch.randn(90,35,generator=rand,dtype=torch.double)
        b = torch.arange(len(f))<60
        y = torch.eye(8,dtype=torch.double)[torch.arange(60)%8]
        z,beta,_ = t.fit(torch.cat((q,f),1),b,y)
        d = f.flip(0)
        replay,swap = S.p.fixed_readout(q,(f,d),b,y)
        self.assertTrue(torch.allclose(z,replay,atol=1e-11,rtol=0))
        self.assertTrue(torch.allclose(z+(d-f)[~b] @ beta[-21:],swap,atol=1e-11,rtol=0))

    def test_wrong_receipt_and_score_mismatch_stop(self):
        with patch.object(run,'snapshot',return_value=MemoryView({run.RECEIPT:b'{}'})):
            with self.assertRaisesRegex(ValueError,'receipt'):
                run.previous(Path('.'))
        v = dict(windows=1,out={k:dict(pred=[0],margin=[.5],changed_cross=False,
                    changed_u=False,changed_P=False,u=1) for k in S.p.COLUMNS})
        z = deepcopy(v)
        z['out']['clean']['margin'][0] += 2.e-9
        with self.assertRaisesRegex(ValueError,'margin'):
            run.compare([v],[z])

    def test_no_padded_bytes_and_no_forbidden_columns(self):
        self.assertEqual(set(t.CONTEXT),set(range(30,46))|set(range(77,82)))
        bad = t.Blocks(1)
        with self.assertRaisesRegex(ValueError,'declared'):
            prior.add(bad,[[1,31]],sizes=[1])
        self.assertFalse(bad.templates)

    def test_cross_term_response_equals_explicit_swap(self):
        gen = torch.Generator().manual_seed(42)
        def r(k):return torch.randn(40,k,generator=gen,dtype=torch.double)
        common,p,u = r(8),r(32),r(32)
        train = torch.arange(40)<20
        target = torch.eye(8,dtype=torch.double)[torch.arange(20)%8]
        base,own,wrong = S.p.terms(p,u,u.flip(0))
        own_s,slope,_ = t.fit(torch.cat((common,own),1),train,target)
        replay,exchange = S.p.fixed_readout(common,(own,wrong),train,target)
        self.assertTrue(torch.allclose(own_s,replay,rtol=0,atol=1e-11))
        predicted = own_s+(-2*p*(u.flip(0)-u))[~train] @ slope[-32:]
        self.assertTrue(torch.allclose(predicted,exchange,rtol=0,atol=1e-11))

    def test_synthetic_two_pass_publication(self):
        fixture = prior.Content()
        fixture.t, fixture.graphs, fixture.data = prior.fixture()
        with fixture.example(), ExitStack() as ctx:
            source = S.compute(Path('.'),'S')
            ref = run.unpack(source['held_train.jsonl.gz'])
            summary = json.loads(source['summary.json'])
            fake = fixture.graphs.content
            # No actual templates are needed for these synthetic packets.
            fake.templates = fake.prefixes
            fake.novelty = t.Blocks.novelty.__get__(fake)
            ctx.enter_context(patch.object(t,'Blocks',return_value=fake))
            ctx.enter_context(patch.object(run,'previous',return_value=(ref,summary)))
            ctx.enter_context(patch.object(stats,'DRAWS',7))
            ctx.enter_context(patch.object(stats,'BOOT',9))
            ctx.enter_context(patch.object(launch,'MATCHED',152))
            ctx.enter_context(patch.object(stats,'EXPECTED',(2,2,0,0,0,36,36,0,0)))
            files = run.compute(Path('.'),'test')
            self.assertEqual(run.compute(Path('.'),'test'),files)
            launch.verify(MemoryView(files),files,'test')
            held = run.unpack(files['held_train.jsonl.gz'])
            self.assertTrue(all('templates' not in v and 'prefixes' not in v and 'hist' not in v for v in held))
            self.assertTrue(all(('scores' in v)==bool(v['windows']) for v in held))
            seal = dict(passed=True,recomputed=True,source_commit='test',protocol=run.LOCK,
                        prior_results=run.REF,train_graphs_per_pass=480,passes=2,held_training_rows=160,
                        matched_diagnostic_rows=152,model_updates=0,formal_predictions_changed=0,
                        validation_reads=0,test_reads=0,automatic_training=False,
                        sha256={k:run.sha(v) for k,v in files.items()})
            files[run.RECEIPT] = run.dump(seal)
            launch.verify(MemoryView(files),files,'test')
            seal['validation_reads']=1
            files[run.RECEIPT] = run.dump(seal)
            with self.assertRaisesRegex(ValueError,'Receipt'):
                launch.verify(MemoryView(files),files,'test')


if __name__=='__main__':
    unittest.main()
