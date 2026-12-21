"""Contract tests use only synthetic groups. No graph, checkpoint or network access."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch_geometric.data import HeteroData

import test_flow_permutation_preflight as previous
from test_flow_edge_deviation import MemoryView
import flow_first_edge_preflight as run
import launch_flow_first_edge_preflight as launch
from launch_flow_first_edge_preflight import driver
from flow_first_edge_preflight import stats, trace, l, k


def fake_trace(f):
    result = []
    pos = 0
    for n in f.n.tolist():
        nodes = n+1
        if n:
            code = f.meta[pos:pos+n,:4].argmax(1).tolist()
            d = str(code[0]//2)+''.join(str(z%2) for z in code)
            first = (float(d[0]),0.,float(d[0]!=d[1]),abs(float(f.meta[pos,5])))
        else:
            d,first = '0',()
        result.append(trace.Trace(nodes,n,d,'0'*nodes,b'empty',(0.,0.),first))
        pos += n
    return result


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous.Checks.setUpClass()
        old = previous.Checks
        cls.f, cls.archive = old.f,old.rows
        cls.traces = fake_trace(cls.f)
        with patch.object(run.prior.stats,'DRAWS',8):
            cls.summary = dict(coverage=old.coverage,splits=old.f.plan['splits'],
                               held=run.prior.stats.summarize(cls.archive))
        cls.local = l.construct(cls.f.n,cls.f.meta,cls.f.complete,cls.f.inputs)[0]

    def test_direct_and_ties(self):
        first,tail = l.direct(torch.tensor([[0.,2.,2.,8.],[5.,5.,5.,5.]]).double())
        self.assertEqual(first.tolist(),[4.,0.])
        self.assertEqual(tail.tolist(),[4.,0.])
        f,t = l.direct(torch.tensor([[1.,1.,6.]]).double())
        self.assertEqual((float(f),float(t)),(2.5,5.))
        with self.assertRaisesRegex(ValueError,'tail'):
            l.direct(torch.zeros(1,2))

    def test_independent_donor_formula_and_unchanged_paths(self):
        f = self.f
        old = previous.Checks.local
        x = self.local
        for i,j in ((0,3),(1,9),(6,1)):
            self.assertTrue(torch.equal(x[:,i],old[:,j]))
        self.assertTrue(torch.equal(x[:,:6,[0,1,2]+k.MAG],x[:,0:1,[0,1,2]+k.MAG].expand(-1,6,-1)))
        # K3 uses S(a) and K9 computes S(a-b) directly even for a flat timing reference.
        torch.testing.assert_close(x[:,:6,23:],x[:,0:1,23:].expand(-1,6,-1),rtol=0,atol=1e-12)
        torch.testing.assert_close(x[:,3]+x[:,4]-x[:,0],x[:,1],rtol=0,atol=1e-12)
        self.assertGreater(float((x[:,1]-x[:,5]).abs().max()),.01)
        offset = f.n.cumsum(0)-f.n
        for r,i in enumerate(torch.where(f.inputs[4]>=0)[0].tolist()[:35]):
            j = int(f.inputs[4][i])
            n = int(f.n[i])
            block = f.meta[offset[i]:offset[i]+n].double()
            donor = f.meta[offset[j]:offset[j]+n].double()
            phi = k.geometry(block[None,:,:4].argmax(-1))[0,0]
            for c,_,_,b in k.edge.channels(donor[None]):
                if c==2:
                    continue
                ix = k.j.SIGNED[c*5:c*5+5]
                torch.testing.assert_close(x[r,5,ix]-x[r,0,ix],-phi[c,1:]*(b[0,0]-b[0,1])/n)

    def test_trace_uses_node_order_and_detects_count_mismatch(self):
        g = HeteroData()
        g['packet'].x = torch.zeros(3,1)
        g[trace.FLOW_TO_PACKET].edge_index = torch.tensor([[0,0,0],[1,2,0]])
        g[trace.FLOW_TO_PACKET].edge_attr = torch.tensor([[1.,12.,9.,3.],[1.,10.,8.,2.],[0.,8.,4.,0.]])
        g[trace.PACKET_TO_PACKET].edge_index = torch.tensor([[0,1,1,2],[1,2,0,1]])
        t = trace.inspect(g)
        self.assertEqual((t.nodes,t.links,t.direction,t.payload,t.ip_sums),(3,2,'011','011',(8.,22.)))
        n = torch.tensor([2,2])
        meta = torch.tensor([[0.,1.,0.,0.,0.,1.38629436,1.],[0.,0.,0.,1.,0.,0.,0.]]*2)
        flow = torch.zeros(2,82)
        flow[:,[1,2,4,5]] = torch.tensor([1.,8.,2.,22.])
        flow[1,1] += 1
        inp = None,['B','C'],[3,3],torch.tensor([3,4]),torch.tensor([-1,-1]),None,None,None,None
        table = trace.length_trace([t,t],flow,n,meta,inp)
        self.assertEqual(table['train']['Recon']['count_direction_agree'],1)
        self.assertEqual(table['C']['Recon']['candidate_more'],1)
        self.assertEqual(table['C']['Recon']['seen_in_B'],1)
        self.assertEqual(trace.first_fields([t,t],n,meta,n>1).shape,(2,4))
        with self.assertRaisesRegex(ValueError,'forward'):
            trace.length_trace([t,t._replace(links=1)],flow,n,meta,inp)
        g[trace.FLOW_TO_PACKET].edge_index[1,0]=2
        with self.assertRaisesRegex(ValueError,'ownership'):
            trace.inspect(g)

    def test_nine_at_flow_level_vs_retained_ten_nodes(self):
        t = trace.Trace(10,9,'01'*5,'0'*10,b'pattern',(42.,53.),())
        one = trace.Trace(2,1,'01','00',b'pair',(2.,3.),())
        zero = trace.Trace(1,0,'?','?',b'',(),())
        records = [t,t,t,t,one,zero]
        flow = torch.zeros(6,82)
        flow[:4,1],flow[:4,4] = 5,5
        flow[2,1] = 6
        flow[4,1],flow[4,4] = 1,1
        flow[5,4] = -1
        n = torch.tensor([x.links for x in records])
        inp = (None,list('abcdef'),[3,3,3,1,3,3],torch.tensor([3,4,4,4,4,4]),
               torch.tensor([0,2,1,3,-1,-1]),None,None,None,None)
        table = trace.length_trace(records,flow,n,torch.zeros(37,7),inp)['C']
        nine = table['nine']
        self.assertEqual((nine['valid_nine'],nine['ten_to_nine'],nine['candidate_more']),(2,1,1))
        self.assertEqual(nine['seen_in_B_recon_nine'],2)
        self.assertEqual(table['non_recon_nine']['total'],1)
        self.assertEqual(table['zero']['count_unusable'],1)
        self.assertEqual(table['zero']['full_pattern']['distinct'],0)
        self.assertEqual(table['one']['all_zero_payload'],1)

    def test_drift_stop_before_fit_and_held_label_blindness(self):
        f = self.f
        match = f.inputs[4]>=0
        fit = f.inputs[3][match]==3
        labels = torch.tensor(f.inputs[2])[match][fit]
        actual,null,valid = f.inputs[-3:]
        mu = k.b.fit_behavior(f.flow,f.n,actual-null,valid,f.inputs[3])[0]
        features = k.j.public_inputs(f.flow[match],f.n[match],valid[match],null[match],
                                     (actual-null)[match],mu[match])
        features['first'] = torch.cat([features['no_mu'],trace.first_fields(self.traces,f.n,f.meta,match)],1)
        def go(archive):
            return l.probe(features,self.local,fit,~fit,labels,run.targets(archive))[0]
        alt = deepcopy(self.archive)
        for row in alt:
            row['label'] = (row['label']+1)%8
        orig,other = go(self.archive),go(alt)
        for m in l.MODES:
            self.assertTrue(torch.equal(orig[m],other[m]))
            self.assertTrue(torch.equal(orig[m][:,1],orig[m][:,2]))
        v = next(r for r in alt if r['pred'])['pred']['no_mu']
        v['K3'] = (v['K3']+1)%8
        with patch.object(k.b,'ridge',wraps=k.b.ridge) as solve:
            with self.assertRaisesRegex(ValueError,'K replay'):
                go(alt)
            self.assertEqual(solve.call_count,1)

    @contextmanager
    def synthetic(self):
        f = self.f
        counts = self.summary['coverage']['C']['Recon']
        expected = tuple(counts[t] for t in ('total','zero','one','two','at_least_three','matched','unpaired'))
        data = f.audit,f.ref,f.prior,self.summary,self.archive,f.rows,f.n,f.meta
        with f.mocked(),ExitStack() as stack:
            stack.enter_context(patch.object(run,'load_cache',return_value=data))
            stack.enter_context(patch.object(trace,'Graphs',return_value=SimpleNamespace(
                reads=len(f.rows),trace=self.traces)))
            for obj,name,val in ((run.prior,'RECON_COUNTS',expected),(launch,'FIT',f.plan['splits']['B']['matched']),
                                 (launch,'SIZES',[f.plan['splits'][z]['n'] for z in 'ABC']),
                                 (launch,'NINE',0),(stats,'DRAWS',12)):
                stack.enter_context(patch.object(obj,name,val))
            files = run.compute(Path('.'),'sim')
            rows = [json.loads(x) for x in launch.gzip.decompress(files['held_train.jsonl.gz']).splitlines()]
            stack.enter_context(patch.object(launch,'ANCHOR',launch.anchor(rows)))
            yield files,rows

    def test_vote_tie_and_pair_recount(self):
        self.assertEqual(run.length_vote(torch.tensor([9,9,2]),torch.tensor([3,1,4])),{'2':4,'9':1})
        with self.synthetic() as (files,rows):
            self.assertEqual(files,run.compute(Path('.'),'sim'))
            launch.verify(MemoryView(files),files,'sim')
            self.assertTrue(all(r['pred'] is None for r in rows if r['windows']<2))
            bad = dict(files)
            bad['summary.json'] += b' '
            with self.assertRaisesRegex(ValueError,'hash'):
                launch.verify(MemoryView(bad),bad,'sim')
            with patch.object(launch,'ANCHOR','x'):
                with self.assertRaisesRegex(ValueError,'binding'):
                    launch.verify(MemoryView(files),files,'sim')
            q = next(x for x in rows if x['pred'])
            p = q['pred']['first']
            p['L2'] = (p['L1']+1)%8
            with self.assertRaisesRegex(ValueError,'L1/L2'):
                stats.validate(rows)
            p['L2'] = p['L1']
            for r in rows:
                if r['pred']:
                    r['pred']['no_mu']['L3'] = r['pred']['no_mu']['L1']
            self.assertFalse(stats.summarize(rows)['decision']['main_supported'])
            next(r for r in rows if r['windows']==1)['pred'] = q['pred']
            with self.assertRaisesRegex(ValueError,'Short'):
                stats.validate(rows)

    def test_publication_readback_interrupt_and_restart(self):
        with self.synthetic() as (files,_),tempfile.TemporaryDirectory(dir=Path.cwd()) as d,ExitStack() as stack:
            repo = Path(d)
            (repo/'tmp').mkdir()
            snaps = {}
            def publish(code,repo,logs,env,remote,stage,*,output_name):
                snaps[stage] = MemoryView({p.relative_to(logs.parent).as_posix():p.read_bytes()
                                           for p in logs.parent.rglob('*') if p.is_file()})
                return stage
            def replay(cmd,**kw):
                self.assertEqual(Path(cmd[3]),Path(run.__file__).resolve())
                dest = Path(cmd[-1])
                dest.mkdir()
                for k,data in files.items():
                    (dest/k).write_bytes(data)
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(driver,'lfs_environment',return_value=os.environ.copy()))
            stack.enter_context(patch.object(driver,'publish_snapshot',side_effect=publish))
            stack.enter_context(patch.object(driver.subprocess,'check_output',return_value='local'))
            stack.enter_context(patch.object(driver.subprocess,'run',side_effect=replay))
            stack.enter_context(patch.object(run,'snapshot',side_effect=lambda r,o,h,d,n:snaps[h]))
            job = stack.enter_context(patch.object(run,'compute',return_value=dict(files)))
            stack.enter_context(patch('builtins.print'))
            driver.execute(repo,'sim',run,launch.verify)
            self.assertTrue(snaps['receipt'].json(run.RECEIPT)['recomputed'])
            driver.execute(repo,'sim',run,launch.verify)
            self.assertEqual(job.call_count,1)
            job.side_effect = InterruptedError('simulated')
            with self.assertRaises(InterruptedError):
                driver.execute(repo,'interrupted',run,launch.verify)
            self.assertFalse(snaps['failed'].json('failure.json')['passed'])
            self.assertEqual(json.loads((repo/'outputs'/run.OUT/run.RECEIPT).read_bytes())['source_commit'],'sim')


if __name__=='__main__':
    unittest.main()
