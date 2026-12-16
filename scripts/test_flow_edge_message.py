"""Synthetic checks for the registered third stage, including publication and clean replay."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from audit_flow_behavior_paths import chain
from check_flow_edge_message_cache import synthetic_batch
import flow_edge_message as run
import flow_edge_message_stats as stats
import launch_flow_edge_message as launch
from launch_flow_edge_message import driver
from test_flow_edge_deviation import Fixture, MemoryView
from xgnid import flow_edge_message as msg


class MessageChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.f = Fixture()
        cls.archive, _ = cls.f.diagnose()
        cls.encoder = run.OperatorClassifier('GAT').packet_encoder.requires_grad_(False).eval()

    def diagnose(self, inputs=None, prior=None, archive=None):
        f = self.f
        return run.diagnose(f.flow,f.n,f.meta,f.complete,inputs or f.inputs,prior or f.prior,
                            f.plan['single_columns'],archive or self.archive,run.sample_ids(self.archive))

    def test_exact_multiset_and_direction_constraints(self):
        for codes in ([0,0], [0,0,0], [1,2,1,2,1,2], [1,3,2,0]):
            idx = msg.permutation('A',codes)
            self.assertEqual(idx,msg.permutation('A',codes))
            self.assertEqual(sorted(idx),list(range(len(codes))))
            self.assertEqual([codes[i] for i in idx],codes)
            if len(codes)>2:
                self.assertEqual(idx[0],0)
        self.assertEqual(msg.permutation('X',[0,0,0]),[0,2,1])

    def test_equal_means_different_positions(self):
        values = torch.zeros(1,4,5,3,2,dtype=torch.double)
        values[0,:, :,0,0] = torch.tensor([0.,3.,-1.,-2.])[:,None]
        values[...,1] = values[...,0].abs()
        errors = {}
        out, moved, gap, messages = msg.summarize_block(['id'],torch.zeros(1,4,dtype=torch.long),values,errors)
        self.assertEqual(messages.shape,(1,4,36))
        self.assertEqual(int(moved),3)
        self.assertTrue(torch.equal(out[:,:,0,:3],out[:,:,1,:3]))
        self.assertTrue((gap>0).all())
        self.assertLess(max(errors.values()),1e-12)
        self.assertFalse(messages[:,:,24:].any())
        values[0,0,0,2,0] = 1
        with self.assertRaisesRegex(ValueError, 'Masked edge'):
            msg.summarize_block(['id'],torch.zeros(1,4,dtype=torch.long),values,{})

    def test_separate_control_has_the_same_signed_term(self):
        t = torch.tensor([[-2., 1., 2., -1.]])
        d = torch.tensor([[1.,-1.,1.,-1.]])
        v = msg.conditions(t,d,-d)
        self.assertTrue(torch.equal(v[:,:,3,0],v[:,:,4,0]))
        self.assertTrue(torch.equal(v[:,:,3,1]-v[:,:,4,1],torch.tensor([[0.,0.,2.,2.]])))
        self.assertTrue(torch.equal(v[:,:,1,0],t+d))
        self.assertTrue(torch.equal(v[:,:,2,0],t-d.flip(1)))

    def test_held_labels_are_not_fit_inputs(self):
        f = self.f
        baseline, _, _ = self.diagnose()
        prior, old = deepcopy(f.prior),deepcopy(self.archive)
        for row in prior+old:
            row['label'] = (row['label']+1)%8
        labels = [(v+1)%8 if fold==4 else v for v,fold in zip(f.inputs[2],f.inputs[3])]
        current, _, _ = self.diagnose((*f.inputs[:2], labels, *f.inputs[3:]),prior,old)
        for before, after in zip(baseline,current):
            self.assertNotEqual(before.pop('label'),after.pop('label'))
            self.assertEqual(before,after)

    def test_frozen_replacement_cannot_reestimate_scaling(self):
        g = torch.Generator().manual_seed(17)
        common = torch.randn(80,114,generator=g,dtype=torch.double)
        x = torch.randn(80,5,2,33,generator=g,dtype=torch.double)
        fit = torch.arange(80) < 64
        y = torch.arange(64)%8
        x[~fit,0,1] = x[~fit,4,1]
        pred = msg.probes(common,x,fit,~fit,y)
        self.assertTrue(torch.equal(pred[:,stats.I],pred[:,stats.ALL.index('fixed.local.template')]))
        x[fit,0] += 1000
        fresh = msg.probes(common,x,fit,~fit,y)
        self.assertTrue(torch.equal(pred[:,stats.I:],fresh[:,stats.I:]))

    def test_previous_record_drift_stops(self):
        old = deepcopy(self.archive)
        row = next(r for r in old if r['pred'])
        row['pred']['aligned'] = (row['pred']['aligned']+1)%8
        with self.assertRaisesRegex(ValueError,'prediction drift'):
            run.check_replay(self.archive,old)
        row['pred']['aligned'] = (row['pred']['aligned']-1)%8
        row['values'][0]['mse'][0] += .1
        with self.assertRaisesRegex(ValueError,'mse error'):
            run.check_replay(self.archive,old)

    def test_live_graph_boundary_and_gradient(self):
        batch, values = synthetic_batch()
        out = run.path_check(self.encoder,batch,values)
        self.assertEqual(out['zero_max_abs']+out['short_max_abs'],0)
        self.assertGreater(out['grad_norm'],0)
        self.assertGreater(out['open_max_abs'],0)
        layer = msg.PacketInjection()
        for bad in ([0],[1,1]):
            src = torch.tensor(bad)
            with self.assertRaisesRegex(ValueError,'receivers'):
                layer(self.encoder,batch,src,src+1,torch.ones(len(src),36))
        with self.assertRaisesRegex(ValueError,'messages'):
            run.path_check(self.encoder,batch,{})
        with patch.object(self.encoder.convs2, 'forward', side_effect=RuntimeError('stop')):
            with self.assertRaisesRegex(RuntimeError,'stop'):
                run.path_check(self.encoder,batch,values)
        self.assertFalse(self.encoder.relus1['packet']._forward_hooks)

    def test_paired_accounting_and_permutation_tamper(self):
        rows, _, _ = self.diagnose()
        for row in rows:
            if row['pred']:
                row['pred'] = {k:row['label'] for k in stats.ALL}
                row['pred']['local.template'] = (row['label']+1)%8
        with patch.object(stats,'DRAWS',10):
            held = stats.summarize(rows)
        self.assertEqual(held['subsets']['all']['local_aligned_minus']['local.template']['net'],held['matched'])
        self.assertEqual(held[stats.DID],100.)
        self.assertFalse(held['joint_signal'])
        row = next(r for r in rows if r['pred'] and not r['permutable_edges'])
        row['movement'][0][0] += 1
        with self.assertRaisesRegex(ValueError,'Unpermutable'):
            stats.verify(rows)

    @contextmanager
    def experiment(self):
        f = self.f
        current = {r['sample_id']:r for r in self.archive}
        rng = torch.Generator().manual_seed(19)
        class Graphs:
            reads = len(f.rows)
            def __init__(self, repo, rows, wanted):
                self.samples = {}
                for sid in wanted:
                    graph = chain(current[sid]['windows']+1,rng)
                    graph.sample_id = sid
                    self.samples[sid] = graph
        with f.mocked(), patch.object(run,'TrainingSample',Graphs), \
                patch.object(run,'read_previous',return_value=(f.audit,self.archive)), \
                patch.object(run,'packet_encoder',return_value=self.encoder), patch.object(stats,'DRAWS',10):
            yield

    def test_full_readback_and_modified_files(self):
        with self.experiment():
            files = run.compute(Path('.'),'test')
            launch.verify(MemoryView(files),files,'test')
            bad = dict(files)
            bad['report.md'] += b'?'
            with self.assertRaisesRegex(ValueError,'bytes differ'):
                launch.verify(MemoryView(bad),files,'test')
            with self.assertRaisesRegex(ValueError,'lineage'):
                launch.verify(MemoryView(bad),bad,'test')

    def test_publish_marker_and_interruption(self):
        with self.experiment(), tempfile.TemporaryDirectory(dir=Path.cwd()) as folder, ExitStack() as stack:
            repo = Path(folder)
            (repo/'tmp').mkdir()
            files = run.compute(repo,'test')
            snapshots = {}
            def publish(code,working,logs,env,remote,stage,*,output_name):
                snapshots[stage] = MemoryView({p.relative_to(logs.parent).as_posix():p.read_bytes()
                                              for p in logs.parent.rglob('*') if p.is_file()})
                return stage
            def replay(cmd,**kw):
                self.assertEqual(Path(cmd[3]),Path(run.__file__).resolve())
                dest = Path(cmd[-1])
                dest.mkdir()
                for name,payload in files.items():
                    (dest/name).write_bytes(payload)
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(driver,'lfs_environment',return_value=os.environ.copy()))
            stack.enter_context(patch.object(driver,'publish_snapshot',side_effect=publish))
            stack.enter_context(patch.object(driver.subprocess,'check_output',return_value='local'))
            stack.enter_context(patch.object(driver.subprocess,'run',side_effect=replay))
            stack.enter_context(patch.object(run,'snapshot',side_effect=lambda r,o,h,d,n:snapshots[h]))
            stack.enter_context(patch('builtins.print'))
            job = stack.enter_context(patch.object(run,'compute',return_value=dict(files)))
            driver.execute(repo,'test',run,launch.verify)
            self.assertTrue(snapshots['receipt'].json(run.RECEIPT)['passed'])
            driver.execute(repo,'test',run,launch.verify)
            self.assertEqual(job.call_count,1)
            job.side_effect = InterruptedError('example')
            with self.assertRaises(InterruptedError):
                driver.execute(repo,'stop',run,launch.verify)
            self.assertFalse(snapshots['failed'].json('failure.json')['passed'])
            self.assertEqual(json.loads((repo/'outputs'/run.OUT/run.RECEIPT).read_bytes())['source_commit'],'test')


if __name__ == '__main__':
    unittest.main()
