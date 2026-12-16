"""Local tests only. No server access, graph archives, external publication or model updates."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_flow_behavior_preflight import small
from xgnid import flow_behavior as old, flow_edge_deviation as edge
import flow_edge_deviation as run
import flow_edge_diagnostics as stats
import launch_flow_edge_deviation as launcher


class MemoryView:
    def __init__(self, files):
        self.files = dict(files)

    def data(self, k):
        return self.files[k]

    def json(self, k):
        return json.loads(self.files[k])


class Fixture:
    def __init__(self):
        ids, groups, labels, f, n, meta, c = small()
        self.rows = list(zip(ids, groups, labels))
        self.n, self.meta, self.flow, self.complete = n, meta, f, c
        self.prior, self.plan = old.analyze(ids, groups, labels, f, n, meta, c)
        self.audit = dict(flow_sha256=run.sha(f.numpy().tobytes()), metadata_sha256=run.sha(meta.numpy().tobytes()))
        self.ref = dict(plan=self.plan, relation_in_degrees={},
                        coverage=run.v1.full_coverage(n, c, labels, self.target()))
        self.inputs = ids, groups, labels, *edge.partition(ids, groups, n, c), *old.behavior(meta, n, c)

    def target(self):
        a,b,_ = old.behavior(self.meta, self.n, self.complete)
        return a-b

    def diagnose(self):
        return run.diagnose(self.flow, self.n, self.meta, self.complete, self.inputs,
                            self.prior, self.plan['single_columns'])

    @contextmanager
    def mocked(self):
        fixture = self
        class Graphs:
            reads = len(fixture.rows)
        with ExitStack() as stack:
            for obj, name, val in ((launcher, 'TRAIN', len(self.rows)), (launcher, 'HELD', len(self.prior)),
                                   (launcher, 'MATCHED', self.plan['splits']['C']['matched'])):
                stack.enter_context(patch.object(obj, name, val))
            for obj, name, val in ((run, 'previous', (self.audit, self.ref, self.prior)),
                                    (run.v1, 'read_train', (self.rows, self.n, self.meta)),
                                    (run.v1.inp, 'TrainingGraphs', Graphs()),
                                    (run.v1, 'original', (self.flow, self.complete, {}))):
                stack.enter_context(patch.object(obj, name, return_value=val))
            with patch.object(run, 'identity', return_value=self.inputs):
                yield


class Positions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.data = Fixture()

    def test_position_expectation_by_enumeration(self):
        for m in range(3, 7):
            x = torch.tensor([[0,1,0,2,2,8],[3,3,3,3,3,3]], dtype=torch.float64)[:, :m]
            for fixed in (False, True):
                order = [[0]*int(fixed)+list(v) for v in itertools.permutations(range(int(fixed), m))]
                empirical = x[:, order].diff(dim=-1).abs().mean(1)
                obs, ref = edge.local_reference(x, fixed)
                torch.testing.assert_close(obs, x.diff(dim=1).abs())
                torch.testing.assert_close(ref, empirical, atol=1e-12, rtol=1e-12)
                torch.testing.assert_close(ref.mean(1), old.expectation(x, fixed)[1])

    def test_masked_timing_and_disconnected(self):
        f = self.data
        for n, idx, block in edge.blocks(f.meta, f.n, f.complete):
            out = list(edge.channels(block))
            self.assertEqual(len(out), 2 if n == 2 else 3)
            if n > 2:
                self.assertEqual(out[2][1], 1)
                torch.testing.assert_close(out[2][2], block[:, :, 4].diff(dim=1).abs())
            bad = block.clone()
            bad[0, 0, 6] = 0
            with self.assertRaisesRegex(ValueError, 'Broken'):
                list(edge.channels(bad))
        mask = f.complete & (f.n != 3)
        self.assertEqual([n for n,_,_ in edge.blocks(f.meta,f.n,mask)], [2,4])
        records,_ = f.diagnose()
        for r in records:
            if r['windows'] < 2:
                self.assertIsNone(r['values'])
                self.assertIsNone(r['pred'])
            elif r['windows'] == 2:
                self.assertIsNone(r['values'][2])

    def test_same_global_mean_different_position(self):
        d = torch.tensor([[0.,1.,0.,0.],[0.,0.,1.,0.]], dtype=torch.double)
        obs, baseline = edge.local_reference(d, True)
        x = obs-baseline
        torch.testing.assert_close(x.mean(1)[0], x.mean(1)[1])
        torch.testing.assert_close(edge.centered(x-.4), edge.centered(x))
        shape = edge.centered(x[:1])
        self.assertGreater(float((x[0]-x[1]).abs().max()), .9)
        scores = (x-x.mean(1,keepdim=True)-shape).abs().mean(1)
        self.assertLess(float(scores[0]), edge.TOL)
        self.assertGreater(float(scores[1]), .5)
        # Same observed bag and forecast bag, two different alignments.
        z = torch.tensor([[1.,-1.,0.],[0.,-1.,1.]],dtype=torch.double)
        broadcast, template, swap, reverse, true = edge.profiles(
            torch.zeros(1,3), z, torch.tensor([1,0]))
        torch.testing.assert_close(true, z)
        torch.testing.assert_close(swap, reverse)
        self.assertTrue(torch.equal(true.sort(1).values, reverse.sort(1).values))
        self.assertTrue(((z-reverse).abs().mean(1) > .6).all())
        self.assertTrue(torch.equal(broadcast, template.double()))

    def test_future_targets_never_fit_and_shape_is_centered(self):
        f = self.data
        w = torch.randn(82,128,dtype=torch.double,generator=torch.Generator().manual_seed(42))
        fit = f.inputs[3] < 3
        z = edge.centered(f.flow[:, :5])
        m,delta = edge.fit_positions(f.flow,z,fit,w)
        self.assertLess(float(delta.mean(1).abs().max()), edge.TOL)
        altered = z.clone()
        altered[~fit,1] += 1000
        m2,d2 = edge.fit_positions(f.flow,altered,fit,w)
        self.assertTrue(torch.equal(m,m2) and torch.equal(delta,d2))
        with self.assertRaisesRegex(ValueError,'Missing position fit'):
            edge.fit_positions(f.flow,z,fit & False,w)
        dirty = f.flow.clone()
        dirty[~fit] += 1234
        mp,dp = edge.fit_positions(dirty,z,fit,w)
        self.assertTrue(torch.equal(mp,m) and torch.equal(dp[fit],delta[fit]))

    def test_held_label_cannot_change_prediction(self):
        f = self.data
        original, checks = f.diagnose()
        new_labels = [(int(y)+1)%8 if f.inputs[3][i] != 3 else y for i,y in enumerate(f.inputs[2])]
        archive = deepcopy(f.prior)
        for row in archive:
            row['label'] = (row['label']+1)%8
        alternate, changed = run.diagnose(f.flow, f.n, f.meta, f.complete,
            (*f.inputs[:2],new_labels,*f.inputs[3:]), archive, f.plan['single_columns'])
        for a,b in zip(original,alternate):
            self.assertNotEqual(a.pop('label'), b.pop('label'))
            self.assertEqual(a,b)
        self.assertEqual(checks,changed)
        self.assertLess(max(checks['max_abs_error'].values()),edge.TOL)

    def test_wrong_source_and_donor_fail_closed(self):
        f = self.data
        archive = deepcopy(f.prior)
        row = next(r for r in archive if r['donor'] is not None)
        row['expected'][0] += .5
        with self.assertRaisesRegex(ValueError,'expected error'):
            run.replay_reference(f.flow,f.n,f.complete,f.inputs,archive,f.plan['single_columns'])
        records,_ = f.diagnose()
        bad = next(r for r in records if r['pred'])
        bad['donor'] = bad['sample_id']
        with self.assertRaisesRegex(ValueError,'donor drift'):
            stats.verify(records)
        altered = f.meta.clone()
        altered[0, 5] += 10
        with self.assertRaisesRegex(ValueError, 'Metadata'):
            run.identity(f.rows, f.n, altered, f.complete, f.audit, f.ref)

    def test_recount_and_paired_differences(self):
        records,_ = self.data.diagnose()
        s = stats.summarize(records)
        self.assertEqual(s,stats.summarize(json.loads(run.dump(records))))
        for row in records:
            if row['pred']:
                row['pred'] = {name:row['label'] for name in edge.ARMS}
                row['pred']['reverse'] = (row['label']+1)%8
        summary = stats.summarize(records)
        self.assertEqual(summary['subsets']['all']['aligned_minus']['reverse']['net'],summary['matched'])
        self.assertEqual(summary['intervals']['macro_aligned_minus_pp']['swap'],[0.,0.])
        self.assertGreater(summary['intervals']['macro_aligned_minus_pp']['reverse'][0],80.)

    def test_round_trip_and_tampering(self):
        f = self.data
        with f.mocked():
            payload = run.compute(Path('.'),'synthetic')
            launcher.verify(MemoryView(payload),payload,'synthetic')
            bad = dict(payload)
            bad['report.md'] += b'!'
            with self.assertRaisesRegex(ValueError,'bytes differ'):
                launcher.verify(MemoryView(bad),payload,'synthetic')
            with self.assertRaisesRegex(ValueError,'lineage'):
                launcher.verify(MemoryView(bad),bad,'synthetic')

    def test_publish_recompute_duplicate_and_failure(self):
        with self.data.mocked(), tempfile.TemporaryDirectory(dir=Path.cwd()) as temp, ExitStack() as stack:
            repo = Path(temp)
            (repo/'tmp').mkdir()
            payload = run.compute(repo, 'synthetic')
            snapshots = {}
            def publish(code, working, logs, env, remote, stage, *, output_name):
                snapshots[stage] = MemoryView({p.relative_to(logs.parent).as_posix():p.read_bytes()
                                               for p in logs.parent.rglob('*') if p.is_file()})
                return stage
            def replay(cmd, **kwargs):
                folder = Path(cmd[-1])
                folder.mkdir()
                for k,v in payload.items():
                    (folder/k).write_bytes(v)
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(launcher, 'lfs_environment', return_value=os.environ.copy()))
            stack.enter_context(patch.object(launcher.subprocess, 'check_output', return_value='local'))
            stack.enter_context(patch.object(launcher.subprocess, 'run', side_effect=replay))
            stack.enter_context(patch.object(launcher, 'publish_snapshot', side_effect=publish))
            stack.enter_context(patch.object(run, 'snapshot', side_effect=lambda repo, remote, rev, d, files: snapshots[rev]))
            mock = stack.enter_context(patch.object(run, 'compute', return_value=dict(payload)))
            stack.enter_context(patch('builtins.print'))
            launcher.execute(repo, 'synthetic')
            self.assertTrue(snapshots['receipt'].json(run.RECEIPT)['passed'])
            launcher.execute(repo, 'synthetic')
            self.assertEqual(mock.call_count, 1)
            mock.side_effect = InterruptedError('Simulated stop')
            with self.assertRaises(InterruptedError):
                launcher.execute(repo, 'second')
            self.assertFalse(snapshots['failed'].json('failure.json')['passed'])
            self.assertTrue((repo/'outputs'/run.OUT/run.RECEIPT).is_file())


if __name__ == '__main__':
    unittest.main()
