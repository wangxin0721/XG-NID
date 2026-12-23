"""No data access. Synthetic tests for message, integration, records and launcher."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Batch

import directional_loo_checks as c
import directional_loo_preflight as run
import directional_loo_stats as stats
from directional_loo_observe import inspect_batch, swap_far
import launch_directional_loo as launcher
from xgnid.directional_loo import (DirectionalLOO, MODES, encode_original, extras, local_inputs,
                                   reduce_slots, through_ordered)
from xgnid.transition_pair_shuffle import PairFusion

torch.set_num_threads(1)


def models():
    enc = run.OperatorClassifier('GAT', seed=42)
    base = run.JointCrossLayerQueryClassifier(enc.flow_encoder, enc.packet_encoder, enc.fusion, 'flow')
    head = PairFusion(enc.fusion, 'pair_true', 42)
    with torch.no_grad():
        head.readout.output.weight.copy_(torch.randn(64,16,generator=torch.Generator().manual_seed(71))*.03)
    return base.requires_grad_(False).eval(), head.requires_grad_(False).eval()


def local(n=6):
    return local_inputs(Batch.from_data_list([c.toy(n)]))


class Messages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = DirectionalLOO(False)

    def test_all_deletions(self):
        r = c.deletion630(self.net)
        self.assertEqual(r['perturbations'], 630)
        self.assertLessEqual(r['max_error'], 1e-10)

    def test_local_sender_jacobian(self):
        t = local(6)
        x = t.x.clone().requires_grad_()
        slots = reduce_slots(t, self.net.sender(x).tanh())
        for k in (0,1):
            grad = torch.autograd.grad(slots.learned[0,k].sum(), x, retain_graph=True)[0]
            self.assertEqual(c.peak(grad[0]), 0)
            self.assertGreater(c.peak(grad[2-k]), 0)
            self.assertEqual(c.peak(grad[k+1]), 0)

    def test_single_bypass_including_all_modes(self):
        for k in MODES:
            self.assertEqual(c.peak(self.net(local(1), k)), 0)

    def test_single_direction_and_two_packet_equivalences(self):
        for pattern in ('same','reverse','mixed'):
            t = local_inputs(Batch.from_data_list([c.toy(2, pattern)]))
            m = self.net(t)
            self.assertTrue(torch.equal(m, self.net(t,'adjacent')))
            self.assertTrue(torch.equal(m, self.net(t,'rebuild')))
            self.assertEqual(torch.equal(m, self.net(t,'Z4')), pattern != 'mixed')

    def test_empty_observed_zero_and_truncated(self):
        g = c.toy(3)
        g[c.FP].edge_attr[2,3] = 2000
        t = local_inputs(Batch.from_data_list([g]))
        self.assertEqual(t.x[0,3:].sum(), 0)
        self.assertEqual(t.x[1,3:5].tolist(), [1.,1.])
        self.assertAlmostEqual(float(t.x[2,4:].sum()), 1., places=6)

    def test_reject_invalid_required_inputs(self):
        for name, i, j, value in [('packet',0,2,1),('packet',1,0,-1),('packet',1,0,float('nan')),
                ('flow',0,1,29),(c.FP,0,0,2),(c.FP,1,3,float('nan')),(c.FP,1,2,1.5)]:
            g = c.toy(4)
            x = g[name].x if isinstance(name,str) else g[name].edge_attr
            x[i,j] = value
            with self.assertRaises(ValueError):
                local_inputs(Batch.from_data_list([g]))
        g = c.toy(3)
        g[c.FP].edge_index[1,0] = 1
        with self.assertRaises(ValueError):
            local_inputs(Batch.from_data_list([g]))

    def test_unavailable_optional_fields(self):
        t = local()
        a = self.net(t)
        self.assertFalse(torch.equal(a, self.net(t,'opposite')))
        t.flow[0,42] = 55
        self.assertFalse(extras(t)[1][0,1])
        self.assertTrue(torch.equal(a[t.d == 0], self.net(t,'opposite')[t.d == 0]))
        for p in (0,1):
            t.flow[0,77:] = p
            self.assertTrue(torch.equal(a, self.net(t,'extra')))

    def test_never_use_rolling_time_or_rare_flags(self):
        t = local()
        before = {k:self.net(t,k) for k in MODES}
        t.flow[0,[0,3,18,33,41,46,47,62,74,75]] += 1.e6
        for k in MODES:
            self.assertTrue(torch.equal(before[k], self.net(t,k)))

    def test_permuted_containment_order(self):
        g = c.toy(8)
        g[c.FP].edge_index = g[c.FP].edge_index.flip(1)
        g[c.FP].edge_attr = g[c.FP].edge_attr.flip(0)
        self.assertTrue(torch.equal(local(8).x, local_inputs(Batch.from_data_list([g])).x))

    def test_fixed_undirected_total_and_identical_local_neighborhood(self):
        t = local(9)
        v, ok = swap_far(t, torch.tensor([9]))
        self.assertTrue(ok.all())
        for k in ('adjacent','Z2','Z4','local'):
            self.assertTrue(torch.equal(self.net(v,k)[:3], self.net(t,k)[:3]))
        self.assertFalse(torch.equal(self.net(v)[:3], self.net(t)[:3]))

    def test_no_cross_flow_context(self):
        t = local_inputs(Batch.from_data_list([c.toy(5), c.toy(4)]))
        x = t.x.clone()
        x[5:] += 1
        for k in MODES:
            self.assertTrue(torch.equal(self.net(t,k)[:5], self.net(t._replace(x=x),k)[:5]))


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base, cls.head = models()
        cls.batch = c.synthetic_batch()
        cls.net = DirectionalLOO(False)

    def test_actual_gradient_paths_and_hook_removal(self):
        r = c.gradients(self.base, self.head, self.batch)
        self.assertTrue(r['paths_live'])
        self.assertEqual(r['modes']['zero']['nonzero'], 1024)
        self.assertTrue(all(not m._forward_hooks for m in self.head.modules()))

    def test_real_readout_and_control_paths(self):
        t, maxima = inspect_batch(self.base, self.head, self.net, self.batch)
        self.assertEqual(set(stats.COLUMNS)-set(stats.META), set(t))
        self.assertGreater(sum(t['remote_Z5_pair']), 0)
        self.assertGreater(sum(t['swap_Z5_pair']), 0)
        self.assertEqual(maxima['linear_identity'], 0)
        self.assertGreater(maxima['product_mixed'], 1e-5)
        self.assertEqual(sum(t['vs_rebuild']), 0)

    def test_link_only_is_independent_of_flow_input(self):
        x = self.batch.clone()
        x['flow'].x += 10
        for cut in (True, False):
            a = encode_original(self.base, self.batch, cut)
            b = encode_original(self.base, x, cut)
            self.assertEqual(torch.equal(a.h2,b.h2), cut)

    def test_continuity_and_singleton_only(self):
        for n in (1,2,3):
            b = Batch.from_data_list([c.toy(n)])
            m,_ = inspect_batch(self.base,self.head,self.net,b)
            self.assertLessEqual(m['Z5_pair'][0],max(0,n-2))
        t = local(4)
        b = Batch.from_data_list([c.toy(4)])
        i,j,x,n = c.chronological(b)
        j[0] = 2
        r = through_ordered(self.base,self.head,encode_original(self.base,b),t,(i,j,x,n),self.net(t))
        self.assertEqual(len(r.context),1)

    def test_persistent_checkpoint_reuse(self):
        with tempfile.TemporaryDirectory() as root:
            args = Path(root), 'revision', 7, self.batch, self.base, self.head, self.net
            batch = self.batch.clone()
            batch.sample_id = list(range(batch.num_graphs))
            args = (*args[:3],batch,*args[4:])
            first = run.block_result(*args)
            directory = Path(root)/'blocks1'
            cached = run.block_result(directory, *args[1:])
            partial = launcher.interrupted_counts(Path(root))
            self.assertEqual(partial['1']['rows'], batch.num_graphs)
            self.assertEqual(partial['1']['counts']['Z5_pair'], sum(cached[0]['Z5_pair']))
            self.assertEqual(partial['2']['rows'], 0)
            with patch.object(run,'inspect_batch',side_effect=AssertionError):
                self.assertEqual(first, run.block_result(*args))
                with self.assertRaises(AssertionError):
                    run.block_result(args[0],'changed',*args[2:])


class Records(unittest.TestCase):
    def test_exact_cross_group_support(self):
        gen = np.random.default_rng(42)
        p,x,g,y = gen.integers(0,5,(4,85))
        v,m = stats.variation(p,x,g,y)
        for j in range(len(x)):
            ok = (p == p[j]) & (g != g[j]) & (x != x[j])
            self.assertEqual(v[j],ok.any())
            self.assertEqual(m[j],(ok & (y != y[j])).any())

    def test_collision_counts_and_absent_denominator(self):
        a = stats.capacity([0,0,1,1,2],[1,1,1,2,2])
        self.assertEqual((a['mixed'],a['minority']), (2,2))
        self.assertIsNone(stats.ratio(0,0)['rate'])

    def test_aggregate_schema_and_deterministic_bytes(self):
        arrays = {k:np.zeros(3, dtype=int) for k in stats.COLUMNS}
        payload = stats.pack(arrays)
        self.assertEqual(payload, stats.pack(stats.unpack(payload)))
        with self.assertRaises(ValueError):
            stats.validate(stats.unpack(payload))
        with self.assertRaises(ValueError):
            stats.pack(dict(arrays, raw_payload=[1,2,3]))

    def test_full_size_recount_fixture(self):
        # Exercise the entire summary schema at the locked size. No fixture is published.
        n = np.repeat([1,2,16,17], [15191,26028,25361,41041])
        p = np.repeat([0,1,2],[64658,21323,21640])
        g = np.arange(len(n))
        g[:46] = 46
        t = dict.fromkeys(stats.COLUMNS,np.zeros(len(n),np.int64))
        t.update(n=n, part=p, group=g, label=np.repeat(np.arange(8),stats.COHORT),
                 filled=np.minimum(n,(n.cumsum()-568466).clip(min=0)), remote_support=(n>=6).astype(int))
        m = {'real':{'paths_live':False}, 'synthetic':{'paths_live':False}}
        s = stats.summarize(t,m)
        self.assertFalse(s['discuss_early_training'])
        self.assertEqual(s['panels']['all']['pair']['total'],970669)
        self.assertEqual(s['panels']['all']['structure']['hits'],92430)
        with self.assertRaises(ValueError):
            stats.validate(dict(t, h2=n))


    def test_complete_audit_rebuild(self):
        # A separate fixture exercises schema and byte consistency only.
        base, head = models()
        mechanics = run.synthetic(base, head, DirectionalLOO(False))
        mechanics.update(real=mechanics['synthetic'], maxima=mechanics['synthetic_maxima'],
                         topology=run.TOPOLOGY, payload=dict(empty=568466, packets=1170720, outside_nonzero=0),
                         frozen_equal=True, integer_exact=True, adjacent_two_equal=True, packet_rebuild_equal=True,
                         one_direction_equal=True, inclusive_reparameterization_equal=True, fixed_global_controls_equal=True)
        n = np.repeat([1,2,16,17], [15191,26028,25361,41041])
        data = dict.fromkeys(stats.COLUMNS,np.zeros(len(n), np.int64))
        data.update(n=n,part=np.repeat([0,1,2],[64658,21323,21640]),group=np.arange(len(n)).clip(min=46),
                    label=np.repeat(np.arange(8),stats.COHORT), remote_support=(n>=6).astype(int),
                    filled=np.minimum(n,(n.cumsum()-568466).clip(min=0)))
        files = run.build('1'*40, stats.pack(data), mechanics)
        launcher.validate(files,'1'*40)
        summary = json.loads(files['summary.json'])
        result = launcher.independent.recount(files[run.EVIDENCE], summary)
        self.assertEqual(result['flows'], 107621)
        summary['counts']['swap_Z5_pair'] = 1
        with self.assertRaises(ValueError):
            launcher.independent.recount(files[run.EVIDENCE], summary)
        files['report.md'] += b'changed'
        with self.assertRaises(ValueError):
            launcher.validate(files,'1'*40)


class Publication(unittest.TestCase):
    rev = '1'*40
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.repo = Path(work.name)
        (self.repo/'tmp').mkdir()

    def test_duplicate_lock_and_private_inventory(self):
        lock = launcher.FileLock(str(self.repo/'tmp'/(run.OUT+'.lock')),timeout=0)
        with lock, patch.object(launcher,'execute',side_effect=AssertionError):
            launcher.main(self.repo,self.rev)
        (self.repo/'tmp'/'extra.log').write_text('local')
        with self.assertRaises(ValueError):
            launcher.public_files(self.repo/'tmp', ['unknown'])

    def test_failure_resume_readback_and_completed_retry(self):
        snapshots = {}
        files = {k:b'{}' for k in launcher.RESULT}
        def publish(*args, output_name):
            folder = self.repo/'outputs'/output_name
            commit = str(len(snapshots)+2)*40
            snapshots[commit] = {p.relative_to(folder).as_posix():p.read_bytes()
                                 for p in folder.rglob('*') if p.is_file()}
            return commit
        def read(repo,commit,folder,items):
            self.assertEqual(items, snapshots[commit])
            return items
        with patch.object(launcher.independent,'recount',return_value={}), \
                patch.object(launcher,'publish_snapshot',side_effect=publish), \
                patch.object(launcher,'readback',side_effect=read), \
                patch.object(launcher,'validate'), patch.object(launcher,'lfs_environment',return_value=os.environ.copy()), \
                patch.object(launcher.subprocess,'check_output',return_value='local'), \
                patch.object(launcher,'compute_pass',side_effect=[files.copy(),InterruptedError(),
                    files.copy(),{k:files[k] for k in run.FILES}]):
            with self.assertRaises(InterruptedError):
                launcher.main(self.repo,self.rev)
            self.assertEqual(json.loads(snapshots['3'*40]['failure.json'])['stage'],'pass2')
            launcher.main(self.repo,self.rev)
            launcher.main(self.repo,self.rev)
        self.assertEqual(len(snapshots),3)
        self.assertEqual(snapshots['4'*40][run.RECEIPT],launcher.receipt(files,self.rev,'2'*40))

    def test_readback_tamper(self):
        class Altered:
            def data(self, key):
                return b'different'
        with patch.object(run,'snapshot',return_value=Altered()):
            with self.assertRaises(ValueError):
                launcher.readback(self.repo,'2'*40,run.OUT,{'audit.json':b'original'})

    def test_no_validation_or_training_in_config(self):
        cfg = run.configuration(self.rev)
        self.assertEqual(cfg['partitions'],['train'])
        self.assertEqual(set(cfg['inputs']), {'frozen_train_features.pt','pair_true/best.pt',
                                              'base_C.pt','train_oof.jsonl.gz'})
        self.assertTrue(all(cfg[k] == v for k,v in run.ZERO.items()))


if __name__ == '__main__':
    unittest.main()
