"""Synthetic N preflight contract. No external reads, publication, neural model or optimizer."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import flow_structure_preflight as run
from flow_structure_preflight import s, stats
import launch_flow_structure_preflight as launch
from test_flow_edge_deviation import MemoryView


def synthetic():
    ids, groups, y, lengths, edges, observations = [], [], [], [], [], []
    seq = 0
    for f in (0, 3, 4):
        for length in range(20):
            for i in range(8):
                seq += 1
                while s.b.fold(str(seq)) != f:
                    seq += 1
                ids.append('id'+str(seq))
                groups.append(str(seq))
                y.append(i)
                lengths.append(length)
                observations.append(SimpleNamespace(nodes=length+1, links=length,
                                    direction='0'*(length+1), ip_sums=(length*10., 0.)))
                for t in range(length):
                    edges.append([1, 0, 0, 0, .2*(i+t+f), (i % 2)*(-1)**t, int(t < length-1)])
    n, meta = torch.tensor(lengths), torch.tensor(edges, dtype=torch.float32)
    flow = torch.randn(len(n), 82, dtype=torch.double, generator=torch.Generator().manual_seed(42))
    flow[:, 1], flow[:, 2], flow[:, 4], flow[:, 5] = n+1, n*10, 0, 0
    complete = torch.ones_like(n, dtype=torch.bool)
    folds, mapping, plan = run.history.edge.partition(ids, groups, n, complete)
    inputs = (ids, groups, y, folds, mapping, plan, *s.b.behavior(meta, n, complete))
    archive = []
    for i in torch.where(folds == 4)[0].tolist():
        d = int(mapping[i])
        archive.append(dict(sample_id=ids[i], group_id=groups[i], label=y[i], windows=lengths[i],
                            complete=True, seen=False, pred={} if d >= 0 else None,
                            donor=ids[d] if d >= 0 else None,
                            expected=[1. if ok else None for ok in inputs[-1][i]]))
    counts = run.split_counts(np.asarray(y), n.numpy(), folds.numpy())
    summary = dict(splits=plan, coverage={name: {k: dict(windows_0_to_19=t['windows'])
                    for k, t in block.items()} for name, block in counts.items()})
    old = dict(flow_sha256=run.sha(flow.numpy().tobytes()), metadata_sha256=run.sha(meta.numpy().tobytes()))
    data = old, dict(relation_in_degrees={}), archive, summary, archive, list(zip(ids, groups, y)), n, meta
    return SimpleNamespace(inputs=inputs, n=n, meta=meta, flow=flow, data=data,
                           complete=complete, trace=observations, counts=counts)


class Structure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.t = synthetic()

    def test_empirical_projection_against_product_with_duplicates(self):
        x = torch.tensor([[-2, 0], [2, 1], [2, 3]], dtype=torch.double)
        u = torch.tensor([[-1, -2], [.5, 2], [4, 2]], dtype=torch.double)
        expected = (x[:, None]-u[None]).abs()
        self.assertTrue(torch.allclose(s.mean_distance(u, x), expected.mean(1)))
        aligned = expected.diagonal(dim1=0, dim2=1).T
        additive = expected.mean(0)[None]+expected.mean(1)[:, None]-expected.mean((0, 1))
        residual = expected-additive
        self.assertLess(float(residual.mean(0).abs().max()), 1e-12)
        self.assertLess(float(residual.mean(1).abs().max()), 1e-12)
        perm = torch.tensor([1, 2, 0])
        a, h, mismatch = s.decompose(x, u, x, u, perm)
        self.assertTrue(torch.allclose(h, aligned))
        self.assertTrue(torch.allclose(a, additive[range(3), range(3)]))
        self.assertTrue(torch.allclose(mismatch, a+residual[range(3), perm]))
        self.assertFalse(torch.equal(mismatch, h))
        self.assertTrue(torch.allclose(s.decompose(x, u, x, u, torch.arange(3))[2], h))

    def test_only_interaction_has_nonzero_mixed_difference(self):
        p = torch.tensor([[0.], [0.], [1.], [1.]], dtype=torch.double)
        u = torch.tensor([[0.], [1.], [0.], [1.]], dtype=torch.double)
        a, h, _ = s.decompose(p, u, p, u, torch.arange(4))
        def diff(z):
            return float(z[0]-z[1]-z[2]+z[3])
        self.assertEqual(diff(a), 0)
        self.assertEqual(diff(h), -2)

    def test_reference_ignores_receiver_distributions(self):
        f = torch.arange(6., dtype=torch.double)[:, None]
        mask = f[:, 0] < 3
        p = (f-1).square()
        mu, prior = s.predict_behavior(f, p, mask)
        f[-1], p[~mask] = -200, 777
        other, other_prior = s.predict_behavior(f, p, mask)
        self.assertTrue(torch.equal(prior, other_prior))
        self.assertTrue(torch.equal(mu[:-1], other[:-1]))

    def test_time_boundaries_and_separate_keys(self):
        v = torch.tensor([0, np.log(2)-.01, np.log(2), np.log(4), 33.], dtype=torch.float32)
        self.assertEqual(s.buckets(v).tolist(), [0, 0, 1, 2, 16])
        x = torch.zeros(5, 7)
        x[:, 0] = 1
        x[:, 4] = torch.tensor([.01, .02, .01, .03, .03])
        x[-1, 5] = 1
        a, b, c = s.strata(x, torch.ones(5, dtype=torch.long), torch.tensor([3, 3, 4, 4, 4]), [1, 3])
        self.assertTrue(a['mixed_B'] and b['mixed_B'] and not c['mixed_B'])
        self.assertEqual(a['key'][0], b['key'][0])
        self.assertNotEqual(b['key'][0], c['key'][0])
        self.assertNotEqual(a['key'][1], b['key'][1])
        self.assertEqual(a['key'][2], b['key'][2])
        self.assertEqual(b['seen'], [2, 0, 2, 0, 2])
        self.assertEqual(c['seen'], [0, 0, 2, 0, 0])

    def test_same_length_donors_and_impossible_rotation(self):
        ids, groups, _, folds, old = self.t.inputs[:5]
        new = s.partners(ids, groups, self.t.n, folds)
        self.assertTrue(torch.equal(old, torch.where(self.t.n == 1, -1, new)))
        with self.assertRaisesRegex(ValueError, 'donor'):
            s.partners(['a', 'b'], ['a', 'a'], torch.tensor([1, 1]), torch.tensor([4, 4]))

    def test_off_and_coarse_exposures_do_not_depend_on_hidden_precision(self):
        t = self.t
        ids, groups, y, folds = t.inputs[:4]
        mapping = s.partners(ids, groups, t.n, folds)
        labels_b = torch.tensor(y)[(folds == 3) & (t.n == 1)]
        def probe(f, x, mode):
            return s.probe(f, t.n, x, folds, mapping, True, mode, labels_b)[1]
        raw, changed = t.meta.clone(), t.meta.clone()
        raw[:, 4], changed[:, 4] = .1, .5
        f = t.flow.clone()
        f[:, [0, 3, 20, 48]] += 3000.
        for mode in ('minimal', 'off', 'coarse'):
            self.assertTrue(torch.equal(probe(t.flow, raw, mode), probe(f, changed, mode)))
        self.assertTrue(torch.equal(probe(f, changed, 'off'), probe(f, t.meta, 'off')))
        self.assertFalse(torch.equal(probe(f, changed, 'exact'), probe(f, t.meta, 'exact')))
        with self.assertRaisesRegex(ValueError, 'target size'):
            s.probe(f, t.n, changed, folds, mapping, True, 'off', torch.tensor(y))

    def test_auc_ties_and_weighting(self):
        y = np.array([1, 3, 1, 1, 3, 3])
        margin = np.tile(np.array([1., 0., 0., 0., 1., 2.])[:, None], (1, 7))
        groups = list('abcdef')
        r = stats.conditional(y, margin, [0, 0, 1, 1, 1, 1], groups)
        self.assertEqual((r['strata'], r['pairs'], r['balanced']['N5'], r['weighted']['N5']),
                         (2, 5, .5, .2))
        r = stats.conditional(y, margin, list(range(6)), groups)
        self.assertIsNone(r['balanced'])
        self.assertIsNone(r['largest_share'])
        margin *= s.TIE/4.
        r = stats.conditional(y, margin, [0]*6, groups, True)
        self.assertEqual(r['balanced']['N1'], .5)
        self.assertIsNone(r['interval'])

    def test_mismatch_and_time_replay_are_not_rescue_rules(self):
        def decision(a, b):
            return stats.decision(dict(auc=dict(structure=dict(strata=1,
                gap={k: a for k in (*stats.PRIMARY, 'N5-N3', 'N5-N2')})),
                paired={k: dict(delta_pp=b if k == 'N5-N6' else .01)
                        for k in (*stats.PRIMARY, 'N5-N3', 'N5-N2')}))['signal']
        self.assertTrue(decision(.0001, .0001))
        self.assertFalse(decision(0., .001))
        self.assertFalse(decision(.001, -.01))
        self.assertIsNone(stats.decision(None))

    def test_source_mismatch_stops(self):
        t = self.t
        x = t.flow.clone()
        x[0, 2] += 1.
        with self.assertRaisesRegex(ValueError, 'bytes'):
            run.verify_columns(t.trace, x, t.n)
        view = MemoryView({run.RECEIPT: b'{}'})
        with patch.object(run, 'snapshot', return_value=view):
            with self.assertRaisesRegex(ValueError, 'receipt'):
                run.previous(Path('.'))

    @contextmanager
    def example(self):
        t = self.t
        with ExitStack() as stack:
            for obj, k, value in ((stats, 'DRAWS', 12), (run, 'SIZES', dict(A=160, B=160, C=160)),
                                  (run, 'COUNTS', dict(multi=(144, 144), single=(8, 8))),
                                  (launch, 'MATCHED', 152), (launch.driver, 'TRAIN', 480),
                                  (launch.driver, 'HELD', 160)):
                stack.enter_context(patch.object(obj, k, value))
            graphs = SimpleNamespace(trace=t.trace, reads=480)
            for obj, k, value in ((run, 'load_cache', t.data), (run.history, 'identity', t.inputs),
                                  (run.prior.trace, 'Graphs', graphs),
                                  (run.first, 'original', (t.flow, t.complete, {}))):
                stack.enter_context(patch.object(obj, k, return_value=value))
            stack.enter_context(patch('builtins.print'))
            files = run.compute(Path('.'), 'sim')
            rows = [json.loads(r) for r in gzip.decompress(files['held_train.jsonl.gz']).splitlines()]
            held = json.loads(files['summary.json'])['held']
            cache = dict(protocol=run.LOCK, prior_receipt_sha256=run.RECEIPT_SHA,
                         metadata_sha256=t.data[0]['metadata_sha256'],
                         flow_sha256_expected=t.data[0]['flow_sha256'], c_scope_sha256=run.scope_hash(rows),
                         splits=t.inputs[5], C=t.counts['C']['all'], recon_C=t.counts['C']['Recon'],
                         multi_overlaps=held['overlap']['multi'],
                         C_support={'nine': dict(rows=8, mixed_strata=1, web=1, recon=1, pairs=1, largest=1)})
            stack.enter_context(patch.object(Path, 'read_bytes', return_value=run.dump(cache)))
            yield files, rows

    def test_determinism_and_foreign_key_rejection(self):
        with self.example() as (files, rows):
            self.assertEqual(files, run.compute(Path('.'), 'sim'))
            self.assertTrue(all(r['pred'] is None for r in rows if not r['windows']))
            bad = deepcopy(rows)
            next(r for r in bad if r['windows'] == 1)['donor'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'donor'):
                stats.validate(bad)
            bad = deepcopy(rows)
            bad[0]['pred'] = {}
            with self.assertRaisesRegex(ValueError, 'zero-edge'):
                stats.validate(bad)

    def test_c_labels_are_not_inputs(self):
        with self.example() as (files, rows):
            t = self.t
            ids, groups, y, folds = t.inputs[:4]
            mapping = s.partners(ids, groups, t.n, folds)
            changed = deepcopy(rows)
            for r in changed:
                r['label'] = (r['label']+1) % 8
            run.diagnose(t.flow, t.n, t.meta, folds, mapping, torch.tensor(y)[folds == 3], changed)
            self.assertEqual([r['pred'] for r in rows], [r['pred'] for r in changed])
            self.assertEqual([r['margin'] for r in rows], [r['margin'] for r in changed])

    def test_readback_recount_receipt_and_tamper_rejection(self):
        with self.example() as (files, rows):
            launch.verify(MemoryView(files), files, 'sim')
            seal = dict(passed=True, recomputed=True, source_commit='sim', protocol=run.LOCK,
                        prior_results=run.REF, train_graphs_per_pass=480, passes=2, held_training_rows=160,
                        matched_diagnostic_rows=152, model_updates=0, formal_predictions_changed=0,
                        validation_reads=0, test_reads=0, automatic_training=False,
                        sha256={k: run.sha(files[k]) for k in files})
            files[run.RECEIPT] = run.dump(seal)
            launch.verify(MemoryView(files), files, 'sim')
            seal['test_reads'] = 1
            files[run.RECEIPT] = run.dump(seal)
            with self.assertRaisesRegex(ValueError, 'Receipt'):
                launch.verify(MemoryView(files), files, 'sim')
            files['summary.json'] += b' '
            with self.assertRaisesRegex(ValueError, 'hash'):
                launch.verify(MemoryView(files), files, 'sim')


if __name__ == '__main__':
    unittest.main()
