"""Independent algebra, label isolation, legacy replays and a synthetic two-pass smoke test."""
from contextlib import ExitStack, contextmanager
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import check_flow_context_source_cache as cachecheck
import flow_context_source_preflight as run
from flow_context_source_preflight import p, prior, stats
import launch_flow_context_source_preflight as launch
from test_flow_edge_deviation import MemoryView
from test_flow_structure_preflight import synthetic


class ContextSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.t = synthetic()

    def test_column_partition_and_source_checks(self):
        cfg = run.configuration('smoke')
        self.assertEqual([len(v) for v in p.COLS.values()], [32, 37, 34, 44, 60, 35, 82])
        self.assertEqual(sorted(p.REST+p.BASE), list(range(82)))
        for k in p.ADDED:
            self.assertEqual(p.COLS[k], p.BASE+p.BLOCK[k])
        self.assertEqual([cfg['column_names'][i] for i in (0, 18, 46, 66, 77)],
                         ['src2dst_duration_ms', 'bidirectional_min_piat_ms', 'packet_size_variation',
                          'Rolling_Duration_Destination', 'proto_1'])
        f = torch.zeros(3, 82)
        f[1:, 77], f[2, 78] = 1, 1
        f[1, 10], f[1, 46], f[1, 47] = 2, 1, 351
        f[2, 18], f[2, 46] = 2, 4
        result = p.field_checks(f)
        self.assertEqual(result['protocol'], dict(one_hot=1, zero=1, invalid=1))
        self.assertEqual(result['size_std_agree'], 2)
        self.assertEqual(result['rolling_request_over_350'], 1)
        self.assertEqual(result['interval_min_over_max'], 1)
        f[0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Flow82'):
            p.field_checks(f)

    def test_shape_is_a_permutation_or_entirely_missing(self):
        ids = list('abcdefghij')
        groups = list('aabbcccdde')
        keys = [1, 1, 1, 1, 2, 2, 2, 2, 3, None]
        d = p.shape_rotation(ids, groups, keys).tolist()
        self.assertEqual(sorted(d[:4]), list(range(4)))
        self.assertEqual(d[4:], [-1]*6)
        self.assertTrue(all(groups[i] != groups[d[i]] for i in range(4)))
        self.assertEqual(p.shape_rotation(ids, groups, keys).tolist(), d)

    def test_centered_interaction_and_channel_error(self):
        rng = torch.Generator().manual_seed(23)
        raw = torch.randn(9, 4, dtype=torch.double, generator=rng)
        x = torch.randn(9, 14, dtype=torch.double, generator=rng)
        a = torch.arange(9) < 5
        length = torch.tensor([1, 0, 3, 2])
        shape = torch.tensor([-1, -1, 3, 2])
        parts, mse, changed = p.length_block(x, raw, a, length, shape, 7)
        mu, m = p.s.predict_behavior(raw, x, a)
        v, u = x[~a], mu[~a]
        right = (x[a, None]-u).abs().mean(0)
        expected = (v-u[length]).abs()+right-right[length]
        self.assertTrue(torch.allclose(expected, parts[4]))
        self.assertTrue(torch.allclose(parts[5][2:], expected[2:]))
        self.assertFalse(torch.allclose(expected, (v-u[length]).abs()))
        self.assertTrue(torch.allclose(mse[:, 0, 0], ((v-m)**2).view(-1, 2, 7)[:, :, :4].mean((1, 2))))
        self.assertTrue(torch.allclose(mse[:, 1, 3], ((v-u)**2)[:, 6::7].mean(1)))
        self.assertFalse(changed[:2, 1].any())

    def test_constant_expectation_is_not_intervention_evidence(self):
        f = torch.zeros(5, 2, dtype=torch.double)
        v = torch.arange(30, dtype=torch.double).reshape(5, 6)
        d = torch.tensor([1, 0])
        parts, _, moved = p.length_block(v, f, torch.arange(5) < 3, d, d, 6)
        self.assertFalse(moved.any())
        self.assertTrue(torch.equal(parts[3], parts[5]))
        scores = dict(N5=.8, N4=.6, N6=.6, Len=.7, Shape=.6)
        t = dict(auc=dict(pairs=1, balanced=scores), metrics={k: dict(macro=v) for k, v in scores.items()},
                 changed_mu={'len_donor': 1, 'shape_donor': 0})
        self.assertFalse(stats.signal(t, t))
        t['changed_mu']['shape_donor'] = 1
        self.assertTrue(stats.signal(t, t))
        t['metrics']['Shape']['macro'] = .8
        self.assertFalse(stats.signal(t, t))
        self.assertIsNone(stats.signal(t, None))

    def test_same_weight_counterfactual_matches_explicit_B_fit(self):
        rng = torch.Generator().manual_seed(43)
        x = torch.randn(35, 4, dtype=torch.double, generator=rng)
        extra = torch.randn(35, 5, dtype=torch.double, generator=rng)
        fit = torch.arange(35) < 20
        y = torch.randn(20, 8, dtype=torch.double, generator=rng)
        new = extra+3
        scores = p.fixed_readout(x, (extra, new), fit, y)
        base = torch.cat([x, extra], 1)
        mean, scale = base[fit].mean(0), base[fit].std(0, unbiased=False)
        a = (base[fit]-mean)/scale
        rhs = a.T @ (y-y.mean(0))
        beta = torch.linalg.solve(a.T @ a+torch.eye(9, dtype=a.dtype)*len(a)*.001, rhs)
        for expected, features in zip(scores, [extra, new]):
            b = (torch.cat((x, features), 1)[~fit]-mean)/scale
            self.assertTrue(torch.allclose(expected, y.mean(0)+b @ beta, atol=1e-12, rtol=0))

    def test_joint_ties_are_measured_separately(self):
        rows = [dict(windows=2, label=l, scope=dict(key=[0])) for l in [1, 3, 3, 3, 3]]
        raw = torch.tensor([[1], [1], [2], [3], [4]])
        u = torch.tensor([[1], [1], [1], [3], [3]])
        margins = torch.tensor([0, 0, 1, 0, 1], dtype=torch.double)
        counts = p.collisions(rows, raw, u, margins)
        totals = stats.collision_total(list(counts.values()))
        self.assertEqual(totals['cells'], [1, 1, 1, 0, 0, 0, 0, 1])
        self.assertEqual(totals['mu']['tied'], 2)
        self.assertEqual(totals['score']['tied'], 2)

    def test_off_ignores_packet_time_and_unselected_flow_columns(self):
        t = self.t
        ids, groups, y, folds = t.inputs[:4]
        dl = p.s.partners(ids, groups, t.n, folds)
        ds = torch.full_like(dl, -1)
        fit = torch.tensor(y)[(folds == 3) & (t.n == 1)]
        def probe(flow, meta, mode, labels=fit):
            return p.probe(flow, t.n, meta, folds, dl, ds, True, mode, 'P1', labels)[1]
        f, x = t.flow.clone(), t.meta.clone()
        f[:, list(p.ADDED['P2'])] += 100
        x[:, 4] = 42
        self.assertTrue(torch.equal(probe(t.flow, t.meta, 'off'), probe(f, x, 'off')))
        self.assertFalse(torch.equal(probe(t.flow, t.meta, 'exact'), probe(f, x, 'exact')))
        with self.assertRaisesRegex(ValueError, 'B labels'):
            probe(f, x, 'off', torch.tensor(y))

    def test_reject_foreign_archive_and_replay_tamper(self):
        with patch.object(run, 'snapshot', return_value=MemoryView({run.RECEIPT: b'{}'})):
            with self.assertRaisesRegex(ValueError, 'receipt'):
                run.previous(Path('.'))
        rows = [dict(pred=dict(full=[1]*7), margin=dict(full=[.1]*7))]
        pred = torch.ones(1, 8, dtype=torch.long)
        gaps = torch.full((1, 8), .1, dtype=torch.double)
        pred[0, 3] = 2
        with self.assertRaisesRegex(ValueError, 'replay'):
            run.historical_check(rows, [0], 'full', pred, gaps)
        pred[0, 3] = 1
        gaps[0, 5] += 1.e-6
        with self.assertRaisesRegex(ValueError, 'replay'):
            run.historical_check(rows, [0], 'full', pred, gaps)

    def test_missing_shape_is_not_an_identity_intervention(self):
        t = self.t
        ids, groups, y, folds = t.inputs[:4]
        take = torch.where((folds == 4) & (t.n == 1))[0].tolist()
        rows = [dict(sample_id=ids[i], group_id=groups[i], label=y[i], windows=1, out={},
                     scope=dict(key=[int(j == 0)])) for j, i in enumerate(take)]
        dl = p.s.partners([r['sample_id'] for r in rows], [r['group_id'] for r in rows],
                          t.n[take], folds[take])
        ds = stats.rotation(rows)
        for r, a, b in zip(rows, dl.tolist(), ds.tolist()):
            r['donor'] = rows[a]['sample_id']
            r['shape_donor'] = rows[b]['sample_id'] if b >= 0 else None
            for mode in p.TIMES:
                for g in p.COLS:
                    data = [[0]*8, [0.]*8, [[0.]*(4 if mode == 'exact' else 3)]*4, [False]*2]
                    if b < 0:
                        for row in data:
                            row[-1] = None
                    r['out'][mode+'/'+g] = data
        stats.validate(rows)
        self.assertEqual(int((ds < 0).sum()), 1)
        self.assertEqual(stats.table(rows, 'exact/P0')['n'], 8)
        self.assertEqual(stats.table(rows[1:], 'exact/P0', True)['n'], 7)
        rows[0]['out']['off/P1'][0][-1] = 0
        with self.assertRaisesRegex(ValueError, 'mask'):
            stats.validate(rows)

    def test_shape_assignment_never_uses_class_or_clock_codes(self):
        rows = [dict(sample_id='s'+str(i), group_id='g'+str(i), label=i, windows=2,
                     scope=dict(key=[i % 2, i, i])) for i in range(8)]
        baseline = stats.rotation(rows)
        for r in rows:
            r['label'] = 0
            r['scope']['key'][1:] = [0, 0]
        self.assertTrue(torch.equal(baseline, stats.rotation(rows)))

    @contextmanager
    def example(self):
        t = self.t
        with ExitStack() as stack:
            for obj, k, val in ((stats, 'DRAWS', 12), (prior, 'SIZES', dict(A=160, B=160, C=160)),
                                (prior, 'COUNTS', dict(multi=(144, 144), single=(8, 8))),
                                (launch, 'MATCHED', 152), (launch.driver, 'TRAIN', 480),
                                (launch.driver, 'HELD', 160)):
                stack.enter_context(patch.object(obj, k, val))
            stack.enter_context(patch('builtins.print'))
            mapping, base, counts = prior.support(t.inputs, t.n, t.meta, t.complete, t.data[2],
                                                  t.data[3], t.data[4])
            y, folds, _, plan = t.inputs[2:6]
            prior.diagnose(t.flow, t.n, t.meta, folds, mapping, torch.tensor(y)[folds == 3], base)
            data = t.data, dict(coverage=counts, splits=plan), base
            graphs = SimpleNamespace(trace=t.trace, reads=480)
            for obj, k, value in ((run, 'load_cache', data), (prior.history, 'identity', t.inputs),
                                  (prior.prior.trace, 'Graphs', graphs),
                                  (prior.first, 'original', (t.flow, t.complete, {}))):
                stack.enter_context(patch.object(obj, k, return_value=value))
            cache = cachecheck.check_cache(Path('.'))
            original = Path.read_bytes
            def read(path):
                return run.dump(cache) if path.name == run.OUT+'_cache.json' else original(path)
            stack.enter_context(patch.object(Path, 'read_bytes', read))
            yield run.compute(Path('.'), 'sim'), base

    def test_historical_equivalence_and_deterministic_replay(self):
        with self.example() as (files, base):
            self.assertEqual(files, run.compute(Path('.'), 'sim'))
            detail = json.loads(files['summary.json'])
            for part in ('multi', 'single'):
                self.assertEqual(set(detail['replay'][part]), set(run.ANCHORS))
                for a in detail['replay'][part].values():
                    self.assertEqual((a['changed'], a['max_abs_error']), (0, 0.))
            rows = [json.loads(r) for r in gzip.decompress(files['held_train.jsonl.gz']).splitlines()]
            stats.validate(rows)
            self.assertTrue(all(r['out'] is None for r in rows if not r['windows']))
            next(r for r in rows if r['windows'])['shape_donor'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'Donor'):
                stats.validate(rows)
            base[0]['label'] = 7
            with self.assertRaisesRegex(ValueError, 'order'):
                run.compute(Path('.'), 'sim')

    def test_recount_and_reject_receipt_tamper(self):
        with self.example() as (files, _):
            launch.verify(MemoryView(files), files, 'sim')
            seal = dict(passed=True, recomputed=True, source_commit='sim', protocol=run.LOCK,
                        prior_results=run.REF, train_graphs_per_pass=480, passes=2, held_training_rows=160,
                        matched_diagnostic_rows=152, model_updates=0, formal_predictions_changed=0,
                        validation_reads=0, test_reads=0, automatic_training=False,
                        sha256={k: run.sha(files[k]) for k in files})
            files[run.RECEIPT] = run.dump(seal)
            launch.verify(MemoryView(files), files, 'sim')
            seal['validation_reads'] = 1
            files[run.RECEIPT] = run.dump(seal)
            with self.assertRaisesRegex(ValueError, 'Receipt'):
                launch.verify(MemoryView(files), files, 'sim')
            files['summary.json'] += b' '
            with self.assertRaisesRegex(ValueError, 'hash'):
                launch.verify(MemoryView(files), files, 'sim')


if __name__ == '__main__':
    unittest.main()
