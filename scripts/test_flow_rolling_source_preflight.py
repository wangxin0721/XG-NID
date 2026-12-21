"""Train-only R diagnostics on synthetic inputs. No network, real graphs or Ordered evaluation."""
from contextlib import ExitStack, contextmanager
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import flow_rolling_source_preflight as run
from flow_rolling_source_preflight import r, stats
import launch_flow_rolling_source_preflight as launch
from test_flow_edge_deviation import MemoryView
from test_flow_structure_preflight import synthetic


def legacy(t):
    """Generate P references by the original full path, independent of the small R implementation."""
    ids, groups, y, folds = t.inputs[:4]
    scopes = r.s.strata(t.meta, t.n, folds, torch.tensor(y)[folds == 3].tolist())
    held = torch.where(folds == 4)[0].tolist()
    old = {i: dict(sample_id=ids[i], group_id=groups[i], windows=int(t.n[i]), label=y[i],
                   scope=k, anchor={} if t.n[i] else None) for i, k in zip(held, scopes)}
    donor = r.s.partners(ids, groups, t.n, folds)
    null = torch.full_like(donor, -1)
    for single in (True, False):
        eligible = t.n == 1 if single else t.n >= 2
        labels = torch.tensor(y)[(folds == 3) & eligible]
        for new, group in run.ANCHORS.items():
            outputs = {i: {} for i in held if eligible[i]}
            for mode in ('exact', 'off'):
                idx, scores, *_ = run.prior.p.probe(t.flow, t.n, t.meta, folds, donor, null,
                                                      single, mode, group, labels)
                for i, z in zip(idx.tolist(), scores):
                    outputs[i][mode+'/'+group] = [z.argmax(1).tolist(), (z[:, 1]-z[:, 3]).tolist()]
            for i, v in outputs.items():
                old[i]['anchor'][new] = run.extract_anchor(v, group)
    return list(old.values())


class RollingSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.t = synthetic()

    def test_partition_and_current_flow_lower_bounds(self):
        cfg = run.configuration('sim')
        self.assertEqual([len(x) for x in r.COLUMNS.values()], [32, 38, 42, 40, 34, 34, 58, 60])
        self.assertEqual([cfg['column_names'][j] for j in r.PARTS['R4']],
                         ['Rolling_Duration_Destination', 'Rolling_Duration_SourceDestination'])
        x = torch.zeros(3, 82)
        x[0, 80], x[0, 47], x[0, 48] = 1, 0, 1
        x[1, 34], x[1, 42], x[1, 51], x[1, 52] = 5, 2, 7, 6
        x[2, 1], x[2, 4], x[2, 73], x[2, 74] = 2, 7, 4, 8
        x[0, 61] = 351
        info = r.rolling_checks(x)
        self.assertEqual(info['violations'], 3)
        self.assertEqual(info['fields']['R3']['over_350'], 1)
        self.assertEqual(info['current_term']['51']['equal_positive'], 1)
        self.assertEqual(info['current_term']['73']['above'], 1)
        self.assertEqual(info['current_term']['74']['below'], 1)
        x[1, 0] = float('inf')
        with self.assertRaisesRegex(ValueError, 'Flow82'):
            r.rolling_checks(x)

    def test_overlap_is_length_specific_and_reference_only(self):
        f = torch.zeros(9, 82)
        f[:, 66] = torch.tensor([0, 1, 2, 2, 0, 1, 2, 2, 2])
        n = torch.tensor([1, 1, 2, 2, 1, 1, 2, 1, 1])
        folds = torch.tensor([0, 3, 2, 3, 4, 4, 4, 4, 4])
        self.assertEqual(r.overlap(f, n, folds, 'R4'), [1, 2, 3, 0, 0])
        self.assertEqual(r.overlap(f, n, folds, 'R6'), [3]*5)

    def test_no_clock_or_duration_shortcut_in_off_r6(self):
        t = self.t
        folds = t.inputs[3]
        y = torch.tensor(t.inputs[2])
        fit = y[(folds == 3) & (t.n == 1)]
        def score(f, x, group='R6', labels=fit):
            return r.probe(f, t.n, x, folds, True, group, labels)[1]
        f, x = t.flow.clone(), t.meta.clone()
        f[:, [66, 67]] = 42
        x[:, 4] = 42
        ref = score(t.flow, t.meta)
        self.assertTrue(torch.equal(ref, score(f, t.meta)))
        self.assertFalse(torch.equal(score(t.flow, t.meta, 'P4'), score(f, t.meta, 'P4')))
        changed = score(f, x)
        self.assertTrue(torch.equal(ref[:, [0, 1, 3]], changed[:, [0, 1, 3]]))
        self.assertFalse(torch.equal(ref[:, 2], changed[:, 2]))
        x = t.meta.clone()
        x[torch.repeat_interleave(folds, t.n) >= 3] = 0
        self.assertTrue(torch.equal(ref, score(f, x)))
        with self.assertRaisesRegex(ValueError, 'B labels'):
            score(f, t.meta, labels=y)

    def test_strict_support_and_relaxation_use_the_same_rows(self):
        # The last Web receiver has no counterpart and must stay out even after relaxing.
        rows = [dict(label=k, file=c % 2, scope=dict(key=[s, i, c]))
                for i, (k, s, c) in enumerate([(1, 0, 0), (3, 0, 0), (1, 0, 1), (3, 0, 1),
                                               (1, 1, 1), (3, 1, 1), (1, 0, 2)])]
        x = np.tile([1., 0., 3., 2., 0., 1., -9.], (len(stats.ORDER), 1)).T
        info, matrix = stats.rank(rows, x, 'coarse_file')
        self.assertEqual((info['units'], info['cells'], info['pairs'], info['web']), (2, 3, 3, 3))
        self.assertEqual(matrix[:, 0].tolist(), [1., 0.])
        self.assertEqual(info['balanced']['R0/Block'], .5)
        self.assertEqual(info['weighted']['R0/Block'], 2./3)
        self.assertEqual(info['same_rows']['R0/Block'], .375)
        unpaired, matrix = stats.rank(rows, x, 'exact')
        self.assertIsNone(matrix)
        self.assertIsNone(unpaired['balanced'])
        self.assertEqual(stats.rank(rows[:2], x, 'file')[0]['pairs'], 1)

    def test_tie_and_file_controls(self):
        rows = [dict(label=k, file=i, scope=dict(key=[0, 0, 0])) for i, k in enumerate((1, 3))]
        x = np.zeros((2, len(stats.ORDER)))
        x[1, 0] = .5*r.s.TIE
        self.assertEqual(stats.rank(rows, x, 'exact')[0]['balanced']['R0/Block'], .5)
        self.assertIsNone(stats.rank(rows, x, 'file')[0]['balanced'])
        g = SimpleNamespace(rows=[dict(partition='train', path='data_1.pt'),
                                  dict(partition='train', path='data_test_15.pt')], keys_seen={})
        codes, audit = run.source_review(g)
        self.assertEqual(codes, [0, 1])
        self.assertFalse(audit['capture_control_verified'])
        self.assertFalse(audit['absence_of_leakage_verified'])
        g.rows[0]['partition'] = 'other'
        with self.assertRaisesRegex(ValueError, 'Outside training'):
            run.source_review(g)

    @contextmanager
    def example(self):
        t = self.t
        with ExitStack() as stack:
            for obj, key, value in ((stats, 'DRAWS', 12), (run.N, 'SIZES', dict(A=160, B=160, C=160)),
                                    (run.N, 'COUNTS', dict(multi=(144, 144), single=(8, 8))),
                                    (launch, 'MATCHED', 152), (launch.driver, 'TRAIN', 480),
                                    (launch.driver, 'HELD', 160)):
                stack.enter_context(patch.object(obj, key, value))
            stack.enter_context(patch('builtins.print'))
            prior = dict(splits=t.inputs[5], coverage=t.counts,
                         field_checks=run.prior.p.field_checks(t.flow))
            archive = legacy(t)
            data = (t.data[0], t.data[1], t.data[5], t.n, t.meta, prior, archive)
            rows = [dict(partition='train', path=('data_test_' if j % 3 else 'data_')+str(j)+'.pt')
                    for j in range(len(t.n))]
            graphs = SimpleNamespace(trace=t.trace, rows=rows, reads=len(rows),
                                     keys_seen=dict.fromkeys(run.IDENTIFIERS, 0))
            for obj, key, value in ((run, 'load_cache', data), (run, 'check_sources', None),
                                    (run.N.history, 'identity', t.inputs), (run, 'TrainingScan', graphs),
                                    (run.N.first, 'original', (t.flow, t.complete, {}))):
                stack.enter_context(patch.object(obj, key, return_value=value))
            cache = run.cache_document(data)
            original = Path.read_bytes
            def read(path):
                return run.dump(cache) if path.name == run.OUT+'_cache.json' else original(path)
            stack.enter_context(patch.object(Path, 'read_bytes', read))
            yield archive

    def test_replay_guard_before_first_new_group(self):
        with patch.object(run, 'snapshot', return_value=MemoryView({run.RECEIPT: b'{}'})):
            with self.assertRaisesRegex(ValueError, 'receipt'):
                run.previous(Path('.'))
        with self.example() as archive:
            row = next(v for v in archive if v['windows'] == 1)
            row['anchor']['P4'][1][3] += 1.e-6
            with patch.object(r, 'probe', wraps=r.probe) as spy:
                with self.assertRaisesRegex(ValueError, 'P replay'):
                    run.compute(Path('.'), 'sim')
                self.assertEqual([c.args[5] for c in spy.call_args_list], ['R0', 'R0', 'P4', 'P4'])
            row['label'] = (row['label']+1) % 8
            with self.assertRaisesRegex(ValueError, 'identity'):
                run.compute(Path('.'), 'sim')

    def test_two_pass_determinism_and_receipt(self):
        with self.example():
            files = run.compute(Path('.'), 'sim')
            self.assertEqual(files, run.compute(Path('.'), 'sim'))
            rows = [json.loads(v) for v in gzip.decompress(files['held_train.jsonl.gz']).splitlines()]
            self.assertTrue(all(v['out'] is None for v in rows if not v['windows']))
            launch.verify(MemoryView(files), files, 'sim')
            receipt = dict(passed=True, recomputed=True, source_commit='sim', protocol=run.LOCK,
                           prior_results=run.REF, train_graphs_per_pass=480, passes=2, held_training_rows=160,
                           matched_diagnostic_rows=152, model_updates=0, formal_predictions_changed=0,
                           validation_reads=0, test_reads=0, automatic_training=False,
                           sha256={k: run.sha(files[k]) for k in files})
            files[run.RECEIPT] = run.dump(receipt)
            launch.verify(MemoryView(files), files, 'sim')
            receipt['validation_reads'] = 1
            files[run.RECEIPT] = run.dump(receipt)
            with self.assertRaisesRegex(ValueError, 'Receipt'):
                launch.verify(MemoryView(files), files, 'sim')
            files['summary.json'] += b' '
            with self.assertRaisesRegex(ValueError, 'hash'):
                launch.verify(MemoryView(files), files, 'sim')


if __name__ == '__main__':
    unittest.main()
