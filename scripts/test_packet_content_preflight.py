"""Synthetic byte masks, interventions, leakage guards and full two-pass S export."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import launch_packet_content_preflight as launch
import packet_content_preflight as run
from packet_content_preflight import R, p, stats
from test_flow_edge_deviation import MemoryView
from test_flow_structure_preflight import synthetic


def add(box, chunks, directions=None, sizes=None):
    count = len(chunks)
    order = np.arange(count)[::-1]
    data = np.zeros((count, 1500), np.float32)
    for j, chunk in enumerate(chunks):
        data[j, :min(len(chunk), 1500)] = chunk[:1500]
    layout = np.array(list(zip(directions or [0]*count, [100]*count, [60]*count,
                               sizes or [len(x) for x in chunks])))
    box.add(data, np.array([np.zeros(count, dtype=int), order]), layout[order])


def fixture():
    t = synthetic()
    ids, groups, y, folds, _, splits = t.inputs[:6]
    blocks = p.PacketBlocks(len(ids))
    for idx, (k, label) in enumerate(zip(t.n.tolist(), y)):
        # The two target labels have identical F and layout, but distinct content.
        if label == 3:
            t.flow[idx] = t.flow[idx-2].clone()
        n = k+1
        chunks = [[(16*label+i) % 256, 0] for i in range(n)] if label else [[] for _ in range(n)]
        add(blocks, chunks, [j % 2 for j in range(n)])
    t.data[0]['flow_sha256'] = run.sha(t.flow.numpy().tobytes())
    refs = [dict(partition='train', path='data_'+str(i)+'.pt') for i in range(len(ids))]
    g = SimpleNamespace(content=blocks, rows=refs, trace=t.trace, reads=len(ids),
                        keys_seen=dict.fromkeys(run.R.IDENTIFIERS, 0))
    _, provenance = R.source_review(g)
    prev = dict(splits=splits, coverage=t.counts, provenance=provenance,
                original_fields=R.prior.p.field_checks(t.flow))
    keys = p.s.strata(t.meta, t.n, folds, torch.tensor(y)[folds == 3].tolist())
    old = {i:dict(sample_id=ids[i], group_id=groups[i], label=y[i], windows=int(t.n[i]),
                  scope=z, file=0, anchor={}) for i, z in zip(torch.where(folds == 4)[0].tolist(), keys)}
    for single in (True, False):
        mask = t.n == 1 if single else t.n >= 2
        for name in R.ANCHORS:
            ii, scores, _ = R.r.probe(t.flow, t.n, t.meta, folds, single, name,
                                      torch.tensor(y)[(folds == 3) & mask])
            for i, z in zip(ii.tolist(), scores):
                old[i]['anchor'][name] = [z.argmax(1).tolist(), (z[:, 1]-z[:, 3]).tolist()]
    return t, g, (t.data[0], t.data[1], t.data[5], t.n, t.meta, prev, list(old.values()))


class Content(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.t, cls.graphs, cls.data = fixture()

    def test_prefix_length_zero_byte_and_packet_weight(self):
        b = p.PacketBlocks(2)
        add(b, [[0], [255]*3, [], [16, 17]], [0, 0, 1, 1])
        add(b, [[32]*1500+[0]], [1])
        l, z, m = b.tensors(torch.tensor([3, 0]))
        self.assertEqual(l.shape, (2, 102))
        self.assertEqual(m.tolist(), [[True, True], [False, True]])
        self.assertEqual(z[0, 0, [0, 15]].tolist(), [.5, .5])
        self.assertEqual(z[0, 1, 1], 1)
        self.assertEqual(z[1, 1, 2], 1)
        self.assertEqual((b.count['truncated'], b.count['empty'], b.count['positive_all_zero']), (1, 1, 1))

    def test_bad_bytes_padding_and_nonunique_owner_fail(self):
        b = p.PacketBlocks(1)
        for x in (-1, 1.2, 300, np.nan):
            with self.assertRaisesRegex(ValueError, 'byte'):
                add(b, [[x]])
        with self.assertRaisesRegex(ValueError, 'declared'):
            add(b, [[20, 1]], sizes=[1])
        with self.assertRaisesRegex(ValueError, 'ownership'):
            b.add(np.zeros((2, 1500)), np.zeros((2, 2), int), np.zeros((2, 4)))

    def test_duplicate_flags_and_absent_prefix_are_distinct(self):
        b = p.PacketBlocks(6)
        for packets in ([[16], [32]], [[48]], [[16], [32]], [[48], [64]], [[17], [33]], [[]]):
            add(b, packets)
        rows = b.keys(torch.zeros(6, 82), torch.tensor([1, 0, 1, 1, 1, 0]), torch.tensor([2, 3, 4, 4, 4, 4]))
        self.assertEqual([v['seen'] for v in rows], [[1, 1, 1], [0, 2, 0], [0, 0, 1], [0, 0, 0]])
        self.assertFalse(any(rows[-1]['present']))

    def test_no_controls_cross_groups_or_fill_singletons(self):
        rows = [dict(sample_id='i'+str(i), group_id=k, windows=2, keys=dict(joint=j))
                for i, (k, j) in enumerate(zip('aabcde', [1,1,1,2,2,3]))]
        self.assertEqual(p.rotate(rows).tolist(), [-1,-1,-1,4,3,-1])

    def test_interaction_identity_and_mixed_difference(self):
        x = torch.tensor([[1.],[1.],[3.],[3.]], dtype=torch.double)
        u = torch.tensor([[2.],[4.],[2.],[4.]], dtype=torch.double)
        base, own, wrong = p.terms(x, u, u.flip(0))
        delta = lambda t: float(t[0]+t[3]-t[1]-t[2])
        self.assertEqual(delta(base), 0)
        self.assertEqual(delta(own), -8)
        self.assertTrue(torch.equal(wrong, base-2*x*u.flip(0)))
        self.assertTrue(torch.equal(p.terms(x, u, u)[2], own))

    def test_A_only_reference_and_missing_direction(self):
        f = torch.arange(7, dtype=torch.double)[:, None]
        x = torch.zeros(7, 2, 16, dtype=torch.double)
        x[:, 0, 0] = torch.arange(7)*.1
        ok = torch.ones(7, 2, dtype=torch.bool)
        ok[:2, 1] = False
        n = torch.ones(7, dtype=torch.long)
        splits = torch.tensor([0, 1, 2, 3, 3, 4, 4])
        a, mu, meta = p.reference(f, x, ok, n, splits, (1,))
        x[3:] += 7
        other, new, _ = p.reference(f, x, ok, n, splits, (1,))
        self.assertTrue(torch.equal(mu, new))
        self.assertFalse(torch.equal(a, other))
        self.assertFalse(meta['1'][1]['active'])
        self.assertFalse(mu[:, 16:].any())

    def test_clean_probe_excludes_clocks_rolling_and_C_labels(self):
        t = self.t
        ids, groups, y, folds = t.inputs[:4]
        mapping = p.s.partners(ids, groups, t.n, folds)
        labels = torch.tensor(y)[(folds == 3) & (t.n == 1)]
        def score(f, target):
            return p.probe(f, self.graphs.content.tensors(t.n), t.n, folds, (1,), 'clean', target,
                           mapping, torch.full_like(mapping, -1))[1]
        f = t.flow.clone()
        f[:, [0, 3, *range(18, 30), *range(47, 77)]] += 1234
        self.assertTrue(torch.equal(score(f, labels), score(t.flow, labels)))
        with self.assertRaisesRegex(ValueError, 'B labels'):
            score(f, torch.tensor(y))
        self.assertEqual(len(p.COLUMNS['clean']), 38)

    def test_bad_content_exchange_cannot_borrow_B(self):
        t = self.t
        ids, groups, y, folds = t.inputs[:4]
        mapping = p.s.partners(ids, groups, t.n, folds)
        exchange = torch.full_like(mapping, -1)
        use = t.n == 1
        b = (folds == 3) & use
        exchange[(folds == 4) & use] = torch.where(b)[0]
        with self.assertRaisesRegex(ValueError, 'C content pairing'):
            p.probe(t.flow, self.graphs.content.tensors(t.n), t.n, folds, (1,), 'clean', torch.tensor(y)[b],
                    mapping, exchange)

    def test_uninformative_swap_stays_undetermined(self):
        x = dict(delta_auc=.2, delta_pp=1.)
        table = dict(strata=dict(joint=dict(pairs=10, different_P_pairs=6, changed_P_rows=0),
                                 layout=dict(effective_units=0)),
                     paired={k:x for k in [*stats.COMPARISONS, *stats.MATCHED]})
        for matched in (None, table):
            outcome = stats.decisions(table, matched)
            self.assertIsNone(outcome['content_clue'])
            self.assertIsNone(outcome['interaction_clue'])
            self.assertFalse(outcome['both_clues'])
        table['strata']['joint']['changed_P_rows'] = 3
        table['strata']['layout']['effective_units'] = 1
        self.assertTrue(stats.decisions(table, table)['both_clues'])
        table['paired']['S5-S4'] = dict(delta_auc=.01, delta_pp=0.)
        outcome = stats.decisions(table, table)
        self.assertTrue(outcome['content_clue'])
        self.assertFalse(outcome['interaction_clue'])
        self.assertFalse(outcome['automatic_promotion'])

    @contextmanager
    def example(self):
        t = self.t
        data = deepcopy(self.data)
        with ExitStack() as stack:
            for obj, key, value in ((stats, 'DRAWS', 12), (run.R.N, 'SIZES', dict(A=160, B=160, C=160)),
                                (run.R.N, 'COUNTS', dict(multi=(144,144), single=(8,8))),
                                (launch, 'MATCHED', 152), (launch.driver, 'TRAIN', 480),
                                (launch.driver, 'HELD', 160)):
                stack.enter_context(patch.object(obj, key, value))
            for obj, key, value in ((run, 'load_cache', data), (R.N.history, 'identity', t.inputs),
                                    (run, 'TrainingScan', self.graphs),
                                    (R.N.first, 'original', (t.flow, t.complete, {}))):
                stack.enter_context(patch.object(obj, key, return_value=value))
            stack.enter_context(patch('builtins.print'))
            original = Path.read_bytes
            files = {R.OUT+'_cache.json': run.dump(R.cache_document(data))}
            stack.enter_context(patch.object(Path, 'read_bytes', lambda q: files[q.name]
                                            if q.name in files else original(q)))
            files[run.OUT+'_cache.json'] = run.dump(run.cache_document(data))
            yield data[-1]

    def test_foreign_receipt_and_history_stop_before_S(self):
        with patch.object(run, 'snapshot', return_value=MemoryView({run.RECEIPT:b'{}'})):
            with self.assertRaisesRegex(ValueError, 'receipt'):
                run.previous(Path('.'))
        with self.example() as old, patch.object(p, 'probe') as probe:
            old[-1]['anchor']['P4'][1][3] += .1
            with self.assertRaisesRegex(ValueError, 'replay'):
                run.compute(Path('.'), 'sim')
            probe.assert_not_called()

    def test_deterministic_readback_controls_and_masks(self):
        with self.example():
            files = run.compute(Path('.'), 'sim')
            self.assertEqual(files, run.compute(Path('.'), 'sim'))
            launch.verify(MemoryView(files), files, 'sim')
            rows = [json.loads(v) for v in gzip.decompress(files['held_train.jsonl.gz']).splitlines()]
            main = stats.summarize(rows)['slices']['multi']
            self.assertEqual(main['n'], 144)
            self.assertEqual(main['matched'], 36)
            joint = main['clean']['full']['strata']['joint']
            self.assertEqual(joint['balanced']['S1'], .5)
            self.assertEqual(joint['different_P_pairs'], 18)
            self.assertEqual(joint['changed_P_rows'], 36)
            self.assertEqual(joint['varying_u_units'], 0)
            self.assertTrue(all(t['out'] is None for t in rows if not t['windows']))
            self.assertFalse(any('prefixes' in r or 'hist' in r or 'sequences' in r for r in rows))
            row = next(v for v in rows if v['exchange'])
            row['exchange'] = row['sample_id']
            with self.assertRaisesRegex(ValueError, 'donor'):
                stats.validate(rows)
            seal = dict(passed=True, recomputed=True, source_commit='sim', protocol=run.LOCK,
                        prior_results=run.REF, train_graphs_per_pass=480, passes=2, held_training_rows=160,
                        matched_diagnostic_rows=152, model_updates=0, formal_predictions_changed=0,
                        validation_reads=0, test_reads=0, automatic_training=False,
                        sha256={k:run.sha(v) for k, v in files.items()})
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
