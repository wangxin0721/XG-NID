"""Regression check for archived and missing H1/H2 rows in each split."""
from pathlib import Path
import unittest
from unittest.mock import Mock

import torch

from h1_h2_evidence_inputs import make_means


class EvidenceInputsTest(unittest.TestCase):
    def test_triggered_rows_use_their_own_split_alignment(self):
        ids = {'train': ['train-new', 'train-cached', 'train-skip'],
               'val': ['val-skip', 'val-new', 'val-cached']}
        baseline = {'train': {'ids': ids['train'], 'gate': torch.tensor([True, True, False])},
                    'val': {'ids': ids['val'], 'gate': torch.tensor([False, True, True])}}
        aligned = {part: [{'sample_id': sid, 'label': i, 'packet_count': 2,
                           'segment_lengths': [2], 'one_step': 1} for i, sid in enumerate(rows)]
                   for part, rows in ids.items()}

        def cached(label, delta):
            return {'label': label, 'features': {
                'h1.packet': torch.stack((torch.zeros(64), torch.full((64,), delta))),
                'h2.packet': torch.stack((torch.zeros(64), torch.full((64,), -delta))),
            }}

        nodes = {'train': {'train-cached': cached(1, 5.), 'train-skip': cached(2, 99.)},
                 'val': {'val-cached': cached(2, 7.)}}
        requested = {'train': [0], 'val': [1]}
        output = Path('unused')

        def extract(part, indices, values, records, batch_size, target):
            self.assertIs(records, aligned[part])
            self.assertIs(values, baseline[part])
            self.assertEqual(indices, requested[part])
            self.assertEqual(records[indices[0]]['sample_id'], f'{part}-new')
            self.assertEqual((batch_size, target), (16, output))
            delta = 11. if part == 'train' else 13.
            return {'H1': torch.full((1, 64), delta), 'H2': torch.full((1, 64), -delta)}

        graphs = Mock()
        graphs.missing_means.side_effect = extract
        evidence, missing = make_means(baseline, aligned, nodes, lambda: graphs, 16, output)

        self.assertEqual(missing, {'train': 1, 'val': 1})
        self.assertEqual(graphs.missing_means.call_count, 2)
        for part, deltas in (('train', [11., 5., 0.]), ('val', [0., 13., 7.])):
            expected = torch.tensor(deltas)[:, None].expand(-1, 64)
            torch.testing.assert_close(evidence[part]['H1'], expected)
            torch.testing.assert_close(evidence[part]['H2'], -expected)


if __name__ == '__main__':
    unittest.main()
