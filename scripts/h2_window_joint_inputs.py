"""Allowlisted train/val artifacts and an optional guarded raw-graph extraction."""
from pathlib import Path

import torch

import class_query_screen_cache as packed
import h1_h2_evidence_inputs as previous
import run_class_query_screen as screen
from xgnid.h2_window_joint import WindowCache
from xgnid.packet_temporal_specialization import PacketTemporalClassifier

raw, require, sources = packed.raw, packed.require, packed.sources
prior, preflight = packed.prior, packed.preflight
HISTORY = '5a80056b3ecc0b27567a182c317eba00df80b1bc'
SCREEN = 'bd2f72fab06a0fc04d2ef9636b0fe7d9cd01aa68'
EDGE_FOLDER = 'transition_pair_shuffle_s42_v1'
PARTS = ('train', 'val')


def frozen_model(repo, expected):
    config = raw.read(sources.CONFIG)
    checkpoints = config['seeds']['42']['checkpoints']
    spec = config['validation_archive']
    selected = {c['path']: spec['inputs'][c['path']] for c in checkpoints.values()}
    archive = preflight.archive.open_archive(repo, {**spec, 'inputs': selected}, True)
    require(checkpoints['joint_ordered']['epoch'] == 191 and
            selected[checkpoints['joint_ordered']['path']]['sha256'] == expected['ordered_weight_sha256'],
            'Incorrect Ordered checkpoint')
    backbone, heads, _ = sources.locked.restore_models(archive, config, 42, torch.device('cpu'))
    return PacketTemporalClassifier(backbone, heads['joint_ordered'], 'P0').requires_grad_(False).eval()


def freeze_receipt(model, report):
    state = raw.state_digest(model.state_dict())
    bn = {k: v for k, v in model.state_dict().items()
          if k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    require(bn and state == report['frozen_state_sha256']['Ordered']
            and all(not m.training for m in model.modules())
            and all(not p.requires_grad and p.grad is None for p in model.parameters()), 'Frozen Ordered or BN changed')
    return {'state_sha256': state, 'bn_buffers': len(bn), 'bn_sha256': raw.state_digest(bn),
            'eval': True, 'trainable_parameters': 0}


class Inputs:
    def __init__(self, repo, data_root, output):
        self.repo, self.data_root, self.output = repo, data_root, output
        self.aligned, self.report, self.lock = previous.load_alignment(repo, 'origin', raw.read(screen.CONFIG))
        require(self.lock['backbone_seed'] == 42 and self.lock['ordered_epoch'] == 191, 'Wrong source')
        self.receipts = prior.snapshot(repo, 'origin', SCREEN, screen.OUTPUT,
                                       ('cache_receipts.json',)).json('cache_receipts.json')
        self.model = frozen_model(repo, self.lock)
        self.graphs = None
        self.access = {}
        self.sources = {}
        self.before = freeze_receipt(self.model, self.report)

    def projection(self, part):
        require(part in PARTS, 'Development partition required')
        rows = self.aligned[part]
        name = 'projected_' + part
        snap = prior.snapshot(self.repo, 'origin', prior.CONDITIONAL, prior.PHASE, (name+'.pt', name+'_receipt.json'))
        value, receipt = snap.tensor(name+'.pt'), snap.json(name+'_receipt.json')
        require(receipt['partition'] == part and receipt['samples'] == len(rows)
                and receipt['only_frozen_coordinates'] and receipt['sha256'] == snap.verified[name+'.pt']['sha256']
                and value['source_projection_max_difference'] == receipt['source_projection_max_difference'] == 0
                and receipt['binding'] == value['binding']
                and value['binding']['source'] == self.report['raw_source']
                and value['binding']['source_weights']['joint_ordered'] == self.lock['ordered_weight_sha256']
                and value['binding']['sample_identity_sha256'][part] == preflight.fold_id(rows)
                and list(zip(value['ids'], value['labels'])) == [(r['sample_id'], r['label']) for r in rows]
                and value['features']['reference'].argmax(1).tolist() == value['reference_predictions']['joint_ordered']
                == [r['ordered'] for r in rows], 'Projection identity or Ordered prediction differs: '+part)
        self.sources[part] = {'projection_sha256': receipt['sha256'], 'cohort_sha256': preflight.fold_id(rows)}
        return value['features']['reference'], value['features']['flow']

    def load(self, part):
        ordered, flow = self.projection(part)
        rows = self.aligned[part]
        receipt = self.receipts[part]
        require(receipt['binding']['partition'] == part and receipt['binding']['frozen_sources'] == self.lock
                and receipt['binding']['weights']['Ordered'] == self.before['state_sha256']
                and receipt['test_graph_reads'] == 0, 'Invalid cache receipt')
        qpath = self.repo/'tmp'/'class_query_screen_v1_cache'/(part+'.pt')
        verification = self.sources[part]
        if qpath.is_file():
            require(raw.sha(qpath) == receipt['sha256'], 'Packed window SHA differs')
            values = torch.load(qpath, map_location='cpu', weights_only=True)
            cache = packed.check_cache(values, rows)
            require(cache.tokens[:, -1].eq(0).all().item(), 'Unexpected two-step input')
            delta, lengths = cache.tokens[:, :64], cache.lengths
            verification.update(edge_source='1B one-step cache', edge_sha256=receipt['sha256'])
        elif self.data_root is not None:
            if self.graphs is None:
                ctx = preflight.archive_inputs(self.repo, 'origin')
                self.graphs = previous.FrozenGraphs(self.repo, self.data_root, self.output, self.aligned, self.report, ctx)
            g = self.graphs
            values = packed.build_partition(g.data, g.rows[part], rows, part, g.model, g.teacher, g.device,
                                            {'raw_batch_size': 16}, self.output)
            cache = packed.check_cache(values, rows)
            delta, lengths = cache.tokens[:, :64], cache.lengths
            g.verify()
            verification.update(edge_source='raw extract_batch', raw_batch_size=16)
        else:
            name = 'frozen_'+part+'_features.pt'
            snap = prior.snapshot(self.repo, 'origin', HISTORY, EDGE_FOLDER, (name, 'provenance.json'))
            value = snap.tensor(name)
            require(value['binding'] == snap.json('provenance.json')['binding']
                    and value['binding']['source'] == self.report['raw_source']
                    and list(zip(value['ids'], value['labels'])) == [(r['sample_id'], r['label']) for r in rows],
                    'Frozen edge binding or row order differs: '+part)
            features = value['features']
            require(features['transitions'].shape[1] == 71, 'Wrong historical edge layout')
            delta, lengths = features['transitions'][:, :64], features['lengths']
            verification.update(edge_source=EDGE_FOLDER, edge_sha256=snap.verified[name]['sha256'])
        require(lengths.tolist() == [r['one_step'] for r in rows] and len(delta) == receipt['valid_windows']
                and len(rows) == receipt['samples'], 'Audited per-sample window counts differ')
        verification.update(windows=len(delta), samples=len(rows))
        self.access[part] = 'development-cache' if verification['edge_source'] != 'raw extract_batch' else 'raw'
        return WindowCache([r['sample_id'] for r in rows], [r['label'] for r in rows], ordered, flow,
                           delta.contiguous(), lengths)

    def verify_archived_windows(self, train):
        """Cross-check the packed edge coordinates against separately archived H2 nodes."""
        rows = self.aligned['train']
        index = {r['sample_id']: i for i, r in enumerate(rows)}
        name = 'representations.pt'
        snap = prior.snapshot(self.repo, 'origin', prior.DIAGNOSIS, prior.REPRESENTATION,
                              (name, 'final_verification.json'))
        value = snap.tensor(name)
        require(value['binding']['initial_state_sha256'] == self.before['state_sha256']
                and snap.verified[name]['sha256'] == snap.json('final_verification.json')['features_sha256'],
                'Node source differs')
        sample = value['train'][:512]
        ix = [index[r['sample_id']] for r in sample]
        records = [rows[i] for i in ix]
        require(all(r['label'] == a['label'] and r['features']['h2.packet'].shape == (a['packet_count'], 64)
                    for r, a in zip(sample, records)), 'Archived node identity differs')
        layout = preflight.archived_layout([r['segment_lengths'] for r in records])
        nodes = torch.cat([r['features']['h2.packet'] for r in sample])
        tokens, _, lengths = packed.window_tokens(nodes, layout)
        require(lengths.tolist() == [r['one_step'] for r in records], 'Archived train edge count differs')
        batch, _ = train.batch(ix, torch.device('cpu'))
        actual, expected = batch[2], tokens[:, :64]
        require(torch.equal(batch[-1], lengths) and torch.allclose(actual, expected, rtol=1e-5, atol=1e-5),
                'Historical edge order or H2 coordinates differ')
        return {'samples': len(ix), 'windows': len(tokens), 'node_cache_sha256': snap.verified[name]['sha256'],
                'max_abs_difference': float((actual-expected).abs().max()), 'rtol': 1e-5, 'atol': 1e-5}

    def audit(self):
        if self.graphs:
            self.graphs.verify()
        after = freeze_receipt(self.model, self.report)
        require(after == self.before, 'Freeze digest differs')
        return {'before': self.before, 'after': after, 'inputs': self.sources, 'access': self.access,
                'raw_graph_reads': dict(self.graphs.guard) if self.graphs else dict.fromkeys((*PARTS, 'test'), 0),
                'dataset_partitions_opened': list(self.access), 'test_access': False}

