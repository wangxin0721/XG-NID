"""Bind the frozen scores and extract aligned H1/H2 summaries for the fixed trigger."""
from collections import Counter
from copy import deepcopy
import torch
import torch_geometric
from torch_geometric.loader import DataLoader

import class_query_screen_cache as cache_io
import run_class_query_screen as screen
from xgnid.class_query_preflight import validate_transitions
from xgnid.packet_temporal_specialization import PacketTemporalClassifier


preflight, prior, raw, require = cache_io.preflight, cache_io.prior, cache_io.raw, cache_io.require
sources = preflight.sources
PARTITIONS = ('train', 'val')


def open_screen(repo, remote, settings):
    commit = settings['q2_result_commit']
    audit = prior.snapshot(repo, remote, settings['q2_audit_commit'], screen.OUTPUT,
                           ('publication/github_audit.json',)).json('publication/github_audit.json')
    require(audit['passed'] and audit['result_commit'] == commit and audit['test_access'] is False
            and audit['selected_frozen_cache_replay_verified'], 'Missing audited 1B Q2 result')
    result = prior.snapshot(repo, remote, commit, screen.OUTPUT,
                            ('config.json', 'Q2/best.pt', 'cache_receipts.json', 'selected_validation.jsonl.gz'))
    config, checkpoint, receipts = (result.json('config.json'), result.tensor('Q2/best.pt'),
                                    result.json('cache_receipts.json'))
    require(config['seed'] == settings['seed'] == 42 and config['ordered_epoch'] == settings['ordered_epoch'] == 191
            and checkpoint['epoch'] == settings['q2_epoch'] == 1
            and checkpoint['binding']['cached_inputs'] == {part: r['sha256'] for part, r in receipts.items()}
            and all(r['test_graph_reads'] == 0 for r in receipts.values()), 'Q2 model source differs')
    return result, config, checkpoint, receipts


def load_alignment(repo, remote, screen_config):
    result, report = cache_io.load_preflight(repo, remote, screen_config)
    aligned = {part: result.rows(f'{part}_alignment.jsonl.gz') for part in PARTITIONS}
    require(all(preflight.fold_id(rows) == report['cohort_sha256'][part] for part, rows in aligned.items()),
            '1A sample identities differ')
    return aligned, report, result.json('preflight_binding.json')


def is_triggered(ordered, candidates, lengths, pair):
    """Neither sample IDs nor ground truth participate in the trigger."""
    top1 = ordered.argmax(1)
    candidate_pair = candidates.sort(1).values.eq(candidates.new_tensor(sorted(pair))).all(1)
    return candidate_pair & ((top1 == pair[0]) | (top1 == pair[1])) & (lengths > 0)


@torch.no_grad()
def load_baseline(repo, remote, aligned, context, flow_binding, pair):
    names = tuple(f'projected_{part}{suffix}' for part in PARTITIONS for suffix in ('.pt', '_receipt.json'))
    snapshot = prior.snapshot(repo, remote, prior.CONDITIONAL, prior.PHASE, names)
    teacher = context['flow_teacher'].cpu()
    baseline = {}
    for part, rows in aligned.items():
        name = f'projected_{part}.pt'
        saved = snapshot.tensor(name)
        receipt = snapshot.json(f'projected_{part}_receipt.json')
        true_rows = [(r['sample_id'], r['label']) for r in rows]
        require(receipt['partition'] == part and receipt['samples'] == len(rows)
                and receipt['sha256'] == snapshot.verified[name]['sha256'] and receipt['only_frozen_coordinates']
                and saved['source_projection_max_difference'] == receipt['source_projection_max_difference'] == 0
                and saved['binding'] == receipt['binding']
                and saved['binding']['source_weights']['joint_ordered'] == flow_binding['ordered_weight_sha256']
                and saved['binding']['sample_identity_sha256'][part] == preflight.fold_id(rows)
                and list(zip(saved['ids'], saved['labels'])) == true_rows,
                'Frozen projection binding or row order differs: ' + part)
        ordered = saved['features']['reference']
        flow = teacher(saved['features']['flow'])
        candidates = prior.scores_to_top_two(flow)
        lengths = torch.tensor([r['one_step'] for r in rows])
        expected = [r['ordered'] for r in rows]
        require(ordered.shape == flow.shape == (len(rows), 8) and bool(torch.isfinite(ordered).all())
                and ordered.argmax(1).tolist() == saved['reference_predictions']['joint_ordered'] == expected,
                'Locked Ordered scores differ from 1A: ' + part)
        if part == 'val':
            require(torch.equal(candidates, context['validation_top2']), 'Locked validation Flow candidates differ')
        gate = is_triggered(ordered, candidates, lengths, pair)
        baseline[part] = {'ids': saved['ids'], 'labels': torch.tensor(saved['labels']), 'ordered': ordered,
                          'flow': flow, 'candidates': candidates, 'lengths': lengths, 'gate': gate,
                          'projection_sha256': receipt['sha256']}
    return baseline


def archived_nodes(context):
    return {part: {row['sample_id']: row for row in context['node_cache'][group]}
            for part, group in (('train', 'train'), ('val', 'queries'))}


def inventory(baseline, nodes, groups, labels):
    result = {}
    for part, values in baseline.items():
        triggered = [values['ids'][i] for i in torch.where(values['gate'])[0].tolist()]
        reusable = sum(sid in nodes[part] for sid in triggered)
        true = Counter(values['labels'][values['gate']].tolist())
        result[part] = {'samples': len(values['ids']), 'triggered': len(triggered),
                        'triggered_by_true_class': {name: true[i] for i, name in enumerate(labels)},
                        'one_window': int((values['gate'] & (values['lengths'] == 1)).sum()),
                        'multiple_windows': int((values['gate'] & (values['lengths'] > 1)).sum()),
                        'archived_h1_h2': reusable, 'needs_h1_h2_extraction': len(triggered) - reusable}
        if part == 'val':
            result[part]['focus54_triggered'] = len(groups['focus54'].intersection(triggered))
    return result


def transition_mean(nodes, layout):
    validate_transitions(layout)
    require(nodes.shape == (int(layout.packet_ptr[-1]), 64) and bool(torch.isfinite(nodes).all()),
            'Packet nodes differ from the valid transition layout')
    edge_delta = nodes[layout.dst] - nodes[layout.src]
    sums = torch.segment_reduce(edge_delta, 'sum', lengths=layout.lengths, axis=0)
    return sums / layout.lengths.clamp_min(1)[:, None]


class FrozenGraphs:
    """Open the locked raw source once, only when the archives lack an input."""
    def __init__(self, repo, data_root, output, aligned, report, context):
        require(torch.cuda.is_available() and torch.__version__.split('+')[0] == '2.3.1'
                and torch_geometric.__version__ == '2.5.3', 'Raw extraction requires CUDA, Torch 2.3.1 and PyG 2.5.3')
        config = raw.read(sources.CONFIG)
        folder = output / 'sources'
        inputs, protocol, _ = sources.lock(repo, folder, config, True)
        parent = sources.context(repo, data_root, folder, config, protocol, inputs, 42)
        _, self.source, self.refs, self.data, self.rows, self.device, _, self.paths, _, self.before, self.guard = parent
        require(self.guard == dict.fromkeys((*PARTITIONS, 'test'), 0), 'Raw graphs loaded before selection')
        for part in PARTITIONS:
            require(preflight.fold_id(self.rows[part]) == preflight.fold_id(aligned[part]),
                    'Raw manifest and 1A row order differ: ' + part)
        self.model = PacketTemporalClassifier(self.source, self.refs['joint_ordered'], 'P0')
        self.model = self.model.requires_grad_(False).to(self.device).eval()
        self.teacher = deepcopy(context['flow_teacher']).to(self.device)
        self.weights = {name: report['frozen_state_sha256'][name] for name in ('Ordered', 'Flow_head')}
        self.verify()

    def verify(self):
        for name, model in (('Ordered', self.model), ('Flow_head', self.teacher)):
            require(raw.state_digest(model.state_dict()) == self.weights[name]
                    and all(not part.training for part in model.modules())
                    and all(not p.requires_grad and p.grad is None for p in model.parameters()),
                    'Frozen state differs: ' + name)
        sources.locked.verify_frozen(self.source, self.refs, self.before)
        sources.frozen.evaluation.verify_inputs(self.paths)
        require(self.guard['test'] == 0, 'Test graph access is forbidden')

    @torch.no_grad()
    def missing_means(self, part, indices, values, aligned, raw_batch_size, output):
        means = {'H1': [], 'H2': []}
        rows = [self.rows[part][i] for i in indices]
        loader = DataLoader(raw.GraphRows(self.data, rows, part), batch_size=raw_batch_size,
                            shuffle=False, num_workers=0)
        start = 0
        for batch in loader:
            batch_indices = indices[start:start + batch.num_graphs]
            expected = [aligned[i] for i in batch_indices]
            require(list(zip(batch.sample_id, batch.y.view(-1).tolist()))
                    == [(row['sample_id'], row['label']) for row in expected], 'Misaligned triggered raw graph batch')
            captured = []
            handle = self.model.packet_encoder.relus1['packet'].register_forward_hook(
                lambda _module, _args, nodes: captured.append(nodes))
            try:
                ordered, _, candidates, h2, layout = preflight.extract_batch(
                    batch, self.model, self.teacher, self.device)
            finally:
                handle.remove()
            require(len(captured) == 1 and torch.equal(candidates.cpu(), values['candidates'][batch_indices])
                    and torch.equal(ordered.argmax(1).cpu(), values['ordered'][batch_indices].argmax(1)),
                    'Triggered raw scores disagree with frozen candidates or predictions')
            require(all(all(row[key] == value for key, value in fresh.items())
                        for row, fresh in zip(expected, preflight.profiles_from_layout(layout))),
                    'One-step identity or raw fields differ from audited 1A')
            for key, tensor in (('H1', captured[0]), ('H2', h2)):
                means[key].append(transition_mean(tensor, layout.to(self.device)).cpu().clone())
            start += len(expected)
            if start == len(indices) or start % (raw_batch_size * 25) == 0:
                raw.progress(output, 'extract_triggered_' + part, samples=start, total=len(indices))
        require(start == len(indices), 'Incomplete triggered extraction: ' + part)
        return {name: torch.cat(chunks) for name, chunks in means.items()}


def make_means(baseline, aligned, nodes, open_graphs, raw_batch_size, output):
    evidence, missing_counts = {}, {}
    for part, values in baseline.items():
        records = aligned[part]
        eligible = torch.where(values['gate'])[0].tolist()
        archived = [i for i in eligible if values['ids'][i] in nodes[part]]
        missing = [i for i in eligible if values['ids'][i] not in nodes[part]]
        means = {name: torch.zeros(len(values['ids']), 64) for name in ('H1', 'H2')}
        if archived:
            profiles = [records[i] for i in archived]
            cached = [nodes[part][row['sample_id']] for row in profiles]
            require(all(item['label'] == row['label'] and item['features']['h1.packet'].shape
                        == item['features']['h2.packet'].shape == (row['packet_count'], 64)
                        for item, row in zip(cached, profiles)), 'Archived H1/H2 node layouts differ')
            layout = preflight.archived_layout([row['segment_lengths'] for row in profiles])
            require(layout.lengths.tolist() == [row['one_step'] for row in profiles], 'Archived one-step counts differ')
            for name in means:
                layer = torch.cat([r['features'][name.lower() + '.packet'] for r in cached])
                means[name][archived] = transition_mean(layer, layout)
        if missing:
            fresh = open_graphs().missing_means(part, missing, values, records, raw_batch_size, output)
            for name in means:
                means[name][missing] = fresh[name]
        evidence[part] = means
        missing_counts[part] = len(missing)
    return evidence, missing_counts
