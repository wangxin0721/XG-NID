"""Continuous-segment topology, coverage, paired temporal arms and observations."""
from collections import Counter, namedtuple
from copy import deepcopy
import gzip
import json
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

import node_training_diagnostic as diagnostic
from xgnid.packet_temporal_layout import BUCKETS, layout_from_segments
from xgnid.packet_temporal_specialization import ARMS, PacketTemporalClassifier

parent, training = diagnostic.parent, diagnostic.training
raw, require, archive = diagnostic.raw, diagnostic.require, diagnostic.archive
TemporalTopology = namedtuple('TemporalTopology', 'base ordered shuffled masks eligible coverage')


def topology(batch, device, seed=42):
    packet = batch['packet']
    require(packet.batch.device.type == 'cpu' and packet.ptr.device.type == 'cpu',
            'Build chronological topology on CPU before in-place device transfer')
    src, dst, metadata, lengths, _ = training.transaction.original.chronological_edges(batch)
    ptr, owner = packet.ptr.numpy(), packet.batch.numpy()
    sizes = np.diff(ptr)
    require(bool((sizes > 0).all()) and np.array_equal(owner, np.repeat(np.arange(batch.num_graphs), sizes)),
            'Packet nodes must be packed by graph')
    require(len(src) == len(set(src.tolist())) and np.array_equal(dst, src+1)
            and bool((owner[src] == owner[dst]).all()), 'Invalid adjacent-chain endpoints')
    predecessor = np.zeros(len(owner), dtype=bool)
    predecessor[dst] = True
    ordered, shuffled, masks, eligible, coverage = [], [], [], [], []
    for graph, (start, stop) in enumerate(zip(ptr[:-1], ptr[1:])):
        breaks = np.flatnonzero(~predecessor[start:stop])
        require(len(breaks) > 0 and breaks[0] == 0, 'A flow cannot inherit another flow predecessor')
        segment_lengths = np.diff(np.r_[breaks, stop-start]).astype(int).tolist()
        layout = layout_from_segments(str(batch.sample_id[graph]), segment_lengths, seed)
        ordered.append(tuple(x+start for x in layout['ordered']))
        shuffled.append(tuple(x+start for x in layout['shuffled']))
        masks.append(layout['masks'])
        eligible.append(layout['eligible'])
        coverage.append(layout['coverage'])
    # Check actual two-link continuity, not merely a count of valid links.
    actual_two_step = int(((dst[:-1] == src[1:]) & (owner[src[:-1]] == owner[src[1:]])).sum())
    require(sum(r['valid_links'] for r in coverage) == len(src)
            and sum(r['true_two_step_contexts'] for r in coverage) == actual_two_step,
            'Segment lengths disagree with Ordered continuity flags')
    tensors = lambda values: tuple(torch.as_tensor(np.concatenate([v[i] for v in values])).to(device) for i in range(2))
    base = tuple(torch.as_tensor(x).to(device) for x in (src, dst, metadata, lengths))
    return TemporalTopology(base, tensors(ordered), tensors(shuffled), tensors(masks),
                            torch.as_tensor(np.concatenate(eligible)).to(device), coverage)


def read_rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def coverage_summary(records):
    keys = ('nodes', 'segments', 'valid_links', 'true_two_step_contexts', 'context_nodes', 'shuffled_nodes',
            'unshufflable_context_nodes', 'singleton_segments', 'length2_unshufflable_segments')
    def aggregate(rows):
        result = {k: sum(r[k] for r in rows) for k in keys}
        result.update(flows=len(rows), flows_with_shuffling=sum(r['shuffled_nodes'] > 0 for r in rows),
                      segment_length_histogram={str(k):v for k,v in sorted(Counter(n for r in rows for n in r['segment_lengths']).items())})
        result['actual_shuffle_rate_of_context_nodes'] = (result['shuffled_nodes']/result['context_nodes']
                                                          if result['context_nodes'] else None)
        result['actual_shuffle_rate_of_all_nodes'] = result['shuffled_nodes']/result['nodes'] if result['nodes'] else None
        result['changed_neighbor_slots_by_layer'] = [sum(r['changed_neighbor_slots_by_layer'][i] for r in rows) for i in range(2)]
        result['valid_neighbor_slots_by_layer'] = [sum(r['valid_neighbor_slots_by_layer'][i] for r in rows) for i in range(2)]
        return result
    return {'overall': aggregate(records),
            'by_class': {label: aggregate([r for r in records if r['label'] == i])
                         for i, label in enumerate(training.metrics.LABELS)},
            'by_max_segment_length': {k: aggregate([r for r in records if r['max_segment_group'] == k]) for k in BUCKETS}}


def coverage_split(data, rows, settings, output, binding, previous_binding=None):
    part = rows[0]['partition']
    require(part in ('train', 'val') and all(r['partition'] == part for r in rows), 'Forbidden coverage partition')
    folder = output/'coverage'
    folder.mkdir(exist_ok=True)
    path, receipt = folder/(part+'.jsonl.gz'), folder/(part+'_receipt.json')
    identities = [(r['sample_id'], r['label']) for r in rows]
    expected_binding = {'source': binding, 'cohort_sha256': archive.canonical_sha(identities), 'shuffle_seed': settings['shuffle_seed']}
    rebind = False
    if path.exists() and receipt.exists():
        saved = raw.read(receipt)
        if previous_binding is not None and saved['binding']['source'] == previous_binding:
            code_keys = {'protocol_sha256', 'temporal_protocol_sha256'}
            require({k: v for k, v in previous_binding.items() if k not in code_keys}
                    == {k: v for k, v in binding.items() if k not in code_keys},
                    'Source, data, or cohort changed since the failed preflight')
            rebind = True
        accepted_binding = {**expected_binding, 'source': previous_binding} if rebind else expected_binding
        require(saved['binding'] == accepted_binding and saved['sha256'] == raw.sha(path), 'Coverage cache changed')
        records = read_rows(path)
    else:
        records = []
        loader = DataLoader(raw.GraphRows(data, rows, part), batch_size=settings['eval_batch_size'], shuffle=False,
                            num_workers=settings['workers'], generator=torch.Generator().manual_seed(242))
        for step, batch in enumerate(loader, 1):
            expected = rows[len(records):len(records)+batch.num_graphs]
            training.identity(batch, expected)
            layout = topology(batch, torch.device('cpu'), settings['shuffle_seed'])
            records.extend({**r, 'label': e['label']} for r, e in zip(layout.coverage, expected))
            if step == 1 or step % 200 == 0 or len(records) == len(rows):
                raw.progress(output, 'continuous_segment_coverage_'+part, samples=len(records), total=len(rows))
        raw.save_predictions(path, records)
        raw.write(receipt, {'binding': expected_binding, 'sha256': raw.sha(path)})
    require([(r['sample_id'], r['label']) for r in records] == identities, 'Coverage identities differ')
    if rebind:
        raw.write(receipt, {'binding': expected_binding, 'sha256': saved['sha256']})
        raw.progress(output, 'reused_preflight_coverage_'+part, samples=len(records), total=len(rows))
    raw.write(folder/(part+'_summary.json'), coverage_summary(records))
    return records


def make_models(source, ordered, settings, device):
    models = {n: PacketTemporalClassifier(source, ordered, n, settings['new_module_seed']) for n in ARMS}
    require(all(sum(p.numel() for p in m.parameters() if p.requires_grad) == settings['new_parameters_each']
                and all(not p.requires_grad for n,p in m.named_parameters() if not n.startswith('adjustment.'))
                for m in models.values()), 'Only the matched new modules may train')
    # Only the newly constructed modules are compared. Their tensors are on CPU
    # even when the frozen source was loaded on CUDA.
    common = models['P1'].adjustment.state_dict()
    require(all(all(torch.equal(v, common[k]) for k,v in m.adjustment.state_dict().items()) for m in models.values()),
            'Candidate initial tensors differ')
    for model in models.values():
        model.to(device)
    reference = PacketTemporalClassifier(source, ordered, 'P0').to(device)
    return models, reference


def optimizer(model, settings):
    params = list(model.adjustment.parameters())
    require({id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad}, 'Original parameter is trainable')
    return torch.optim.Adam([{'name': 'adjustment', 'params': params, 'lr': settings['new_learning_rate']}],
                            betas=tuple(settings['adam_betas']), eps=settings['adam_eps'], weight_decay=settings['weight_decay'])


def compare(records, after, before):
    per_class = {label: {'repaired': 0, 'regressed': 0, 'wrong_changed': 0} for label in training.metrics.LABELS}
    changed = []
    for r in records:
        a, b, y = r['predictions'][after], r['predictions'][before], r['label']
        if a != b:
            kind = 'repaired' if a == y else 'regressed' if b == y else 'wrong_changed'
            per_class[training.metrics.LABELS[y]][kind] += 1
            changed.append({**r, 'before': b, 'after': a, 'kind': kind})
    return {'counts': {k: sum(v[k] for v in per_class.values()) for k in ('repaired', 'regressed', 'wrong_changed')},
            'per_class': per_class}, changed


def metric(records, name):
    if not records:
        return None
    measured = training.metrics.metrics(records, name)
    measured['nll'] = -math.fsum(r['true_log_probability'][name] for r in records)/len(records)
    measured['source_comparison'] = compare(records, name, 'P0')[0]
    return measured


def grouped_metrics(records, name):
    return {'by_max_segment_length': {k: metric([r for r in records if r['coverage']['max_segment_group'] == k], name) for k in BUCKETS},
            'by_actual_shuffle': {k: metric([r for r in records if shuffle_group(r['coverage']) == k], name)
                                  for k in ('actually_shuffled', 'context_unshufflable', 'no_context')}}


def shuffle_group(coverage):
    return 'actually_shuffled' if coverage['shuffled_nodes'] else 'context_unshufflable' if coverage['context_nodes'] else 'no_context'


@torch.no_grad()
def evaluate(models, reference, data, rows, settings, device, coverage, output=None, phase='validation'):
    require(rows and rows[0]['partition'] in ('train', 'val') and all(r['partition'] == rows[0]['partition'] for r in rows),
            'Mixed or forbidden evaluation partition')
    all_models = {'P0': reference, **models}
    for model in all_models.values():
        model.eval()
    records = []
    loader = DataLoader(raw.GraphRows(data, rows, rows[0]['partition']), batch_size=settings['eval_batch_size'], shuffle=False,
                        num_workers=settings['workers'], generator=torch.Generator().manual_seed(242))
    for step, batch in enumerate(loader, 1):
        expected = rows[len(records):len(records)+batch.num_graphs]
        training.identity(batch, expected)
        links = topology(batch, device, settings['shuffle_seed'])
        for observed in links.coverage:
            require(observed == {k:v for k,v in coverage[observed['sample_id']].items() if k != 'label'},
                    'Actual topology differs from coverage receipt')
        batch = batch.to(device)
        scores = {n: m(batch, links) for n,m in all_models.items()}
        require(all(bool(torch.isfinite(s).all()) for s in scores.values()), 'Nonfinite evaluation')
        predicted = {n: s.argmax(-1).tolist() for n,s in scores.items()}
        log_y = {n: s.gather(1, batch.y.view(-1, 1)).flatten().tolist() for n,s in scores.items()}
        for i, row in enumerate(expected):
            records.append({'sample_id': row['sample_id'], 'label': row['label'],
                            'predictions': {n: p[i] for n,p in predicted.items()},
                            'true_log_probability': {n: p[i] for n,p in log_y.items()},
                            'coverage': coverage[row['sample_id']]})
        if output and (step == 1 or step % 200 == 0 or len(records) == len(rows)):
            raw.progress(output, phase, samples=len(records), total=len(rows))
    require(len(records) == len(rows), 'Incomplete evaluation')
    return records, {n: metric(records, n) for n in all_models}


def observe(models, reference, initial, data, rows, subset, settings, device, coverage, output, epoch):
    val, measured = evaluate(models, reference, data, rows['val'], settings, device, coverage, output, 'validation_'+str(epoch))
    fixed, fixed_metrics = evaluate(models, reference, data, subset, settings, device, coverage, output, 'fixed_train_'+str(epoch))
    folder = output/'observations'/('epoch_'+str(epoch))
    folder.mkdir(parents=True, exist_ok=True)
    raw.save_predictions(folder/'validation.jsonl.gz', val)
    raw.save_predictions(folder/'fixed_train.jsonl.gz', fixed)
    result = {}
    for n,m in {'P0': reference, **models}.items():
        result[n] = {**measured[n], 'fixed_train_nll': fixed_metrics[n]['nll'], 'groups': grouped_metrics(val, n)}
        if n != 'P0':
            result[n]['parameter_delta'] = diagnostic.parameter_delta(m, initial[n])
        raw.write(folder/(n+'.json'), result[n])
    return val, {n: result[n] for n in models}


def decision(best, settings, stage=50):
    require(stage in (50, 100), 'Only preregistered stage thresholds are supported')
    thresholds = settings['screen_gain_pp'] if stage == 50 else settings['extended_gain_pp']
    deltas = {n: 100*(best['P2']['macro_f1']-best[n]['macro_f1']) for n in ('P0', 'P1', 'P3')}
    focus_delta = {c: 100*(best['P2']['per_class'][c]['f1-score']-best['P0']['per_class'][c]['f1-score']) for c in settings['focus_classes']}
    checks = {n: deltas[n] >= thresholds[n] for n in deltas}
    checks['focus_classes'] = all(v >= -settings['focus_max_drop_pp'] for v in focus_delta.values())
    return {'stage_epochs': stage, 'deltas_macro_f1_pp': deltas, 'thresholds_pp': thresholds,
            'focus_class_f1_delta_pp': focus_delta, 'checks': checks, 'passed': all(checks.values()),
            'next_action': ('eligible_for_matched_extension_to_100' if stage == 50 else 'eligible_to_lock_replication_protocol')
                           if all(checks.values()) else 'stop_this_version',
            'automatic_extension': False, 'automatic_replication': False, 'test_authorized': False,
            'scope': 'validation_resource_allocation_not_statistical_significance'}


def gradient_probe(models, reference, data, rows, settings, device, output):
    rng = training.transaction.rng_state()
    try:
        batch = Batch.from_data_list([data.load(r) for r in rows])
        training.identity(batch, rows)
        links = topology(batch, device, settings['shuffle_seed'])
        batch = batch.to(device)
        with torch.no_grad():
            baseline = reference(batch, links)
            errors = {}
            for n,m in models.items():
                m.eval()
                scores = m(batch, links)
                errors[n] = float((scores-baseline).abs().max())
                require(torch.allclose(scores, baseline, atol=1e-5, rtol=1e-5)
                        and torch.equal(scores.argmax(-1), baseline.argmax(-1)), 'Epoch0 source mismatch')
        receipts = {}
        for name, original in models.items():
            m = deepcopy(original).train()
            opt = optimizer(m, settings)
            frozen = training.frozen_digest(m)
            steps = []
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                captured = []
                handle = m.packet_encoder.convs2.register_forward_pre_hook(lambda module, args: captured.append(args[0]['packet']))
                try:
                    scores = m(batch, links)
                finally:
                    handle.remove()
                m.eval()
                with torch.no_grad():
                    evaluated = m(batch, links)
                m.train()
                require(torch.allclose(scores.detach(), evaluated, atol=1e-5, rtol=1e-5)
                        and torch.equal(scores.argmax(-1), evaluated.argmax(-1)), 'Train/eval mismatch')
                loss = F.nll_loss(scores, batch.y.view(-1))
                loss.backward()
                require(bool(torch.isfinite(loss)) and len(captured) == 1 and captured[0].requires_grad,
                        'Frozen GNN detached the new module')
                require(all(p.grad is None for n,p in m.named_parameters() if not n.startswith('adjustment.')),
                        'Original parameter received gradients')
                gradients = {n: float(p.grad.norm()) if p.grad is not None else None for n,p in m.adjustment.named_parameters()}
                require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m.parameters())
                        and gradients['output.weight'] > 0, 'Invalid new-module gradients')
                if step == 1:
                    require(gradients['first.weight'] > 0 and gradients['second.weight'] > 0, 'Missing upstream temporal gradients')
                steps.append({'nll': float(loss.detach()), 'gradient_norms': gradients})
                opt.step()
            require(training.frozen_digest(m) == frozen, 'Frozen parameters/BN changed')
            changes = diagnostic.parameter_delta(m, training.transaction.cpu_state(original))
            require(changes['adjustment']['changed_elements'] > 0, 'No effective residual update')
            receipts[name] = {'passed': True, 'steps': steps, 'parameter_changes': changes, 'two_updates_discarded': True}
        raw.write(output/'gradient_probe.json', {'passed': True, 'epoch0_max_errors': errors, 'arms': receipts})
    finally:
        training.transaction.restore_rng(rng)
