"""Replay Q2 with the two candidate codes exchanged only in the retrieval step."""
import torch
from torch.nn import functional as F

import class_query_screen_cache as cache_io
import run_class_query_screen as screen
from xgnid.class_query_preflight import QueryCorrection


raw, require = cache_io.raw, cache_io.require
STAGES = ('attention_max_abs_delta', 'read_max_abs_delta', 'margin_abs_delta')


def load_validation_cache(repo, receipt, config, aligned, context, open_graphs, output):
    path = repo / 'tmp' / 'class_query_screen_v1_cache' / 'val.pt'
    if path.is_file():
        require(raw.sha(path) == receipt['sha256'], '1B validation cache hash differs from the audited result')
        values = torch.load(path, map_location='cpu', weights_only=True)
        replay_source = {'kind': 'audited_1b_packed_validation', 'sha256': receipt['sha256']}
    else:
        graphs = open_graphs()
        values = cache_io.build_partition(graphs.data, graphs.rows['val'], aligned, 'val', graphs.model,
                                          graphs.teacher, graphs.device, config, output)
        replay_source = {'kind': 'rebuilt_1b_h2_and_fields_on_locked_raw_validation',
                         'original_sha256': receipt['sha256']}
    cache = cache_io.check_cache(values, aligned, context['validation_top2'])
    require(len(cache.ids) == receipt['samples'] and len(cache.tokens) == receipt['valid_windows'],
            'Q2 validation cache size differs from the audit')
    return cache, replay_source


def replay_batch(model, features):
    ordered, flow, candidates, tokens, groups, lengths, has_step = features
    original_read, original_weights = model.retrieve(candidates, tokens, groups, lengths)
    swapped_read, swapped_weights = model.retrieve(candidates.flip(1), tokens, groups, lengths)
    # Keep the correction head's original, ordered candidate context in both calls.
    head_context = torch.cat((ordered, flow, F.one_hot(candidates, 8).flatten(1).to(flow.dtype)), dim=1)

    def correct(read):
        delta = model.correction(torch.cat((head_context, read), dim=1))
        return torch.where(has_step[:, None], ordered + delta, ordered)

    original, swapped = correct(original_read), correct(swapped_read)
    require(torch.equal(original, model(*features)), 'Instrumented Q2 differs from its normal forward')
    require(torch.equal(original[~has_step], ordered[~has_step])
            and torch.equal(swapped[~has_step], ordered[~has_step]), 'Q2 zero-window fallback changed')
    one = lengths == 1
    require(torch.equal(original_weights[one[groups]], swapped_weights[one[groups]])
            and torch.equal(original_read[one], swapped_read[one])
            and torch.equal(original[one], swapped[one]), 'Single-window query exchange changed the read or decision')
    attention_change = (original_weights - swapped_weights).abs().amax(1)
    attention_max = torch.segment_reduce(attention_change, 'max', lengths=lengths, axis=0).clamp_min(0)
    read_max = (original_read - swapped_read).abs().amax(1)
    margin = original.gather(1, candidates).diff(dim=1).neg().flatten()
    swapped_margin = swapped.gather(1, candidates).diff(dim=1).neg().flatten()
    return original, swapped, attention_max, read_max, margin, swapped_margin


@torch.no_grad()
def replay(cache, snapshot, checkpoint, replay_source, config, settings, groups, device):
    model = QueryCorrection('Q2', settings['seed']).requires_grad_(False).to(device).eval()
    model.load_state_dict(checkpoint['state'], strict=True)
    before = raw.state_digest(model.state_dict())
    selected = snapshot.rows('selected_validation.jsonl.gz')
    require(len(cache.ids) == len(selected) == len(checkpoint['predictions']), 'Q2 replay cohort size differs')
    rows = []
    tolerance = settings['swap_replay_log_probability_atol']
    maximum = 0.
    for start in range(0, len(cache.ids), config['eval_batch_size']):
        stop = min(len(cache.ids), start + config['eval_batch_size'])
        features, labels = cache.batch(range(start, stop), device)
        base, swap, weight, read, m0, m1 = replay_batch(model, features)
        require(all(bool(torch.isfinite(x).all()) for x in (base, swap, weight, read, m0, m1)),
                'Nonfinite Q2 replay')
        like = base.log_softmax(1).gather(1, labels[:, None]).flatten().tolist()
        predictions, exchanged = base.argmax(1).tolist(), swap.argmax(1).tolist()
        labels, weight, read, m0, m1 = (x.tolist() for x in (labels, weight, read, m0, m1))
        for i, sid in enumerate(cache.ids[start:stop]):
            old = selected[start + i]
            label, length = labels[i], int(cache.lengths[start + i])
            predicted, swapped = predictions[i], exchanged[i]
            original = int(cache.ordered[start + i].argmax())
            require((old['sample_id'], old['label'], old['valid_windows'], old['predictions']['Ordered'],
                     old['predictions']['Q2']) == (sid, label, length, original, predicted)
                    and predicted == checkpoint['predictions'][start + i], 'Q2 epoch 1 validation replay differs: ' + sid)
            log_delta = abs(like[i] - old['true_log_probability']['Q2'])
            maximum = max(maximum, log_delta)
            margin, swapped_margin = m0[i], m1[i]
            rows.append({'sample_id': sid, 'label': label, 'valid_windows': length,
                         'candidates': cache.candidates[start + i].tolist(),
                         'predictions': {'Ordered': original, 'Q2': predicted, 'Q2_swap': swapped},
                         'attention_max_abs_delta': weight[i], 'read_max_abs_delta': read[i],
                         'margin': margin, 'swapped_margin': swapped_margin,
                         'margin_abs_delta': abs(swapped_margin - margin),
                         'original_true_log_probability': like[i]})
    require(maximum <= tolerance, 'Q2 replay does not reproduce archived validation log probabilities')
    require(before == raw.state_digest(model.state_dict()), 'The Q2 checkpoint changed during zero-update replay')
    receipt = {**replay_source, 'epoch': checkpoint['epoch'], 'checkpoint_state_sha256': before,
               'samples': len(rows), 'max_abs_original_true_log_probability_difference': maximum,
               'prediction_mismatches': 0, 'optimizer_updates': 0, 'test_access': False}
    return rows, {'receipt': receipt, **summarize(rows, settings, groups)}


def summarize(rows, settings, groups):
    threshold = settings['swap_change_threshold']

    def summarize_group(subset):
        stage_stats = {}
        for name in STAGES:
            values = torch.tensor([r[name] for r in subset], dtype=torch.float64)
            stage_stats[name] = {'changed_above_threshold': int((values > threshold).sum()),
                                 'nonzero': int((values > 0).sum()), 'maximum': float(values.max()) if len(values) else 0.,
                                 'median': float(values.quantile(.5)) if len(values) else 0.,
                                 'p95': float(values.quantile(.95)) if len(values) else 0.}
        weight_only = sum(r[STAGES[0]] > threshold >= r[STAGES[1]] for r in subset)
        read_without_margin = sum(r[STAGES[1]] > threshold >= r[STAGES[2]] for r in subset)
        return {'samples': len(subset), 'stages': stage_stats, 'attention_change_without_read_change': weight_only,
                'read_change_without_margin_change': read_without_margin,
                'margin_sign_changes': sum((r['margin'] > 0) != (r['swapped_margin'] > 0)
                                           or (r['margin'] < 0) != (r['swapped_margin'] < 0) for r in subset),
                'swap_vs_q2': screen.compare(subset, 'Q2_swap', 'Q2')[0]}

    by_window = {
        'zero': summarize_group([r for r in rows if r['valid_windows'] == 0]),
        'one': summarize_group([r for r in rows if r['valid_windows'] == 1]),
        'multiple': summarize_group([r for r in rows if r['valid_windows'] > 1]),
    }
    for key in ('zero', 'one'):
        require(all(stage['nonzero'] == 0 for stage in by_window[key]['stages'].values())
                and not any(r['predictions']['Q2'] != r['predictions']['Q2_swap']
                            for r in rows if r['valid_windows'] == (0 if key == 'zero' else 1)),
                'Single/zero-window control failed: ' + key)
    return {'change_threshold': threshold, 'by_window_count': by_window,
            'focus54_multiple_windows': summarize_group([r for r in rows if r['valid_windows'] > 1
                                                         and r['sample_id'] in groups['focus54']])}
