"""Zero-update Q2 exchange replay and paired frozen H1/H2 evidence comparison."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import tempfile
import traceback

from filelock import FileLock
import torch
from torch import nn

import conditional_complement_training as training
import h1_h2_evidence_inputs as inputs
import h1_h2_evidence_probe as probe
from launch_representation_diagnosis import publish_snapshot
import run_class_query_screen as screen


OUTPUT = 'h1_h2_evidence_v1'
CODE = Path(__file__).resolve().parents[1]
CONFIG = CODE / 'configs' / (OUTPUT + '.json')
raw, require, transaction = screen.raw, screen.require, screen.transaction
archive = inputs.preflight.archive
ARMS = ('S0', 'S1', 'S2')
NAMES = ('Ordered', *ARMS)
PAIRS = (('S0', 'Ordered'), ('S1', 'Ordered'), ('S2', 'Ordered'),
         ('S1', 'S0'), ('S2', 'S0'), ('S2', 'S1'))
LABELS = screen.metrics.LABELS
PAIR = tuple(LABELS.index(name) for name in ('Benign', 'Spoofing'))
STATS = ('ordered', 'flow')
LAYER = {'S0': 'zero', 'S1': 'H2', 'S2': 'H1'}


class TrainingCache:
    def __init__(self, baseline, evidence):
        gate = baseline['gate']
        self.labels = baseline['labels'][gate]
        self.features = tuple(baseline[name][gate] for name in STATS) + tuple(evidence[name][gate] for name in ('H1', 'H2'))

    def batch(self, indices, device):
        rows = list(indices)
        return prepare_features(*(value[rows].to(device) for value in self.features)), self.labels[rows].to(device)


def prepare_features(ordered, flow, h1, h2):
    scores = torch.cat((ordered, flow), dim=1)
    return ordered, {name: torch.cat((scores, values), dim=1)
                     for name, values in (('zero', torch.zeros_like(h1)), ('H1', h1), ('H2', h2))}


def make_heads(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        common = nn.Sequential(nn.Linear(80, 32), nn.GELU(), nn.Linear(32, 8))
        nn.init.zeros_(common[-1].weight)
        nn.init.zeros_(common[-1].bias)
        heads = {name: nn.Sequential(nn.Linear(80, 32), nn.GELU(), nn.Linear(32, 8)) for name in ARMS}
    for head in heads.values():
        head.load_state_dict(common.state_dict(), strict=True)
    return heads


def loss_fn(name, head, features, labels):
    ordered, fields = features
    loss = nn.functional.cross_entropy(ordered + head(fields[LAYER[name]]), labels)
    return loss, {'nll': loss}


@torch.no_grad()
def evaluate(heads, baseline, evidence, zero=False):
    gate = baseline['gate']
    ordered, fields = prepare_features(*(baseline[name][gate] for name in STATS),
                                       *(evidence[name][gate] for name in ('H1', 'H2')))
    scores = {'Ordered': baseline['ordered']}
    for name, head in heads.items():
        head.eval()
        scores[name] = scores['Ordered'].clone()
        scores[name][gate] = ordered + head(fields[LAYER[name]])
        require(bool(torch.isfinite(scores[name]).all())
                and torch.equal(scores[name][~gate], scores['Ordered'][~gate])
                and (not zero or torch.equal(scores[name], scores['Ordered'])), 'Fallback or epoch-0 scores differ: ' + name)
    labels = baseline['labels'].tolist()
    pred = {name: x.argmax(1).tolist() for name, x in scores.items()}
    log_prob = {name: x.log_softmax(1).gather(1, baseline['labels'][:, None]).flatten().tolist()
                for name, x in scores.items()}
    return [{'sample_id': sid, 'label': y, 'triggered': active, 'valid_windows': count, 'flow_top2': candidates,
             'predictions': {name: pred[name][i] for name in NAMES},
             'true_log_probability': {name: log_prob[name][i] for name in NAMES}}
            for i, (sid, y, active, count, candidates) in enumerate(zip(baseline['ids'], labels, gate.tolist(),
                         baseline['lengths'].tolist(), baseline['candidates'].tolist()))]


def summarize(rows, epochs, groups):
    measured = {name: screen.measurement(rows, name) for name in NAMES}
    metadata = {name: [r for r in rows if r['triggered'] and predicate(r['valid_windows'])]
                for name, predicate in (('one', lambda n: n == 1), ('multiple', lambda n: n > 1))}
    cohorts = {'triggered': [r for r in rows if r['triggered']],
               'focus54': [r for r in rows if r['sample_id'] in groups['focus54']], **metadata}
    comparisons = {}
    for after, before in PAIRS:
        stats, _ = screen.compare(rows, after, before)
        stats['macro_f1_pp'] = 100 * (measured[after]['macro_f1'] - measured[before]['macro_f1'])
        stats['cohorts'] = {k: screen.compare(v, after, before)[0] for k, v in cohorts.items()}
        comparisons[after + '-' + before] = stats
    direction = {}
    for truth, wrong in (PAIR, PAIR[::-1]):
        row = {'errors': {n: measured[n]['confusion_matrix'][truth][wrong] for n in NAMES}, 'vs_Ordered': {}}
        for name in ARMS:
            repair, regression, redirected = 0, 0, 0
            for r in rows:
                if r['label'] == truth:
                    a, b = r['predictions'][name], r['predictions']['Ordered']
                    repair += int(a == truth and b == wrong)
                    regression += int(a == wrong and b == truth)
                    redirected += int(b == wrong and a not in (truth, wrong))
            row['vs_Ordered'][name] = {'repair': repair, 'regression': regression, 'wrong_to_third_class': redirected,
                                       'net_repair': repair - regression}
        direction[LABELS[truth] + '_to_' + LABELS[wrong]] = row
    net = {n: sum(row['vs_Ordered'][n]['net_repair'] for row in direction.values()) for n in ARMS}
    gain = {n: comparisons[n]['macro_f1_pp'] for n in ('S1-S0', 'S2-S0', 'S2-S1', 'S2-Ordered')}
    decision = {'h1_supported': gain['S2-S0'] > 0 and gain['S2-S1'] > 0 and gain['S2-Ordered'] >= 0 and net['S2'] > 0,
                'both_packet_sources_beat_scores': gain['S1-S0'] > 0 and gain['S2-S0'] > 0,
                'neither_packet_source_beats_scores': gain['S1-S0'] <= 0 and gain['S2-S0'] <= 0,
                'bidirectional_net_repairs_vs_ordered': net}
    return {'selected_epochs': epochs, 'validation': measured, 'compared': comparisons, 'directions': direction,
            'focus54_used_for_fit': False, 'test_access': False, 'decision': decision}


def render(result):
    lines = ['# 冻结 Q2 回放与 H1／H2 证据对照', '', '## Q2 第 1 轮候选互换', '',
             '|有效窗口|样本|注意力变化|汇总向量变化|候选分差变化|预测变化|', '|---|---:|---:|---:|---:|---:|']
    replay = result['q2']
    for key, title in (('zero', '0'), ('one', '1'), ('multiple', '多个')):
        row = replay['by_window_count'][key]
        stats = row['stages']
        flips = sum(row['swap_vs_q2'][metric] for metric in ('repair', 'regression', 'wrong_to_wrong'))
        changes = [stats[stage]['changed_above_threshold'] for stage in probe.STAGES]
        lines.append('|'+ '|'.join(map(str, [title, row['samples'], *changes, flips])) + '|')
    lines.extend(['', f"变化计数使用绝对差大于 `{replay['change_threshold']}`。互换仅发生在检索侧，分差按原始候选次序计算。",
                  '', '## S0／S1／S2 冻结证据对照', '', '|模型|最佳轮|验证 Macro-F1 %|相对 Ordered 修复|相对 Ordered 退步|',
                  '|---|---:|---:|---:|---:|'])
    evidence = result['evidence']
    for name in NAMES:
        stats = evidence['compared'].get(name + '-Ordered', {'repair': 0, 'regression': 0})
        lines.append(f"|{name}|{evidence['selected_epochs'][name]}|{100*evidence['validation'][name]['macro_f1']:.9f}"
                     f"|{stats['repair']}|{stats['regression']}|")
    lines.extend(['', '|错分方向|' + '|'.join(NAMES) + '|', '|---|' + '---:|' * len(NAMES)])
    for label, row in evidence['directions'].items():
        lines.append('|' + label.replace('_to_', ' → ') + '|' + '|'.join(str(row['errors'][n]) for n in NAMES) + '|')
    lines.extend(['', '|对照|全验证 Macro-F1 差值（百分点）|54 例修复|54 例退步|', '|---|---:|---:|---:|'])
    for name, row in evidence['compared'].items():
        focus = row['cohorts']['focus54']
        lines.append(f"|{name}|{row['macro_f1_pp']:+.6f}|{focus['repair']}|{focus['regression']}|")
    lines.extend(['', 'H1 晋级条件' + ('已满足。' if evidence['decision']['h1_supported'] else '未满足。'),
                  '', '本次拟合和选型仅使用 train/val。'])
    return '\n'.join(lines) + '\n'


def inputs_for_study(repo, remote, screen_config):
    aligned, report, flow_binding = inputs.load_alignment(repo, remote, screen_config)
    context = inputs.preflight.archive_inputs(repo, remote)
    require(flow_binding['flow_teacher_sha256'] == context['teacher_source']['weights_sha256']
            and flow_binding['ordered_weight_sha256'] == context['ordered_replay']['ordered_checkpoint_sha256'],
            'Frozen score sources differ from 1A')
    baseline = inputs.load_baseline(repo, remote, aligned, context, flow_binding, PAIR)
    nodes = inputs.archived_nodes(context)
    groups = screen.stage0_diagnostics(repo, remote)
    coverage = inputs.inventory(baseline, nodes, groups, LABELS)
    require(coverage['val']['focus54_triggered'] == 54, 'The locked focus54 cohort does not match the predicted trigger')
    return aligned, report, context, baseline, nodes, groups, coverage


def settings_for_fit(settings, coverage):
    size = coverage['train']['triggered']
    batches = len(transaction.PairedSampler(size, settings['batch_size'], settings['sampling_seed']))
    return {**settings, 'training_samples': size, 'updates_per_epoch': batches,
            'updates_per_arm': batches * settings['epochs']}


def verify_budget(state, settings):
    sampler = transaction.PairedSampler(settings['training_samples'], settings['batch_size'], settings['sampling_seed'])
    require(state['settings'] == settings and state['completed_epoch'] == settings['epochs']
            and state['updates'] == settings['updates_per_arm'] and state['epoch_updates'] == 0
            and [row['epoch'] for row in state['history']] == list(range(settings['epochs'] + 1)),
            'Incomplete paired budget')
    for entry in state['history'][1:]:
        sampler.start(entry['epoch'])
        require(entry['updates_per_arm'] == len(sampler) == settings['updates_per_epoch']
                and entry['samples_per_arm'] == sampler.size and entry['order_sha256'] == sampler.order_sha256
                and entry['cumulative_updates_per_arm'] == entry['epoch'] * len(sampler), 'Paired order differs')
        sampler.cursor = sampler.size
    require(state['sampler']['cursor'] == sampler.size and state['sampler']['order_sha256'] == sampler.order_sha256
            and torch.equal(sampler.generator.get_state(), state['sampler']['generator']), 'Final sampler differs')
    for name in ARMS:
        best = max(state['history'], key=lambda row: row['validation'][name]['macro_f1'])
        require(state['best'][name]['epoch'] == best['epoch']
                and state['best'][name]['validation'] == best['validation'][name], 'Best checkpoint differs: ' + name)
        opt = state['optimizers'][name]
        require(opt['state'] and all(int(value['step']) == state['updates'] for value in opt['state'].values())
                and all(p['lr'] == settings['learning_rate'] and list(p['betas']) == settings['adam_betas']
                        and p['eps'] == settings['adam_eps'] and p['weight_decay'] == settings['weight_decay']
                        for p in opt['param_groups']), 'Optimizer budget differs: ' + name)


def code_binding(settings):
    names = ('scripts/h1_h2_evidence_inputs.py', 'scripts/h1_h2_evidence_probe.py',
             'scripts/run_h1_h2_evidence.py', 'scripts/launch_h1_h2_evidence.sh', 'configs/h1_h2_evidence_v1.json')
    return {'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CODE, text=True).strip(),
            'files_sha256': {name: hashlib.sha256((CODE / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                             for name in names}, 'settings_sha256': archive.canonical_sha(settings)}


def partition_binding(values):
    eligible = [sid for sid, gate in zip(values['ids'], values['gate'].tolist()) if gate]
    return {'projection_sha256': values['projection_sha256'], 'eligible_identity_sha256': archive.canonical_sha(eligible)}


def data_binding(baseline, evidence):
    return {part: {**partition_binding(values), 'evidence_state_sha256': raw.state_digest(evidence[part])}
            for part, values in baseline.items()}


def fit_study(output, baseline, evidence, settings, binding, groups):
    device = torch.device('cpu')
    heads = make_heads(settings['seed'])
    def observe(current, epoch):
        rows = evaluate(current, baseline['val'], evidence['val'], zero=epoch == 0)
        path = output / 'epochs' / f'{epoch:02d}.jsonl.gz'
        path.parent.mkdir(exist_ok=True)
        raw.save_predictions(path, rows)
        return {n: [r['predictions'][n] for r in rows] for n in ARMS}, {n: screen.measurement(rows, n) for n in NAMES}

    state = training.fit(heads, TrainingCache(baseline['train'], evidence['train']), settings, binding,
                         device, output, loss_fn, optimizer_fn=screen.optimizer, evaluate_epoch=observe)
    verify_budget(state, settings)
    for name, head in heads.items():
        head.load_state_dict(state['best'][name]['state'], strict=True)
    selected = evaluate(heads, baseline['val'], evidence['val'])
    require(all([r['predictions'][name] for r in selected] == state['best'][name]['predictions'] for name in ARMS),
            'Selected checkpoint replay differs')
    raw.save_predictions(output / 'selected_validation.jsonl.gz', selected)
    raw.write(output / 'history.json', state['history'])
    for after, before in PAIRS:
        folder = output / 'changes'
        folder.mkdir(exist_ok=True)
        raw.save_predictions(folder / f'{after}-{before}.jsonl.gz', screen.compare(selected, after, before)[1])
    transaction.atomic_save(output / 'validation_evidence.pt', evidence['val'])
    return summarize(selected, {'Ordered': 0, **{n: state['best'][n]['epoch'] for n in ARMS}}, groups)


def run(repo, data_root, remote, output, work, settings):
    result, screen_config, checkpoint, receipts = inputs.open_screen(repo, remote, settings)
    aligned, report, context, baseline, nodes, groups, coverage = inputs_for_study(repo, remote, screen_config)
    raw.write(output / 'coverage.json', coverage)
    raw.write(output / 'status.json', {'status': 'replay_q2', 'test_access': False})
    graphs = None

    def open_graphs():
        nonlocal graphs
        if graphs is None:
            graphs = inputs.FrozenGraphs(repo, data_root, work, aligned, report, context)
        return graphs

    cache, replay_source = probe.load_validation_cache(repo, receipts['val'], screen_config, aligned['val'], context,
                                                       open_graphs, output)
    require(torch.equal(cache.candidates, baseline['val']['candidates']), '1B and evidence candidate order differs')
    q2_device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if q2_device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    swap_rows, q2_summary = probe.replay(cache, result, checkpoint, replay_source, screen_config, settings, groups, q2_device)
    raw.save_predictions(output / 'q2_candidate_exchange.jsonl.gz', swap_rows)
    raw.write(output / 'q2_candidate_exchange.json', q2_summary)
    del cache
    q2_validation_reads = graphs.guard['val'] if graphs is not None else 0
    raw.write(output / 'status.json', {'status': 'prepare_triggered_evidence', 'test_access': False})
    extraction_key = {'protocol': code_binding(settings), 'partitions': {
        part: {'projection_sha256': values['projection_sha256'], 'cohort_sha256': report['cohort_sha256'][part]}
        for part, values in baseline.items()}}
    evidence_path, receipt_path = work / 'triggered_evidence.pt', work / 'extraction.json'
    if evidence_path.exists() and receipt_path.exists():
        extraction = raw.read(receipt_path)
        require(extraction['key'] == extraction_key and extraction['sha256'] == raw.sha(evidence_path),
                'Existing triggered evidence differs')
        evidence = torch.load(evidence_path, weights_only=True, map_location='cpu')
    else:
        evidence, missing = inputs.make_means(baseline, aligned, nodes, open_graphs,
                                              screen_config['raw_batch_size'], output)
        counts = {'train': missing['train'], 'val': missing['val'] + q2_validation_reads, 'test': 0}
        require(counts == (dict(graphs.guard) if graphs is not None else dict.fromkeys(counts, 0)),
                'Unexpected raw graph reads')
        if graphs is not None:
            graphs.verify()
        transaction.atomic_save(evidence_path, evidence)
        extraction = {'key': extraction_key, 'sha256': raw.sha(evidence_path),
                      'evidence_raw_graph_reads': {**missing, 'test': 0},
                      'frozen_state_sha256': {n: report['frozen_state_sha256'][n] for n in ('Ordered', 'Flow_head')}}
        raw.write(receipt_path, extraction)
    if graphs is not None:
        graphs.verify()
    torch.set_num_threads(1)
    for part, tensors in evidence.items():
        require(all(t.shape == (len(aligned[part]), 64) and bool(torch.isfinite(t).all())
                    and int(t[~baseline[part]['gate']].count_nonzero()) == 0 for t in tensors.values()),
                'Invalid or out-of-trigger representations: ' + part)
    fit_settings = settings_for_fit(settings, coverage)
    binding = {**code_binding(fit_settings), 'inputs': data_binding(baseline, evidence),
               'q2_state_sha256': q2_summary['receipt']['checkpoint_state_sha256']}
    inputs.sources.immutable(output / 'config.json', fit_settings)
    inputs.sources.immutable(output / 'protocol_lock.json', binding)
    raw.write(output / 'extraction.json', {**extraction, 'q2_raw_validation_reads': q2_validation_reads})
    raw.write(output / 'status.json', {'status': 'fit_paired_heads', 'test_access': False})
    study = fit_study(output, baseline, evidence, fit_settings, binding, groups)
    combined = {'q2': q2_summary, 'evidence': study, 'coverage': coverage}
    raw.write(output / 'summary.json', combined)
    (output / 'report.md').write_text(render(combined), encoding='utf-8')
    raw.write(output / 'status.json', {'status': 'completed', 'test_access': False})


def audit(repo, remote, commit, settings):
    names = ['config.json', 'protocol_lock.json', 'status.json', 'summary.json', 'report.md', 'coverage.json',
             'extraction.json', 'q2_candidate_exchange.json', 'q2_candidate_exchange.jsonl.gz',
             'history.json', 'recovery.pt', 'selected_validation.jsonl.gz', 'validation_evidence.pt']
    names.extend(f'{n}/{stage}.pt' for n in ARMS for stage in ('epoch0', 'best', 'last'))
    names.extend(f'epochs/{epoch:02d}.jsonl.gz' for epoch in range(settings['epochs'] + 1))
    names.extend(f'changes/{a}-{b}.jsonl.gz' for a, b in PAIRS)
    view = inputs.prior.snapshot(repo, remote, commit, OUTPUT, names)
    screen_result, screen_config, checkpoint, receipts = inputs.open_screen(repo, remote, settings)
    _, report, _, baseline, _, groups, coverage = inputs_for_study(repo, remote, screen_config)
    fit_settings = settings_for_fit(settings, coverage)
    state = view.tensor('recovery.pt')
    binding = view.json('protocol_lock.json')
    require(view.json('config.json') == fit_settings and binding == state['binding']
            and binding['settings_sha256'] == archive.canonical_sha(fit_settings)
            and view.json('status.json') == {'status': 'completed', 'test_access': False}
            and view.json('coverage.json') == coverage and view.json('history.json') == state['history'],
            'Readback config, scope or history differs')
    verify_budget(state, fit_settings)
    extraction = view.json('extraction.json')
    expected_reads = {part: coverage[part]['needs_h1_h2_extraction'] for part in inputs.PARTITIONS}
    require(extraction['evidence_raw_graph_reads'] == {**expected_reads, 'test': 0}
            and extraction['frozen_state_sha256'] == {n: report['frozen_state_sha256'][n] for n in ('Ordered', 'Flow_head')},
            'Frozen weights or triggered raw-graph budget differs')
    for part in inputs.PARTITIONS:
        require(all(binding['inputs'][part][k] == v for k, v in partition_binding(baseline[part]).items()),
                'Readback predicted trigger or source scores differ: ' + part)
    swap_rows = view.rows('q2_candidate_exchange.jsonl.gz')
    receipt = view.json('q2_candidate_exchange.json')['receipt']
    original_rows = screen_result.rows('selected_validation.jsonl.gz')
    require(len(swap_rows) == len(original_rows) == receipt['samples'] == 13446
            and receipt['checkpoint_state_sha256'] == binding['q2_state_sha256'] == raw.state_digest(checkpoint['state'])
            and receipt['prediction_mismatches'] == receipt['optimizer_updates'] == 0 and receipt['test_access'] is False
            and receipt.get('sha256', receipt.get('original_sha256')) == receipts['val']['sha256']
            and extraction['q2_raw_validation_reads'] == (0 if receipt['kind'] == 'audited_1b_packed_validation' else 13446),
            'Q2 replay receipt differs')
    max_delta = 0.
    for i, (row, gold) in enumerate(zip(swap_rows, original_rows)):
        require(all(row[key] == gold[key] for key in ('sample_id', 'label', 'valid_windows'))
                and all(row['predictions'][n] == gold['predictions'][n] for n in ('Ordered', 'Q2'))
                and row['candidates'] == baseline['val']['candidates'][i].tolist()
                and all(math.isfinite(row[key]) and row[key] >= 0 for key in probe.STAGES)
                and abs(row['swapped_margin'] - row['margin']) == row['margin_abs_delta'], 'Q2 replay row differs')
        max_delta = max(max_delta, abs(row['original_true_log_probability'] - gold['true_log_probability']['Q2']))
    require(max_delta == receipt['max_abs_original_true_log_probability_difference']
            and max_delta <= settings['swap_replay_log_probability_atol'], 'Q2 replay score difference changed')
    replay = {'receipt': receipt, **probe.summarize(swap_rows, settings, groups)}
    require(view.json('q2_candidate_exchange.json') == replay, 'Q2 summary differs after readback')

    reference = baseline['val']
    validation = view.tensor('validation_evidence.pt')
    val_binding = data_binding({'val': reference}, {'val': validation})['val']
    require(val_binding == binding['inputs']['val'], 'Validation evidence differs')
    heads = make_heads(settings['seed'])
    for name, head in heads.items():
        epoch0 = view.tensor(f'{name}/epoch0.pt')
        require(epoch0['binding'] == binding and epoch0['epoch'] == 0
                and raw.state_digest(epoch0['state']) == raw.state_digest(head.state_dict()), 'Zero head state differs')
        best, last = (view.tensor(f'{name}/{stage}.pt') for stage in ('best', 'last'))
        require(best['binding'] == last['binding'] == binding and best['epoch'] == state['best'][name]['epoch']
                and best['predictions'] == state['best'][name]['predictions']
                and raw.state_digest(best['state']) == raw.state_digest(state['best'][name]['state'])
                and raw.state_digest(last['state']) == raw.state_digest(state['models'][name]), 'Saved head differs')
        head.load_state_dict(best['state'], strict=True)
    selected = view.rows('selected_validation.jsonl.gz')
    recomputed = evaluate(heads, reference, validation)
    require(recomputed == selected, 'Readback selected-head replay differs')
    for entry in state['history']:
        epoch = entry['epoch']
        rows = view.rows(f'epochs/{epoch:02d}.jsonl.gz')
        require(len(rows) == len(selected), 'Epoch cohort size differs')
        for row, original in zip(rows, selected):
            require(all(row[key] == original[key] for key in ('sample_id', 'label', 'triggered', 'valid_windows', 'flow_top2'))
                    and row['predictions']['Ordered'] == original['predictions']['Ordered']
                    and (epoch > 0 and row['triggered'] or all(v == row['predictions']['Ordered']
                                                             for v in row['predictions'].values())), 'Epoch fallback or cohort differs')
        for name in NAMES:
            require(screen.measurement(rows, name) == entry['validation'][name], 'Readback epoch metrics differ')
            if name in ARMS and epoch == state['best'][name]['epoch']:
                require([r['predictions'][name] for r in rows] == state['best'][name]['predictions']
                        == [r['predictions'][name] for r in selected], 'Readback best predictions differ')
    for a, b in PAIRS:
        require(view.rows(f'changes/{a}-{b}.jsonl.gz') == screen.compare(selected, a, b)[1], 'Paired changes differ')
    study = summarize(selected, {'Ordered': 0, **{n: state['best'][n]['epoch'] for n in ARMS}}, groups)
    combined = {'q2': replay, 'evidence': study, 'coverage': coverage}
    require(combined == view.json('summary.json')
            and render(combined) == view.data('report.md').decode().replace('\r\n', '\n'), 'Readback report differs')
    return {'passed': True, 'result_commit': commit, 'q2_replay_rows_verified': len(swap_rows),
            'q2_trace_statistics_recomputed': True, 'q2_new_raw_graph_replay_during_readback': False,
            'full_validation_recomputed': len(selected), 'epochs_verified': [0, settings['epochs']],
            'updates_per_arm': state['updates'], 'test_access': False, 'decision': study['decision']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--remote', default='origin')
    parser.add_argument('--publish', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inventory-only', action='store_true')
    mode.add_argument('--audit', metavar='COMMIT')
    mode.add_argument('--publish-only', action='store_true')
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = repo / 'outputs' / OUTPUT
    work = repo / 'tmp' / OUTPUT
    work.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(work)
    settings = raw.read(CONFIG)
    require(settings['seed'] == 42 and settings['epochs'] == 30 and tuple(settings['classes']) == ('Benign', 'Spoofing')
            and not (settings['test_access'] or settings['automatic_feedback'] or settings['automatic_extension']),
            'The registered frozen evidence scope differs')
    torch.set_num_threads(1)
    raw.seed_all(settings['seed'])
    if args.inventory_only:
        coverage = inputs_for_study(repo, args.remote, raw.read(screen.CONFIG))[-1]
        print(json.dumps(coverage, ensure_ascii=False, indent=2))
        return
    if args.audit:
        print(json.dumps(audit(repo, args.remote, args.audit, settings), indent=2))
        return
    receipts = output / 'publication'
    receipts.mkdir(parents=True, exist_ok=True)
    lookup = subprocess.run(['git', 'remote', 'get-url', args.remote], cwd=repo, capture_output=True, text=True)
    url = lookup.stdout.strip() if lookup.returncode == 0 else args.remote

    def publish(stage):
        return publish_snapshot(CODE, repo, receipts, archive.lfs_environment(repo), url, stage, output_name=OUTPUT)

    def interrupt(signum, frame):
        raise InterruptedError('Signal ' + str(signum))

    with FileLock(str(work / 'run.lock'), timeout=0):
        previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            finished = (output / 'status.json').is_file() and raw.read(output / 'status.json')['status'] == 'completed'
            require(finished or not args.publish_only, 'Experiment has no completed report to publish')
            if not finished:
                run(repo, args.data_root, args.remote, output, work, settings)
        except BaseException:
            (output / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
            if args.publish and not args.publish_only:
                for sig in previous:
                    signal.signal(sig, signal.SIG_IGN)
                try:
                    publish('interrupted')
                except Exception:
                    (receipts / 'publication_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        if args.publish or args.publish_only:
            try:
                commit = publish('snapshot')
                raw.write(receipts / 'github_audit.json', audit(repo, args.remote, commit, settings))
                publish('audit_receipt')
            except Exception:
                (receipts / 'publication_failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
                raise


if __name__ == '__main__':
    main()
