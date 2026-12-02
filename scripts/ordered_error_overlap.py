"""Recompute seed42 validation error intersections from locked Git snapshots."""
import argparse
from collections import Counter
import gzip
from itertools import combinations
import json
import math
from pathlib import Path
from hashlib import sha256
import re
import subprocess
import sys


OUTPUT = 'ordered_error_overlap_v1'
LOCK = 'b6ca40cfb1abef54c669bdcf932ce95bdd272a66'
STABILITY = '5f3975aeecd41c8c1150b97f88813b7ea703e54d'
CONDITIONAL = '74a3299fd7d14932d97797f3379519d6057de30a'
TEMPORAL = 'e03cd4ba65ebd49bea2318a01b74a853e52b45f9'
MODELS = ('Frozen Single', 'Ordered', 'T0', 'P1')
CONTROLS = ('Frozen Single', 'T0', 'P1')
DIRECTIONS = (('WebBased', 'Recon'), ('Recon', 'WebBased'), ('Benign', 'Spoofing'), ('Spoofing', 'Benign'))
BUCKETS = ('1', '2', '3-4', '5-6', '7+')
PUBLISHED = 'outputs/' + OUTPUT + '/'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo)


def digest(payload):
    return sha256(payload).hexdigest()


def canonical_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode()


def jsonl_bytes(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in rows).encode()


def identities(rows):
    return [(r['sample_id'], r['label']) for r in rows]


def bracket(length):
    if length <= 2:
        return str(length)
    if length <= 4:
        return '3-4'
    return '5-6' if length <= 6 else '7+'


def packet_profile(coverage):
    lengths = coverage['segment_lengths']
    require(lengths and all(type(n) is int and n > 0 for n in lengths), 'Invalid segment lengths')
    nodes = sum(lengths)
    links = sum(n-1 for n in lengths)
    max_length = max(lengths)
    two_step = sum(max(0, n-2) for n in lengths)
    require(nodes == coverage['nodes'] and len(lengths) == coverage['segments']
            and links == coverage['valid_links'] == coverage['context_nodes']
            and two_step == coverage['true_two_step_contexts']
            and bracket(max_length) == coverage['max_segment_group']
            and 0 <= coverage['shuffled_nodes'] <= links, 'Inconsistent archived Packet coverage')
    return {'packet_count': nodes, 'segment_lengths': lengths, 'longest_segment': max_length,
            'longest_segment_group': bracket(max_length), 'valid_adjacent_edges': links,
            'possible_adjacent_edges': nodes-1, 'valid_adjacent_edge_coverage': links/(nodes-1) if nodes > 1 else None,
            'true_two_step_contexts': two_step, 'shuffled_nodes': coverage['shuffled_nodes']}


def load_inputs(repo, remote):
    refs = (LOCK, STABILITY, CONDITIONAL, TEMPORAL)
    missing = [ref for ref in refs if subprocess.run(
        ['git', 'cat-file', '-e', ref+'^{commit}'], cwd=repo, capture_output=True).returncode]
    if missing:
        git(repo, 'fetch', '--no-tags', '--depth=1', remote, *missing)

    records = {}

    def read(ref, path):
        payload = git(repo, 'show', ref+':outputs/'+path)
        records[path] = {'commit': ref, 'sha256': digest(payload), 'bytes': len(payload)}
        return payload

    def read_json(ref, path):
        return json.loads(read(ref, path))

    def read_predictions(ref, path, expected_sha):
        payload = read(ref, path)
        require(digest(payload) == expected_sha, 'Prediction or coverage bytes changed: '+path)
        return [json.loads(line) for line in gzip.decompress(payload).splitlines()]

    def weight_pointer(ref, path, expected_sha):
        pointer = read(ref, path).splitlines()
        require(len(pointer) == 3 and pointer[0] == b'version https://git-lfs.github.com/spec/v1'
                and pointer[1] == b'oid sha256:'+expected_sha.encode() and pointer[2].startswith(b'size '),
                'Best-checkpoint LFS pointer differs: '+path)
        return {'commit': ref, 'path': 'outputs/'+path, 'checkpoint_sha256': expected_sha}

    lock_path = 'fixed_transition_final_test_v1/checkpoint_lock.json'
    lock = read_json(LOCK, lock_path)
    require(canonical_digest(lock) == '41e039e20a6408eea0457e50fd81878bd94c763a6873a375c52472cb030894ca'
            and lock['source_result_commit'] == STABILITY, 'Checkpoint selection lock changed')
    labels = lock['labels']
    source = lock['seeds']['42']
    cohort_sha = lock['validation_cohort_sha256']
    selections, predictions, published_metrics = {}, {}, {}
    for name, key, expected_sha in (
        ('Frozen Single', 'frozen_single', '91ae8e3cb258cf0dde0f4a881f02f836d057485f01982921b6ec44445fbdb2fd'),
        ('Ordered', 'joint_ordered', '090f9172e79715e9dedf6d34484bac3395617bef88135719c90c46f1c2129fa5'),
    ):
        locked = source['models'][key]
        require(locked['source_result_commit'] == STABILITY and locked['labels'] == labels, 'Wrong validation source')
        path = locked['validation_predictions_path']
        predictions[name] = read_predictions(STABILITY, path, expected_sha)
        selections[name] = {**weight_pointer(STABILITY, locked['path'], locked['sha256']),
                            'epoch': locked['epoch'], 'predictions_path': 'outputs/'+path}
        published_metrics[name] = locked['validation']

    conditional = 'conditional_complement_v1/seed42/'
    temporal = 'packet_temporal_specialization_v1/'
    cc = read_json(CONDITIONAL, conditional+'summary.json')
    packet = read_json(TEMPORAL, temporal+'summary.json')
    for ref, prefix, summary in ((CONDITIONAL, conditional, cc), (TEMPORAL, temporal, packet)):
        provenance = read_json(ref, prefix+'provenance.json')
        final = read_json(ref, prefix+'final_verification.json')
        require(summary['backbone_seed'] == 42 and summary['partition'] == 'val'
                and summary['test_evaluated'] is False and final['passed'] and final['test_graph_loads'] == 0
                and provenance['source'] == source['source_binding']
                and provenance['sample_identity_sha256']['val'] == cohort_sha
                and provenance['source_weights']['joint_ordered'] == selections['Ordered']['checkpoint_sha256'],
                'Source, partition, or validation cohort changed at '+prefix)
    require(cc['metadata']['cc_t0']['best_epoch'] == 71 and packet['models']['P1']['best_epoch'] == 49,
            'Published candidate selection changed')
    path = conditional+'validation/cc_t0_predictions.jsonl.gz'
    predictions['T0'] = read_predictions(CONDITIONAL, path, '4de9494783a20660a7cc3228db8dfc506bb370b14bb96f5e43908a5def5032e7')
    selections['T0'] = {**weight_pointer(CONDITIONAL, conditional+'cc_t0/best.pt',
        '0f6b2ed164dbaf44a37c9ad3dde86100f99b9e5d93cf163237635626166784e2'), 'epoch': 71, 'predictions_path': 'outputs/'+path}
    published_metrics['T0'] = cc['metrics']['cc_t0']
    path = temporal+'selected_validation.jsonl.gz'
    selected = read_predictions(TEMPORAL, path, '989666d0d61009761dbe6de68eeffe2e05cd04e616696c4d7350e4ba64300aa8')
    selections['P1'] = {**weight_pointer(TEMPORAL, temporal+'P1/best.pt',
        'f32508b6c7231287075009276429a6fea8d12a98df7aa459443ea3444583ce2d'), 'epoch': 49, 'predictions_path': 'outputs/'+path}
    published_metrics['P1'] = packet['best']['P1']
    coverage_path = temporal+'coverage/val.jsonl.gz'
    receipt = read_json(TEMPORAL, temporal+'coverage/val_receipt.json')
    require(receipt['binding']['cohort_sha256'] == cohort_sha
            and receipt['binding']['source'] == read_json(TEMPORAL, temporal+'provenance.json'), 'Coverage provenance changed')
    coverage = read_predictions(TEMPORAL, coverage_path, receipt['sha256'])
    cc_reference = read_predictions(CONDITIONAL, conditional+'validation/source_ordered_predictions.jsonl.gz',
                                    '3002c897fe8f96a8833e49c45dfd4d7bd8dbeeb9af3afcb716f4805b9b561885')
    require(cc_reference == predictions['Ordered'], 'Conditional Ordered export differs from locked Ordered')
    ids = identities(predictions['Ordered'])
    require(len(ids) == 13446 and len({sid for sid, _ in ids}) == len(ids)
            and canonical_digest(ids) == cohort_sha, 'Wrong validation cohort identity')
    for name, rows in [*predictions.items(), ('temporal predictions', selected), ('coverage', coverage)]:
        require(identities(rows) == ids, 'Validation ID, label or order differs: '+name)

    aligned = []
    for idx, (sid, y) in enumerate(ids):
        row_pred = {name: rows[idx]['prediction'] for name, rows in predictions.items()}
        row_pred['P1'] = selected[idx]['predictions']['P1']
        require(selected[idx]['predictions']['P0'] == row_pred['Ordered'] and selected[idx]['coverage'] == coverage[idx],
                'Temporal export disagrees with Ordered or coverage at row '+str(idx+1))
        require(type(y) is int and y in range(len(labels))
                and all(type(pred) is int and pred in range(len(labels)) for pred in row_pred.values()), 'Invalid labels')
        aligned.append({'sample_id': sid, 'label': labels[y], 'predictions': {n: labels[row_pred[n]] for n in MODELS},
                        'packet': packet_profile(coverage[idx])})
    source_report = {'partition': 'val', 'seed': 42, 'samples': len(aligned), 'class_order': labels,
                     'cohort_sha256': cohort_sha, 'source_binding': source['source_binding'],
                     'source_files': records, 'selected_checkpoints': selections,
                     'coverage_path': 'outputs/'+coverage_path, 'new_optimizer_updates': 0,
                     'raw_graph_replays': 0, 'test_predictions_loaded': False}
    return aligned, source_report, published_metrics


def describe(rows):
    profiles = [r['packet'] for r in rows]
    possible = sum(p['possible_adjacent_edges'] for p in profiles)
    valid = sum(p['valid_adjacent_edges'] for p in profiles)
    return {'samples': len(rows), 'packet_count_histogram': dict(sorted(Counter(p['packet_count'] for p in profiles).items())),
            'longest_segment_histogram': dict(sorted(Counter(p['longest_segment'] for p in profiles).items())),
            'longest_segment_group': {b: sum(p['longest_segment_group'] == b for p in profiles) for b in BUCKETS},
            'segment_length_histogram': dict(sorted(Counter(n for p in profiles for n in p['segment_lengths']).items())),
            'samples_with_two_step_context': sum(p['true_two_step_contexts'] > 0 for p in profiles),
            'samples_with_actual_shuffle': sum(p['shuffled_nodes'] > 0 for p in profiles),
            'samples_without_candidate_edge': sum(p['possible_adjacent_edges'] == 0 for p in profiles),
            'samples_with_incomplete_edge_coverage': sum(p['valid_adjacent_edges'] < p['possible_adjacent_edges'] for p in profiles),
            'valid_adjacent_edges': valid, 'possible_adjacent_edges': possible,
            'valid_adjacent_edge_coverage': valid/possible if possible else None}


def intersections(sets):
    return {a: {b: len(sets[a] & sets[b]) for b in CONTROLS} for a in CONTROLS}


def patterns(rows, key):
    return [{'models': list(group), 'samples': sum(r[key] == list(group) for r in rows)}
            for k in range(len(CONTROLS)+1) for group in combinations(CONTROLS, k)]


def calculate(aligned, labels, expected_metrics):
    metrics = {}
    for name in MODELS:
        counts = Counter((r['label'], r['predictions'][name]) for r in aligned)
        cm = [[counts[a,b] for b in labels] for a in labels]
        f1 = [2*cm[i][i]/(sum(cm[i])+sum(row[i] for row in cm)) for i in range(len(labels))]
        errors = len(aligned) - sum(cm[i][i] for i in range(len(labels)))
        metrics[name] = {'errors': errors, 'accuracy': 1-errors/len(aligned), 'macro_f1': sum(f1)/len(f1),
                         'confusion_matrix': cm}
        expected = expected_metrics[name]
        require(cm == expected['confusion_matrix'] and math.isclose(metrics[name]['macro_f1'], expected['macro_f1'],
                rel_tol=0, abs_tol=2e-15), 'Recomputed metrics differ from published result: '+name)

    for r in aligned:
        correct = r['predictions']['Ordered'] == r['label']
        r['repairs'] = [n for n in CONTROLS if not correct and r['predictions'][n] == r['label']]
        r['regressions'] = [n for n in CONTROLS if correct and r['predictions'][n] != r['label']]
        r['wrong_to_other_wrong'] = [n for n in CONTROLS if not correct
            and r['predictions'][n] not in (r['label'], r['predictions']['Ordered'])]
    errors = [r for r in aligned if r['label'] != r['predictions']['Ordered']]
    repaired = [r for r in errors if r['repairs']]
    shared = [r for r in errors if not r['repairs']]
    regressed = [r for r in aligned if r['regressions']]
    repair_sets = {n: {r['sample_id'] for r in repaired if n in r['repairs']} for n in CONTROLS}
    regression_sets = {n: {r['sample_id'] for r in regressed if n in r['regressions']} for n in CONTROLS}
    focus_cases = []
    directions = {}
    for true, pred in DIRECTIONS:
        affected = [r for r in aligned if r['label'] == true and pred in r['predictions'].values()]
        anchored = [r for r in affected if r['predictions']['Ordered'] == pred]
        key = true+'→'+pred
        directions[key] = {'validation_counts': {n: sum(r['predictions'][n] == pred for r in affected) for n in MODELS},
                           'ordered_error_repairs': sum(bool(r['repairs']) for r in anchored),
                           'ordered_error_shared': sum(not r['repairs'] for r in anchored),
                           'all_four_predict_same_direction': sum(all(p == pred for p in r['predictions'].values()) for r in anchored),
                           'packet_profiles': {'ordered_errors': describe(anchored),
                                               'repaired': describe([r for r in anchored if r['repairs']]),
                                               'shared': describe([r for r in anchored if not r['repairs']])}}
        focus_cases.extend({**r, 'direction': key, 'models_in_direction': [n for n in MODELS if r['predictions'][n] == pred]}
                           for r in affected)
    by_label = {}
    for label in labels:
        population = [r for r in aligned if r['label'] == label]
        wrong = [r for r in errors if r['label'] == label]
        by_label[label] = {
            'validation_samples': len(population),
            'validation_actual_shuffle': sum(r['packet']['shuffled_nodes'] > 0 for r in population),
            'ordered_errors': describe(wrong),
            'shared_errors': describe([r for r in wrong if not r['repairs']]),
            'recoverable_errors': describe([r for r in wrong if r['repairs']]),
            'any_regression': describe([r for r in regressed if r['label'] == label]),
        }
    by_group = {}
    for b in BUCKETS:
        rows = [r for r in aligned if r['packet']['longest_segment_group'] == b]
        by_group[b] = {'samples': len(rows), 'ordered_errors': sum(r['label'] != r['predictions']['Ordered'] for r in rows),
                       'repairable': sum(bool(r['repairs']) for r in rows),
                       'repair': {n: sum(n in r['repairs'] for r in rows) for n in CONTROLS},
                       'regression': {n: sum(n in r['regressions'] for r in rows) for n in CONTROLS}}
    changes = [r for r in aligned if r['repairs'] or r['regressions'] or r['wrong_to_other_wrong']]
    summary = {'scope': 'seed42_locked_validation_archive', 'samples': len(aligned), 'models': metrics,
               'ordered_errors': len(errors), 'repaired_by_at_least_one': len(repaired), 'all_four_wrong': len(shared),
               'all_four_wrong_same_prediction': sum(len(set(r['predictions'].values())) == 1 for r in shared),
               'any_regression': len(regressed),
               'pairwise_repair_intersections': intersections(repair_sets),
               'pairwise_regression_intersections': intersections(regression_sets),
               'repair_exact_patterns_on_ordered_errors': patterns(errors, 'repairs'),
               'regression_exact_patterns_on_ordered_correct': patterns(
                   [r for r in aligned if r['predictions']['Ordered'] == r['label']], 'regressions'),
               'comparison_to_ordered': {n: {'repair': len(repair_sets[n]), 'regression': len(regression_sets[n]),
                    'wrong_to_other_wrong': sum(n in r['wrong_to_other_wrong'] for r in errors),
                    'net_correct': len(repair_sets[n])-len(regression_sets[n])} for n in CONTROLS},
               'focus_directions': directions, 'by_true_class': by_label, 'by_longest_segment_group': by_group,
               'packet_profiles': {'validation': describe(aligned), 'ordered_errors': describe(errors),
                                   'recoverable_errors': describe(repaired), 'shared_errors': describe(shared),
                                   'any_regression': describe(regressed)},
               'p1_actual_shuffle_pairs': {k: sum(r['packet']['shuffled_nodes'] > 0 and 'P1' in r[k] for r in aligned)
                                           for k in ('repairs', 'regressions')}}
    require(len(errors) == 210 and len(repaired)+len(shared) == len(errors), 'Ordered error partition differs')
    for name in CONTROLS:
        require(metrics['Ordered']['errors'] - metrics[name]['errors'] == summary['comparison_to_ordered'][name]['net_correct'],
                'Paired accuracy identity differs')
    return summary, errors, changes, focus_cases


def render_report(summary, sources):
    lines = ['# Ordered 验证错误交集', '',
             '本次按既有选择直接对齐 seed42 的 13,446 条验证预测和报文覆盖记录。运行只读取归档预测、覆盖和选择元数据。'
             '新增训练和原图回放均为 0，测试样本访问为 0。', '',
             '| 模型 | 锁定轮次 | 验证 Macro-F1 | 错误数 | 修复 | 退步 | 错到错 | 净增正确 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in MODELS:
        m = summary['models'][name]
        pairs = summary['comparison_to_ordered'].get(name, {})
        cells = [name, sources['selected_checkpoints'][name]['epoch'], f"{100*m['macro_f1']:.6f}%", m['errors']]
        cells.extend(pairs.get(k, '—') for k in ('repair', 'regression', 'wrong_to_other_wrong', 'net_correct'))
        lines.append('| '+' | '.join(map(str, cells))+' |')
    total = summary['ordered_errors']
    repaired = summary['repaired_by_at_least_one']
    shared = summary['all_four_wrong']
    lines += ['', f'Ordered 错误中，**{repaired}/{total}（{100*repaired/total:.2f}%）**至少被一个对照判对，'
              f'**{shared}/{total}（{100*shared/total:.2f}%）**四组都错。'
              f'共同错误中 {summary["all_four_wrong_same_prediction"]} 例的错分标签完全相同。'
              f'在 Ordered 判对的样本中，{summary["any_regression"]} 例被至少一个对照判错。', '',
              '### 修复和退步的交集', '',
              '| 模型配对 | 共同修复 | 共同退步 |', '|---|---:|---:|']
    for a, b in combinations(CONTROLS, 2):
        lines.append(f"| {a} 与 {b} | {summary['pairwise_repair_intersections'][a][b]} | {summary['pairwise_regression_intersections'][a][b]} |")
    lines += ['', '以下是恰好由所列对照修复或退步的样本数，每例只落入一个组合。', '',
              '| 对照组合 | 独占组合修复 | 独占组合退步 |', '|---|---:|---:|']
    for r, g in zip(summary['repair_exact_patterns_on_ordered_errors'], summary['regression_exact_patterns_on_ordered_correct']):
        if r['models'] and (r['samples'] or g['samples']):
            lines.append(f"| {' + '.join(r['models'])} | {r['samples']} | {g['samples']} |")
    lines += ['', '### 指定错分方向', '',
              '方向从真实类别指向预测类别。前四列各自统计完整验证集，末两列只拆解 Ordered 在该方向的错误。', '',
              '| 真值 → 错分 | Frozen Single | Ordered | T0 | P1 | Ordered 错误可修复 | 四组均错 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for key, row in summary['focus_directions'].items():
        cells = [key, *(row['validation_counts'][n] for n in MODELS),
                 row['ordered_error_repairs'], row['ordered_error_shared']]
        lines.append('| '+' | '.join(map(str, cells))+' |')
    lines += ['', '### 报文覆盖与错误分布', '',
              '| 最长连续片段节点数 | 验证样本 | Ordered 错误 | 至少一组修复 | 四组均错 | P1 修复 | P1 退步 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for bucket, row in summary['by_longest_segment_group'].items():
        cells = [bucket, row['samples'], row['ordered_errors'], row['repairable'],
                 row['ordered_errors']-row['repairable'], row['repair']['P1'], row['regression']['P1']]
        lines.append('| '+' | '.join(map(str, cells))+' |')
    profiles = summary['packet_profiles']
    recon = summary['by_true_class']['Recon']
    p1 = summary['p1_actual_shuffle_pairs']
    length_two = summary['by_longest_segment_group']['2']
    lines += ['', f'实际可打乱的 {profiles["validation"]["samples_with_actual_shuffle"]:,} 条验证样本中，'
              f'P1 修复 {p1["repairs"]} 例、退步 {p1["regressions"]} 例。最长片段为 2 的分组'
              f'净增 {length_two["repair"]["P1"]-length_two["regression"]["P1"]} 例正确。', '',
              f'Recon 可打乱样本 {recon["validation_actual_shuffle"]} 条，覆盖 Ordered {recon["ordered_errors"]["samples"]} 例漏判中的 '
              f'{recon["ordered_errors"]["samples_with_actual_shuffle"]} 例。其中 '
              f'{recon["shared_errors"]["samples_with_actual_shuffle"]} 例四组均错，'
              f'{recon["recoverable_errors"]["samples_with_actual_shuffle"]} 例至少一组判对。', '',
              '有效边覆盖以已保留 Packet 节点的相邻位置为分母，分子为已有有效正向相邻链。单节点分母为 0，逐样本覆盖记为 null。'
              '覆盖范围限于归档图中已保留节点，原始流里未保留的报文和数据内容需要进一步核查。', '',
              '| 范围 | 样本 | 有效相邻边 / 可能相邻边 | 实际可打乱样本 |', '|---|---:|---:|---:|']
    for label, key in (('全部验证', 'validation'), ('Ordered 错误', 'ordered_errors'), ('可修复错误', 'recoverable_errors'),
                       ('四组均错', 'shared_errors'), ('至少一组退步', 'any_regression')):
        p = profiles[key]
        lines.append(f'| {label} | {p["samples"]:,} | {p["valid_adjacent_edges"]:,} / {p["possible_adjacent_edges"]:,} | {p["samples_with_actual_shuffle"]:,} |')
    focus = summary['focus_directions']
    common = sum(focus[key]['ordered_error_shared'] for key in ('Benign→Spoofing','Spoofing→Benign'))
    lines += ['', '### 下一轮要验证的假设', '',
              f'优先定位 Benign 与 Spoofing 的双向共同错分。这两方向占共同错误 {common}/{shared}。'
              '待检验的假设是，这些样本的类别区分线索在报文选择及输入表示处已经偏弱，或在冻结图编码与读出之间被削弱。', '',
              '下一轮可把这批共同错误与相同真实类别、相近报文数和片段长度的正确流配对。'
              '先核查实际可用的流与报文字段及缺失比例，再用训练集作固定参照，逐层比较输入、图编码输出和读出表示的跨类别最近邻比例。'
              '如果输入层已出现较高的跨类别重叠，优先检查采样和输入字段。如果差异主要在编码或汇聚后出现，优先检查对应层。'
              f'保留 {repaired} 例既有对照判对的样本，供以后验证可事先观测的互补线索。用真实标签事后挑选正确模型只能统计可修复量。', '',
              'Ordered 继续作为锁定主模型，P1 保留为小幅增容候选。当前结论来自单个已锁定验证集。', '',
              '逐样本文件为 `ordered_errors.jsonl`、`changed_samples.jsonl` 和 `focus_confusions.jsonl`。'
              '`summary.json` 包含各类别与方向的完整覆盖分布和交集。`sources.json` 记录结果提交、来源哈希、检查点指针和样本顺序哈希。']
    return ('\n'.join(lines)+'\n').encode()


def artifacts(repo, remote):
    aligned, sources, reference_metrics = load_inputs(repo, remote)
    summary, errors, changes, directions = calculate(aligned, sources['class_order'], reference_metrics)
    return {'report.md': render_report(summary, sources), 'summary.json': json_bytes(summary),
            'sources.json': json_bytes(sources), 'ordered_errors.jsonl': jsonl_bytes(errors),
            'changed_samples.jsonl': jsonl_bytes(changes), 'focus_confusions.jsonl': jsonl_bytes(directions)}


def audit(repo, remote, commit):
    require(re.fullmatch(r'[0-9a-f]{40}', commit), 'Use the exact published Git commit')
    git(repo, 'fetch', '--no-tags', '--depth=1', remote, commit)
    expected = artifacts(repo, remote)
    # Read bytes from the remote commit, then reconstruct all output files from
    # the original archives. This also verifies completeness of the row lists.
    published = {name: git(repo, 'show', commit+':'+PUBLISHED+name) for name in expected}
    for name, payload in expected.items():
        require(published[name] == payload, 'Read-back recomputation differs: '+name)
    metrics = json.loads(published['summary.json'])
    return {'passed': True, 'audited_data_commit': commit, 'source_based_recomputation': True,
            'samples': metrics['samples'], 'ordered_errors': metrics['ordered_errors'],
            'repairable': metrics['repaired_by_at_least_one'], 'shared': metrics['all_four_wrong'],
            'any_regression': metrics['any_regression'], 'files_sha256': {n: digest(v) for n, v in published.items()},
            'new_optimizer_updates': 0, 'test_predictions_loaded': False}


def publish(repo, remote):
    script = Path(__file__).with_name('sync_server_outputs.py')
    result = subprocess.check_output([sys.executable, '-B', str(script), 'publish',
                                      '--repo', str(repo), '--remote', remote, '--only', OUTPUT], cwd=repo)
    for line in reversed(result.splitlines()):
        try:
            receipt = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if receipt.get('status') == 'uploaded':
            return receipt['commit']
    raise ValueError('Publisher did not produce an upload receipt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--remote', default='origin', help='Named remote used to fetch historical and published archives')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--publish', action='store_true', help='Publish the analysis, audit it from GitHub, and publish the receipt')
    mode.add_argument('--audit', metavar='COMMIT', help='Recompute an already published version')
    args = parser.parse_args()
    repo = args.repo.resolve()
    if args.audit:
        print(json.dumps(audit(repo, args.remote, args.audit)))
        return
    folder = repo/'outputs'/OUTPUT
    contents = artifacts(repo, args.remote)
    folder.mkdir(parents=True, exist_ok=True)
    if args.publish:
        require(not any(p.name not in {*contents, 'github_readback.json'} for p in folder.iterdir()),
                'Unexpected files in the publication directory')
    for name, payload in contents.items():
        (folder/name).write_bytes(payload)
    if args.publish:
        url = git(repo, 'remote', 'get-url', '--push', args.remote).decode().strip()
        receipt_path = folder/'github_readback.json'
        # A previous receipt is evidence for its own commit only.
        receipt_path.unlink(missing_ok=True)
        first = publish(repo, url)
        verification = audit(repo, args.remote, first)
        receipt_path.write_bytes(json_bytes(verification))
        final = publish(repo, url)
        git(repo, 'fetch', '--no-tags', '--depth=1', args.remote, final)
        require(git(repo, 'show', final+':'+PUBLISHED+'github_readback.json') == receipt_path.read_bytes(),
                'Published read-back receipt differs')
        for name, expected in verification['files_sha256'].items():
            require(digest(git(repo, 'show', final+':'+PUBLISHED+name)) == expected,
                    'Adding the receipt changed audited data: '+name)
        print(json.dumps({**verification, 'published_receipt_commit': final}))
    else:
        summary = json.loads(contents['summary.json'])
        print(json.dumps({k: summary[k] for k in ('samples', 'ordered_errors', 'repaired_by_at_least_one', 'all_four_wrong')}))


if __name__ == '__main__':
    main()
