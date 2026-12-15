"""Train-only class-conditioned counterfactual preflight. No training or selection."""
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import sys

import torch

import conditional_pair_checks as checks
import conditional_pair_inputs as inp
from conditional_pair_inputs import LOCK, sha
from dpti_replay import LABELS, check, dump, snapshot, verify_frozen
from probe_attention_operator_pair import state_digest
from xgnid.conditional_pair import ATOL, TAU, Correction

OUT = 'conditional_pair_preflight_v1'
FILES = ['config.json', 'pairs.jsonl.gz', 'summary.json', 'report.md', 'audit.json']
KEYS = ('delta', 'no_time_payload', 'metadata_only')


def configuration(rev):
    return dict(protocol=LOCK, source_commit=rev, seed=42, epoch=191, classes=LABELS, split=inp.SPLIT,
                train_cohort=inp.COHORT, manifest_sha256=inp.MANIFEST, inputs=inp.SHA,
                ordered_source=inp.REV, group_source=inp.GROUPS, frozen_backbone=inp.FROZEN,
                partitions=['train'], atol=ATOL, tau=TAU, torch=str(torch.__version__),
                readout='pre-D32 Packet residual, classification uses r-live minus frozen initial',
                score='shared fixed class direction dot uncentered r-live',
                matching='same class and direction counts, cross-group, disjoint, no rematch',
                auxiliary=['G2 symmetric binary contrast', 'G3 signed mixed gap', 'G4 balanced sign control'],
                mode='zero-update mechanism check', automatic_training=False)


def legacy_plan(rows, f):
    n = f['lengths']
    f['offsets'] = n.cumsum(0)-n
    ij, hist, old = inp.pair_plan(rows, f)
    print('Training pairs before collision filtering', len(ij), 'legacy retained', len(ij)-sum(old), flush=True)
    return ij, hist, old


@torch.no_grad()
def observe(head, rows, f, y, q, ij, hist, old):
    records, errors = [], Counter()
    for start in range(0, len(ij), 512):
        i, j = ij[start:start+512].T
        args, gaps, err = checks.diagnostic_block(head, f, q, y[i], torch.cat((i, j)))
        for k, val in err.items():
            errors[k] = max(errors[k], val)
        a, b = args[0].chunk(2)
        x, n = args[1], args[2][:len(i)]
        flags = dict(same_flow=(a == b).all(1), same_packet=inp.identical(x, n),
                     same_node_deltas=inp.identical(x[:, :64], n),
                     same_direction_sequence=inp.identical(x[:, 64:68], n),
                     same_time=inp.identical(x[:, 68:69], n),
                     same_payload_change=inp.identical(x[:, 69:70], n),
                     same_metadata=inp.identical(x[:, 64:70], n))
        for k, (left, right) in enumerate(zip(i.tolist(), j.tolist())):
            same = {key: bool(flag[k]) for key, flag in flags.items()}
            keep = not (same['same_flow'] or same['same_packet'])
            records.append(dict(left=rows[left][0], right=rows[right][0], label=rows[left][2],
                                windows=sum(hist[left]), directions=hist[left], kept=keep,
                                legacy_kept=not old[start+k], **same, **{z: gaps[z][k] for z in KEYS}))
    inp.orientations(records)
    return records, dict(errors)


def reduce_pairs(records):
    def describe(rs):
        def dist(key):
            x = torch.tensor([r[key] for r in rs], dtype=torch.float64)
            if not len(x):
                return dict(positive=0, negative=0, near_zero=0, max_abs=0., mean_abs=None)
            check(torch.isfinite(x).all(), 'Nonfinite response')
            return dict(positive=int((x > ATOL).sum()), negative=int((x < -ATOL).sum()),
                        near_zero=int((x.abs() <= ATOL).sum()), max_abs=float(x.abs().max()),
                        mean_abs=float(x.abs().mean()))
        return dict(n=len(rs), orientations_plus=sum(r['sign'] == 1 for r in rs),
                    **{key: dist(key) for key in KEYS},
                    changed_without_time_payload=sum(abs(r['delta']-r['no_time_payload']) > ATOL for r in rs),
                    changed_without_node_deltas=sum(abs(r['delta']-r['metadata_only']) > ATOL for r in rs),
                    same_metadata=sum(r['same_metadata'] for r in rs),
                    same_node_deltas=sum(r['same_node_deltas'] for r in rs))

    kept = [r for r in records if r['kept']]
    tables = {'all': describe(kept), 'single': describe([r for r in kept if r['windows'] == 1]),
              'multi': describe([r for r in kept if r['windows'] > 1])}
    raw = Counter(r['label'] for r in records)
    classes = {}
    for k, name in enumerate(LABELS):
        sel = [r for r in kept if r['label'] == k]
        classes[name] = dict(raw_pairs=raw[k], retained=describe(sel),
                             single=sum(r['windows'] == 1 for r in sel),
                             fraction_of_class=2*len(sel)/inp.COUNT[k])
    equal = {key: sum(r[key] for r in records) for key in records[0] if key.startswith('same_')}
    return dict(raw=len(records), historical=sum(r['legacy_kept'] for r in records),
                kept=len(kept), discarded=len(records)-len(kept), endpoints=2*len(kept),
                overlap_with_historical=sum(r['legacy_kept'] for r in kept),
                raw_equal=equal, by_support=tables, by_class=classes)


def verify_records(records):
    # Validate exported scalars and signs without trusting the report or the matching loop.
    ids, groups = set(), Counter()
    for r in records:
        a, b = r['left'], r['right']
        check(a != b and not ids.intersection((a, b)), 'Reused pair endpoint')
        ids.update((a, b))
        check(r['windows'] == sum(r['directions']) > 0 and 0 <= r['label'] < 8
              and r['same_metadata'] == (r['same_direction_sequence'] and r['same_time']
                                        and r['same_payload_change'])
              and r['same_packet'] == (r['same_metadata'] and r['same_node_deltas'])
              and r['kept'] == (not (r['same_flow'] or r['same_packet'])), 'Pair fields disagree')
        if r['kept']:
            check(r['sign'] in (1, -1), 'Orientation')
            groups[r['label'], r['windows'] > 1] += r['sign']
        else:
            check('sign' not in r and abs(r['delta']) <= ATOL, 'Degenerate pairing mismatch')
    check(all(x in (0, 1) for x in groups.values()), 'Stratum sign imbalance')
    expected = [dict(left=r['left'], right=r['right'], kept=r['kept'], label=r['label'],
                     windows=r['windows']) for r in records]
    inp.orientations(expected)
    check(all(a.get('sign') == b.get('sign') for a, b in zip(records, expected)), 'G4 signs')


def assessment(t):
    by = t['by_support']
    return dict(all_classes=all(row['retained']['n'] for row in t['by_class'].values()),
                single=by['single']['n'] > 0, multiple=by['multi']['n'] > 0,
                mixed=by['all']['delta']['max_abs'] > ATOL,
                without_time_and_payload=by['all']['no_time_payload']['max_abs'] > ATOL)


def report(s):
    t, g = s['pairs'], s['gradient']
    cov = s['training_support']
    verdict = '结构预检通过，等待人工复核。' if s['mechanism_supported'] else '结构支持不足，停止本版。'
    lines = ['# 类别条件反事实跨粒度配对预检', '', verdict,
             '只使用 seed42 第 191 轮 Ordered 对应训练集。无优化器更新、验证或测试读取。', '',
             f"训练流 {sum(inp.COUNT):,}，有窗 {cov['eligible']:,}，无窗 {cov['no_window']:,}。"
             f"原配 {t['raw']:,} 对，旧缓存判重剩 {t['historical']:,} 对，"
             f"隔离投影判重剩 {t['kept']:,} 对，占有窗流 {t['endpoints']/cov['eligible']:.2%}。", '',
             '|类别|有窗流|原配|保留|单窗对|多窗对|保留端点占该类|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for k, r in t['by_class'].items():
        n = r['retained']['n']
        lines.append(f"|{k}|{cov['by_class'][k]}|{r['raw_pairs']}|{n}|{r['single']}|{n-r['single']}|"
                     f"{r['fraction_of_class']:.2%}|")
    lines += ['', f'按 ±{ATOL:g} 判断近零。下表为未训练初态的四格混合差。', '',
              '|范围|对子|正|负|近零|去时间和载荷后非零|仅元数据非零|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for k, r in t['by_support'].items():
        d = r['delta']
        lines.append(f"|{k}|{r['n']}|{d['positive']}|{d['negative']}|{d['near_zero']}|"
                     f"{r['n']-r['no_time_payload']['near_zero']}|{r['n']-r['metadata_only']['near_zero']}|")
    lines += ['', f"加性抵消最大误差 {s['algebra']['additive']:.3g}，交叉项直算最大误差 "
              f"{s['algebra']['direct']:.3g}。零轮分数最大误差 {s['zero']['max_score_error']:.3g}。", '']
    if g:
        lines += [f"固定 {g['pairs']} 对上的独立梯度范数", '',
                  '|损失|Flow 适配层|Packet 适配层|共享读出|', '|---|---:|---:|---:|']
        for name, result in g['results'].items():
            a = result['gradient_l2']
            lines.append(f"|{name}|{a['flow']:.6g}|{a['packet']:.6g}|{a['out']:.6g}|")
        lines += ['', f"分类与 G3 梯度余弦 {g['cosine']['NLL_G3']:.6f}，"
                  f"G2 与 G3 为 {g['cosine']['G2_G3']:.6f}，G3 与 G4 为 {g['cosine']['G3_G4']:.6f}。"]
    lines += ['', '原图两套编码器、BN、Ordered 和 D32 保持冻结。梯度只探测新增适配层与共享读出。'
              '原配和交叉组合使用相同的类别方向，合成错配不进入分类路径。'
              '同类错配仍可能合理，时间、长度等共有统计仍可能提供捷径。'
              '初态差异、梯度和覆盖均不能证明有互补收益。没有启动训练或替换 Ordered。', '']
    return '\n'.join(lines)


def pack(records):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb', mtime=0) as g:
        for r in records:
            g.write((json.dumps(r, allow_nan=False, separators=(',', ':'))+'\n').encode())
    return buf.getvalue()


def evaluate(rows, f, model, plan, raw_flow, raw_packet):
    ij, hist, old = plan
    flow, nf = inp.standardize(raw_flow)
    x, nx = inp.standardize(torch.cat((raw_packet, f['transitions'][:, 64:70]), 1))
    f.update(clean_flow=flow, clean_x=x, base=checks.ordered_base(model, f))
    head = Correction().eval()
    initial = state_digest(head.state_dict())
    params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    check(params == 3200, 'Parameter budget')
    y = torch.tensor([r[2] for r in rows])
    n = f['lengths']
    q, direction = checks.basis(model, f, rows)
    synth = checks.synthetic(head.live)
    zero = checks.zero_check(model, f, head)
    records, errors = observe(head, rows, f, y, q, ij, hist, old)
    verify_records(records)
    t = reduce_pairs(records)
    gates = assessment(t)
    probe = None
    if all(gates.values()):
        indices = [k for k, r in enumerate(records) if r['kept']]
        indices.sort(key=lambda k: sha(('probe|'+records[k]['left']+'|'+records[k]['right']).encode()))
        indices = indices[:512]
        signs = torch.tensor([records[k]['sign'] for k in indices])
        probe = checks.gradients(model, f, q, head, ij[indices], y, signs)
    check(state_digest(head.state_dict()) == initial and all(p.grad is None for p in head.parameters()),
          'Initial state changed')
    support = dict(eligible=int((n > 0).sum()), no_window=int((n == 0).sum()),
                   unmatched=int((n > 0).sum())-2*len(ij),
                   by_class={c: int(((n > 0) & (y == k)).sum()) for k, c in enumerate(LABELS)})
    summary = dict(pairs=t, training_support=support, algebra=errors, zero=zero, gradient=probe,
                   synthetic=synth, fixed_direction=direction, parameters=params, init_sha256=initial,
                   standardization=dict(flow=nf, packet=nx), checks=gates,
                   mechanism_supported=all(gates.values()) and probe is not None, training_started=False)
    return records, summary


def compute(repo, rev):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, f, weights, models, digests = inp.load(repo)
    plan = legacy_plan(rows, f)
    graphs = inp.TrainingGraphs(repo, rows)
    print('Checking original training graph fingerprints and first-layer projections', flush=True)
    projections = inp.extract(graphs, f, weights)
    records, summary = evaluate(rows, f, models['pair_true'], plan, *projections)
    verify_frozen(models, digests)
    files = {'config.json': dump(configuration(rev)), 'pairs.jsonl.gz': pack(records),
             'report.md': report(summary).encode(), 'summary.json': dump(summary)}
    audit = dict(passed=True, source_commit=rev, protocol=LOCK, frozen=True, digests=digests,
                 projected_sha256=[sha(x.numpy().tobytes()) for x in projections],
                 train_graph_reads=graphs.reads, training_groups=len({r[1] for r in rows}),
                 train_legacy_filename_count=sum(r['path'].startswith('data_test_') for r in graphs.rows),
                 partition_basis='locked grouped train manifest, not legacy filenames',
                 validation_reads=0, test_reads=0, model_updates=0, formal_predictions_changed=0,
                 mechanism_supported=summary['mechanism_supported'], automatic_training=False,
                 files={k: sha(v) for k, v in files.items()})
    files['audit.json'] = dump(audit)
    return files


if __name__ == '__main__':
    result = compute(Path(sys.argv[1]).resolve(), sys.argv[2])
    out = Path(sys.argv[3])
    out.mkdir()
    for filename, payload in result.items():
        (out/filename).write_bytes(payload)
