"""Recompute all S comparisons from compact training C records without graph or model access."""
from collections import Counter, defaultdict

import numpy as np
import torch

from dpti_replay import LABELS, check
from flow_structure_stats import auc_wins, binding, confusion, coverage, f1, metrics, pair
from xgnid import packet_content as p

DRAWS = 1000
BINS = ('length', 'flow', 'layout', 'joint', 'full_joint')
COMPARISONS = {'S2-S1': 'joint', 'S5-S2': 'layout', 'S5-S4': 'layout',
               'S5-S6': 'layout', 'S5-swap': 'layout'}
MATCHED = {'S2-S3': 'joint'}


def validate(rows):
    ids, groups = [v['sample_id'] for v in rows], [v['group_id'] for v in rows]
    n = torch.tensor([v['windows'] for v in rows])
    folds = torch.tensor([p.s.b.fold(g) for g in groups])
    check((folds == 4).all(), 'Not in C')
    donor, exchange = p.s.partners(ids, groups, n, folds).tolist(), p.rotate(rows).tolist()
    relations = defaultdict(dict)
    for i, (v, a, b) in enumerate(zip(rows, donor, exchange)):
        check(v['label'] in range(8) and v['file'] in (0, 1)
              and v['donor'] == (ids[a] if a >= 0 else None)
              and v['exchange'] == (ids[b] if b >= 0 else None), 'Bad donor or label')
        k = v['keys']
        check(set(k) == set(p.KEYS) and all(type(x) is int and x >= 0 for x in k.values())
              and len(v['present']) == 2 and all(type(x) is bool for x in v['present'])
              and len(v['seen']) == 3 and all(t in range(4) for t in v['seen'])
              and (any(v['present']) or not any(v['seen'])), 'Invalid content flags')
        for name, value, target in [('joint', k['joint'], (k['flow'], k['layout'])),
                              ('reverse', (k['flow'], k['layout']), k['joint']),
                              ('strong', k['full_joint'], k['joint']),
                              ('layout', k['layout'], (v['windows'], v['present']))]:
            check(relations[name].setdefault(value, target) == target, 'Conflicting keys')
        if not v['windows']:
            check(v['out'] is None and a == b == -1, 'Unexpected zero-window score')
            continue
        check(set(v['out']) == set(p.COLUMNS), 'Missing table')
        for mode, block in v['out'].items():
            pred, margin = block['pred'], block['margin']
            check(len(pred) == len(margin) == len(p.ARMS)
                  and all(type(block[x]) is bool for x in ('changed_P', 'changed_cross', 'changed_u'))
                  and type(block['u']) is int and block['u'] >= 0, 'Output shape')
            for j, (y, m) in enumerate(zip(pred, margin)):
                if j == 3 and b < 0:
                    check(y is None and m is None and not block['changed_P'], 'Unmatched S3')
                else:
                    check(type(y) is int and y in range(8) and np.isfinite(m)
                          and (y != 1 or m >= 0) and (y != 3 or m <= 0), 'Arm prediction')
            if not any(v['present']):
                check(not block['changed_cross'] and pred[5] == pred[7] and margin[5] == margin[7],
                      'Spurious empty interaction')
            if b >= 0 and mode == 'clean':
                other = rows[b]['out'][mode]
                check(pred[3] == other['pred'][2] and abs(margin[3]-other['margin'][2]) <= p.TOL,
                      'Same-input S3 should equal donor S2')
            if mode == 'full':
                check(block['changed_P'] == v['out']['clean']['changed_P'], 'Exchange inconsistency')


def subsets(rows):
    multi = [v for v in rows if v['windows'] >= 2]
    have = [v for v in multi if any(v['present'])]
    return dict(multi=multi, single=[v for v in rows if v['windows'] == 1],
                nine=[v for v in multi if v['windows'] == 9],
                other=[v for v in multi if v['windows'] != 9],
                payload=have, empty=[v for v in multi if not any(v['present'])],
                file0=[v for v in multi if v['file'] == 0], file1=[v for v in multi if v['file'] == 1],
                new_sequence=[v for v in have if not v['seen'][0]],
                all_packets_new=[v for v in have if not v['seen'][1]],
                new_histogram=[v for v in have if not v['seen'][2]])


def stratified(rows, mode, arms, score, key):
    """All Web x Recon pairs within each fixed stratum. Never use labels for donor choice."""
    bins = defaultdict(lambda: ([], []))
    for i, v in enumerate(rows):
        if v['label'] in (1, 3):
            code = v['windows'] if key == 'length' else v['keys'][key]
            bins[code][int(v['label'] == 3)].append(i)
    values, sizes = [], []
    web = recon = varied = unequal = active = empty = changed = effective = 0
    for w, r in bins.values():
        if not w or not r:
            continue
        chosen = w+r
        blocks = [rows[i]['out'][mode] for i in chosen]
        varying = len({b['u'] for b in blocks}) > 1
        varied += int(varying)
        effective += int(varying and any(b['changed_cross'] for b in blocks))
        active += sum(b['changed_cross'] for b in blocks)
        changed += sum(b['changed_P'] for b in blocks)
        empty += sum(not any(rows[i]['present']) for i in chosen)
        web += len(w)
        recon += len(r)
        size = len(w)*len(r)
        sizes.append(size)
        left, right = (Counter(rows[i]['keys']['content'] for i in a) for a in (w, r))
        unequal += size-sum(v*right[k] for k, v in left.items())
        values.append(auc_wins(score[w], score[r])/size)
        if key == 'full_joint' or (mode == 'clean' and key == 'joint'):
            check(np.ptp(score[chosen, arms.index('S1')]) <= p.s.TIE, 'S1 not tied at fixed input')
            same = defaultdict(list)
            for i in chosen:
                same[rows[i]['keys']['content']].append(i)
            check(all(np.ptp(score[ix, arms.index('S2')]) <= p.s.TIE for ix in same.values()
                      if len(ix) > 1), 'S2 not tied at fixed input')
    matrix = np.asarray(values).reshape(-1, len(arms))
    return dict(units=len(values), pairs=sum(sizes), largest=max(sizes, default=0), web=web, recon=recon,
                different_P_pairs=unequal, varying_u_units=varied, effective_units=effective, no_content=empty,
                changed_cross_rows=active, changed_P_rows=changed,
                balanced=dict(zip(arms, matrix.mean(0).tolist())) if sizes else None,
                weighted=dict(zip(arms, np.average(matrix, 0, sizes).tolist())) if sizes else None), matrix


def resample(rows, y, preds, arms, matrices, tests):
    """Paired group resampling, fixed coefficients and donors."""
    groups, inv = np.unique([v['group_id'] for v in rows], return_inverse=True)
    rng = np.random.default_rng(42)
    codes = 8*y+preds
    scores = []
    for _ in range(DRAWS):
        draw = rng.integers(len(groups), size=len(groups))
        weights = np.bincount(draw, minlength=len(groups))[inv.reshape(-1)]
        cm = np.array([np.bincount(x, weights=weights, minlength=64) for x in codes]).reshape(-1, 8, 8)
        scores.append(f1(cm).mean(1)*100)
    scores = np.array(scores)
    result = {}
    for name, key in tests.items():
        a, b = [arms.index(k) for k in name.split('-')]
        unit = matrices[key]
        ci = None
        if len(unit) > 1:
            idx = np.random.default_rng(42).integers(len(unit), size=(DRAWS, len(unit)))
            diff = (unit[:, a]-unit[:, b])[idx].mean(1)
            ci = np.quantile(diff, [.025, .975]).tolist()
        result[name] = dict(auc=ci, macro_pp=np.quantile(scores[:, a]-scores[:, b], [.025, .975]).tolist())
    return dict(draws=DRAWS, seed=42, groups=len(groups), intervals=result)


def table(rows, mode, matched, primary):
    if not rows:
        return None
    arms = ('S1', 'S2', 'S3') if matched else tuple(k for k in p.ARMS if k != 'S3')
    tests = MATCHED if matched else COMPARISONS
    idx = [p.ARMS.index(k) for k in arms]
    y = np.array([v['label'] for v in rows])
    data = [v['out'][mode] for v in rows]
    pred = np.array([[v['pred'][i] for i in idx] for v in data]).T
    margins = np.array([[v['margin'][i] for i in idx] for v in data])
    m = {k: metrics(cm) for k, cm in zip(arms, confusion(y, pred))}
    strat, matrices, paired = {}, {}, {}
    for key in BINS:
        strat[key], matrices[key] = stratified(rows, mode, arms, margins, key)
    for name, key in tests.items():
        a, b = name.split('-')
        z, q = pred[arms.index(a)], pred[arms.index(b)]
        auc = strat[key]['balanced']
        paired[name] = dict(**pair(y, z, q), delta_pp=100*(m[a]['macro']-m[b]['macro']),
                            match=key, delta_auc=auc[a]-auc[b] if auc else None,
                            target={LABELS[k]: pair(y[y == k], z[y == k], q[y == k]) for k in (1, 3)})
    return dict(n=len(rows), support=np.bincount(y, minlength=8).tolist(), metrics=m, strata=strat, paired=paired,
                changes={k: sum(v[k] for v in data) for k in ('changed_P', 'changed_cross', 'changed_u')},
                resampling=resample(rows, y, pred, arms, matrices, tests) if primary else None)


def decisions(full, matched):
    def better(t, name):
        v = t['paired'][name]
        return v['delta_auc'] is not None and v['delta_auc'] > 0 and v['delta_pp'] > 0
    joint, layout = (full['strata'][k] for k in ('joint', 'layout'))
    valid = matched and matched['strata']['joint']
    content = None if not (joint['pairs'] and valid and valid['pairs'] and valid['different_P_pairs']
                           and valid['changed_P_rows']) else better(full, 'S2-S1') and better(matched, 'S2-S3')
    interaction = None if not layout['effective_units'] else all(
        better(full, name) for name in COMPARISONS if name.startswith('S5-'))
    return dict(content_clue=content, interaction_clue=interaction,
                both_clues=bool(content and interaction), automatic_promotion=False)


def summarize(rows):
    validate(rows)
    y = np.array([v['label'] for v in rows])
    n = np.array([v['windows'] for v in rows])
    scopes = {}
    for label, sub in subsets(rows).items():
        matched = [v for v in sub if v['exchange'] is not None]
        part = dict(n=len(sub), matched=len(matched), no_payload=sum(not any(v['present']) for v in sub),
                    seen=[np.bincount([v['seen'][j] for v in sub if any(v['present'])], minlength=4).tolist()
                          for j in range(3)])
        for mode in p.COLUMNS:
            main = label == 'multi' and mode == 'clean'
            part[mode] = dict(full=table(sub, mode, False, main), matched=table(matched, mode, True, main))
        scopes[label] = part
    multi = scopes['multi']['clean']
    return dict(n=len(rows), ids=binding(rows), coverage=coverage(y, n), slices=scopes,
                decisions=decisions(multi['full'], multi['matched']))


def report(summary):
    held, scan = summary['held'], summary['packets']
    multi = held['slices']['multi']
    primary = multi['clean']
    def fmt(v):
        return '—' if v is None else f'{v:.5f}'
    def verdict(value):
        return {None: '缺少有效对照', False: '未满足', True: '存在初步线索'}[value]
    def ci(v):
        return ' 至 '.join(map(fmt, v)) if v else '—'
    decision = held['decisions']
    lines = ['# S0–S6 训练内载荷互补性预检', '',
             '载荷增量判定为'+verdict(decision['content_clue'])+'。本流交互判定为'
             +verdict(decision['interaction_clue'])+'。不自动晋级。',
             'C 已多次用于探索。这里只比较固定的八类岭读出，不能外推为 Ordered 改善或独立泛化。',
             f"训练图含 {scan['packets']} 个报文。空载荷 {scan['empty']}，截断 {scan['truncated']}，"
             f"正长度全零 {scan['positive_all_zero']}，掩码外非零 {scan['outside_nonzero']}。",
             f"多窗 C 共 {multi['n']} 条，其中 {multi['no_payload']} 条无载荷。S3 可配 {multi['matched']} 条。",
             '', '## 主表　去时间、去滚动的多窗对照', '',
             'S2 对 S1 检查内容，S2 对 S3 在相同可配流中交换内容。S5 对 S4、S6 和同权 swap 检查对应关系。'
             'S0 只看 Flow，S1 加布局，S2 加载荷，S4 加独立平方项，S5 计算本流偏差，S6 错配后重新拟合。',
             '', '|范围|组|八类 Macro-F1 %|WebBased→Recon|Recon→WebBased|同 F 与布局 AUC|同布局 AUC|',
             '|---|---|---:|---:|---:|---:|---:|']
    def get(t, key, arm, metric='balanced'):
        z = t['strata'][key][metric]
        return fmt(z[arm] if z else None)
    for name, t in primary.items():
        if not t:
            continue
        for k, z in t['metrics'].items():
            a, b = z['web_recon']
            lines.append(f"|{name}|{k}|{100*z['macro']:.5f}|{a}|{b}|{get(t,'joint',k)}|{get(t,'layout',k)}|")
    lines += ['', '|差值|匹配|等权 AUC 差|分层重采区间|Macro-F1 差（百分点）|按组重采区间|修复|退步|净正确|',
              '|---|---|---:|---|---:|---|---:|---:|---:|']
    for t in primary.values():
        if t:
            for k, z in t['paired'].items():
                limits = t['resampling']['intervals'][k]
                lines.append(f"|{k}|{z['match']}|{fmt(z['delta_auc'])}|{ci(limits['auc'])}|"
                             f"{fmt(z['delta_pp'])}|{ci(limits['macro_pp'])}|{z['repairs']}|"
                             f"{z['regressions']}|{z['net']:+d}|")
    probe = primary['full']['strata']['layout']
    match = primary['matched']
    lines += ['', f"可配 S3 中实际改变载荷组成的有 {match['changes']['changed_P'] if match else 0} 条。",
              f"同布局两类共现的 {probe['units']} 层中，{probe['effective_units']} 层具有有效方向的预期差异且错配改变交叉项。",
              '', '## 支持与计权', '',
              'joint 固定去时间 Flow 和完整布局，full_joint 固定全部 82 列和布局。各 AUC 按层等权 / 按对加权。',
              '层内 P 不同指组成不同。缺配记 —，不把缺配当成零收益。', '',
              '|输入|子集|条件|层|Web / Recon|对数|P 不同对|S1|S2|S4|S5|S6|',
              '|---|---|---|---:|---:|---:|---:|---|---|---|---|---|']
    for part, section in held['slices'].items():
        for mode in p.COLUMNS:
            t = section[mode]['full']
            if not t:
                continue
            for key in (BINS if part == 'multi' else ('joint', 'layout')):
                z = t['strata'][key]
                scores = '|'.join(get(t,key,a)+' / '+get(t,key,a,'weighted') for a in ('S1','S2','S4','S5','S6'))
                lines.append(f"|{mode}|{part}|{key}|{z['units']}|{z['web']} / {z['recon']}|"
                             f"{z['pairs']}|{z['different_P_pairs']}|{scores}|")
    lines += ['', '## 解释边界', '',
              'S3 缺配或换入相同组成不能证明互补无效。相同 Flow 时，预期固定，载荷可分也不能证明交互。',
              '完整列可能含上游历史和时间代理。检查未见内容、9 窗以外和来源分层，重复控制仍无法完全排除模板或设备记忆。',
              '分母、有效变化、逐类指标与混淆见 summary.json。未进行正式训练、正式改判或验证与测试读取。']
    return '\n'.join(lines)+'\n'
