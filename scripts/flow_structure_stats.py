"""Recount C diagnostics solely from the per-flow export. No model or graph access."""
from collections import defaultdict

import numpy as np
import torch

from dpti_replay import LABELS, check
from flow_edge_diagnostics import binding, confusion, f1
from flow_first_edge_stats import metrics
from flow_mean_stats import pair
from xgnid import flow_structure as s

DRAWS = 1000
PAIRS = ((5, 4), (5, 6), (5, 3), (5, 2), (2, 1), (4, 3))
PRIMARY = ('N5-N4', 'N5-N6')
NAMES = dict(zip(s.ARMS, ('length', 'direction_payload', 'packet', 'flow_expectation',
                          'additive', 'own_deviation', 'donor_interaction')))


def contrasts(values):
    return {f'N{i}-N{j}': float(values[i]-values[j]) for i, j in PAIRS}


def coverage(y, n):
    def counts(arr):
        return dict(n=len(arr), zero=int((arr == 0).sum()), one=int((arr == 1).sum()),
                    multi=int((arr >= 2).sum()), nine=int((arr == 9).sum()),
                    windows=np.bincount(arr, minlength=20).tolist())
    return dict(all=counts(n), **{label: counts(n[y == i]) for i, label in enumerate(LABELS)})


def validate(rows):
    ids, groups = [r['sample_id'] for r in rows], [r['group_id'] for r in rows]
    n = torch.tensor([r['windows'] for r in rows])
    folds = torch.tensor([s.b.fold(g) for g in groups])
    check(all(ids) and all(groups) and (folds == 4).all(), 'Not a training C record')
    donors = s.partners(ids, groups, n, folds)
    shapes, links, flags = {}, {}, {}
    for r, donor in zip(rows, donors.tolist()):
        check(r['label'] in range(8) and r['donor'] == (ids[donor] if donor >= 0 else None),
              'Class or donor mismatch')
        if donor < 0:
            check(r['windows'] == 0 and all(r[k] is None for k in ('scope', 'pred', 'margin')),
                  'Unexpected zero-edge information')
            continue
        scope = r['scope']
        key, seen = scope['key'], scope['seen']
        check(len(key) == len(seen) == len(s.KEYS) and all(type(k) is int and k >= 0 for k in key)
              and all(z in range(4) for z in seen) and type(scope['mixed_B']) is bool
              and (not scope['mixed_B'] or seen[0] & 2), 'Malformed C keys')
        for j, k in enumerate(key):
            check(flags.setdefault((j, k), (r['windows'], seen[j])) == (r['windows'], seen[j]),
                  'Conflicting overlap flag')
        check(shapes.setdefault(key[0], scope['mixed_B']) == scope['mixed_B'], 'B-only flag drift')
        for a, z in ((1, 3), (2, 4)):
            components = (key[0], key[a])
            check(links.setdefault((a, *components), key[z]) == key[z]
                  and links.setdefault((z, key[z]), components) == components
                  and (seen[0] & seen[a] & seen[z]) == seen[z], 'Joint pattern mismatch')
        check(set(r['pred']) == set(r['margin']) == set(s.MODES), 'Missing table')
        for m, (_, timing) in s.MODES.items():
            p, v = r['pred'][m], r['margin'][m]
            check(len(p) == len(v) == 7 and all(type(x) is int and x in range(8) for x in p)
                  and np.isfinite(v).all() and p[:2] == r['pred']['coarse'][:2]
                  and v[:2] == r['margin']['coarse'][:2]
                  and all((x != 1 or z >= 0) and (x != 3 or z <= 0) for x, z in zip(p, v)),
                  'Invalid score, prediction, or reference drift')
            if timing == 'off':
                check(p[1] == p[2] and v[1] == v[2], 'Time-free packet identity')
    return coverage(np.array([r['label'] for r in rows]), n.numpy())


def overlap(sample):
    result = {}
    for i, name in enumerate(s.KEYS):
        keys = [r['scope']['key'][i] for r in sample]
        v = np.array([r['scope']['seen'][i] for r in sample], dtype=int)
        counts = dict(A=int(((v & 1) > 0).sum()), B=int(((v & 2) > 0).sum()),
                      both=int((v == 3).sum()), unseen=int((v == 0).sum()))
        result[name] = dict(distinct_C=len(set(keys)), n=len(keys), **counts,
                            rates={k: x/len(keys) if keys else None for k, x in counts.items()})
    return result


def auc_wins(web, recon):
    """Web score minus Recon score. Sum across pairs without materializing their product."""
    result = []
    for left, right in zip(web.T, recon.T):
        z = np.sort(right)
        lo = np.searchsorted(z, left-s.TIE, side='left')
        hi = np.searchsorted(z, left+s.TIE, side='right')
        result.append(float((lo+hi).sum())/2.)
    return np.asarray(result)


def bounds(dist):
    return {f'N{i}-N{j}': np.quantile(dist[:, i]-dist[:, j], [.025, .975]).tolist()
            for i, j in PAIRS}


def conditional(y, margins, keys, groups, draw=False):
    strata = defaultdict(list)
    for i in np.flatnonzero((y == 1) | (y == 3)):
        strata[keys[i]].append(i)
    used, sizes, scores = [], [], []
    for members in strata.values():
        ix = np.asarray(members)
        web, recon = ix[y[ix] == 1], ix[y[ix] == 3]
        count = len(web)*len(recon)
        if count:
            sizes.append(count)
            used.extend(members)
            scores.append(auc_wins(margins[web], margins[recon])/count)
    result = dict(strata=len(sizes), groups=len({groups[i] for i in used}), rows=len(used),
                  web=int((y[used] == 1).sum()), recon=int((y[used] == 3).sum()),
                  pairs=sum(sizes), largest_share=max(sizes)/sum(sizes) if sizes else None,
                  balanced=None, weighted=None, gap=None, interval=None)
    if not sizes:
        return result
    scores = np.stack(scores)
    means = scores.mean(0)
    result.update(balanced=dict(zip(s.ARMS, means.tolist())), gap=contrasts(means),
                  weighted=dict(zip(s.ARMS, np.average(scores, weights=sizes, axis=0).tolist())))
    if draw and len(scores) > 1:
        rng = np.random.default_rng(42)
        dist = np.stack([scores[rng.integers(len(scores), size=len(scores))].mean(0)
                         for _ in range(DRAWS)])
        result['interval'] = bounds(dist)
    return result


def group_interval(groups, y, pred):
    names, ix = np.unique(groups, return_inverse=True)
    if len(names) < 2:
        return None
    rng = np.random.default_rng(42)
    bins = pred+8*y
    dist = np.empty((DRAWS, 7))
    for draw in range(DRAWS):
        picks = rng.integers(len(names), size=len(names))
        weights = np.bincount(picks, minlength=len(names))[ix.reshape(-1)].astype(float)
        cm = np.stack([np.bincount(row, weights=weights, minlength=64) for row in bins])
        dist[draw] = f1(cm.reshape(-1, 8, 8)).mean(1)*100.
    return bounds(dist)


def describe(sample, mode, draw=False):
    if not sample:
        return None
    y = np.array([r['label'] for r in sample])
    groups = [r['group_id'] for r in sample]
    p = np.array([r['pred'][mode] for r in sample]).T
    margin = np.array([r['margin'][mode] for r in sample])
    cms = confusion(y, p)
    measures = {a: metrics(cm) for a, cm in zip(s.ARMS, cms)}
    paired = {}
    for i, j in PAIRS:
        delta = measures[s.ARMS[i]]['macro']-measures[s.ARMS[j]]['macro']
        paired[f'N{i}-N{j}'] = dict(**pair(y, p[i], p[j]), delta_pp=100*delta,
            by_class={tag: pair(y[y == k], p[i, y == k], p[j, y == k]) for k, tag in enumerate(LABELS)})
    keys = {'length': [r['windows'] for r in sample]}
    for k in ('structure', 'joint_coarse', 'joint_exact'):
        keys[k] = [r['scope']['key'][s.KEYS.index(k)] for r in sample]
    auc = {k: conditional(y, margin, v, groups, draw and k == 'structure') for k, v in keys.items()}
    for k, z in auc.items():
        if z['strata']:
            check(z['balanced']['N0'] == .5 and (k == 'length' or z['balanced']['N1'] == .5),
                  'Within-stratum baseline must tie')
            time = s.MODES[mode][1]
            if k != 'length' and (time == 'off' or k == 'joint_exact'
                                  or (time == 'coarse' and k == 'joint_coarse')):
                check(z['balanced']['N2'] == .5, 'Identical Packet inputs must tie')
    support = cms[0].sum(1).tolist()
    return dict(n=len(y), groups=len(set(groups)), support=support, all_classes_present=all(support),
                metrics=measures, paired=paired, auc=auc,
                macro_interval_pp=group_interval(groups, y, p) if draw else None)


def decision(table):
    if not table:
        return None
    auc = table['auc']['structure']
    result = {}
    for tag in (*PRIMARY, 'N5-N3', 'N5-N2'):
        delta = table['paired'][tag]['delta_pp']
        gap = None if not auc['strata'] else auc['gap'][tag]
        result[tag] = dict(auc=gap, macro_pp=delta,
                           both_positive=None if gap is None else bool(gap > 0 and delta > 0))
    result['signal'] = (all(result[t]['both_positive'] for t in PRIMARY) if auc['strata'] else None)
    return result


def summarize(rows):
    cov = validate(rows)
    multi = [r for r in rows if r['windows'] >= 2]
    one = [r for r in rows if r['windows'] == 1]
    slices = dict(multi=multi, nine=[r for r in multi if r['windows'] == 9],
                  other=[r for r in multi if r['windows'] != 9], single=one,
                  mixed_B=[r for r in multi if r['scope']['mixed_B']])
    for j, k in enumerate(s.KEYS):
        slices['unseen_'+k] = [r for r in multi if r['scope']['seen'][j] == 0]
    tables = {m: {k: describe(v, m, m == 'coarse' and k == 'multi') for k, v in slices.items()}
              for m in s.MODES}
    notes = {m: {k: decision(t) for k, t in block.items()} for m, block in tables.items()}
    return dict(held_rows=len(rows), split_ids=binding(rows), coverage=cov, matched=len(multi)+len(one),
                overlap={k: overlap(slices[k]) for k in ('multi', 'single', 'nine', 'other')},
                sizes={k: len(v) for k, v in slices.items()}, tables=tables, comparison=notes,
                exploratory_signal=notes['coarse']['multi']['signal'], automatic_training=False)


def report(summary):
    held = summary['held']
    main = held['tables']['coarse']['multi']
    auc = main['auc']['structure']
    status = {True: '主表两项均超过可加与错配对照，仅记探索线索',
              False: '主表未同时超过可加与错配对照，独立贡献证据不足',
              None: '没有同结构跨类对，无法判断'}

    def number(v):
        return '—' if v is None else f'{v:.6f}'

    def interval(table, tag):
        return '—' if not table else ' 至 '.join(map(number, table[tag]))

    out = ['# N0–N6 同结构流的跨粒度可分性', '', '**'+status[held['exploratory_signal']]+'。**',
           '', '只在训练集内部诊断。C 已反复用于探索。表中差额为 N5 减对照，Macro-F1 差用百分点，AUC 差用原值。',
           '', '|C 区|总数|零窗|单窗|多窗|其中 9 窗|', '|---|---:|---:|---:|---:|---:|']
    for name in ('all', 'WebBased', 'Recon'):
        t = held['coverage'][name]
        out.append(f"|{name}|{t['n']}|{t['zero']}|{t['one']}|{t['multi']}|{t['nine']}|")
    out += ['', '## 主表 · 粗时间，多窗', '',
            f"同结构两类共现 {auc['strata']} 层，涉及 {auc['groups']} 组、WebBased {auc['web']} 条、"
            f"Recon {auc['recon']} 条、{auc['pairs']} 对。最大层占配对比例 {number(auc['largest_share'])}。",
            '', '|组|Macro-F1 %|Web→Recon|Recon→Web|等长 AUC|同结构 AUC|按对加权 AUC|',
            '|---|---:|---:|---:|---:|---:|---:|']
    for arm, score in main['metrics'].items():
        cols = [main['auc']['length']['balanced'], auc['balanced'], auc['weighted']]
        values = '|'.join(number(t[arm] if t else None) for t in cols)
        a, b = score['web_recon']
        out.append(f"|{arm} {NAMES[arm]}|{100*score['macro']:.6f}|{a}|{b}|{values}|")
    out += ['', '|比较|修复|退步|净变|Δ百分点|接收组区间|Δ同结构 AUC|结构区间|',
            '|---|---:|---:|---:|---:|---|---:|---|']
    for tag in (*PRIMARY, 'N5-N3', 'N5-N2'):
        p = main['paired'][tag]
        diff = number(auc['gap'][tag] if auc['gap'] else None)
        out.append(f"|{tag}|{p['repairs']}|{p['regressions']}|{p['net']}|{number(p['delta_pp'])}|"
                   f"{interval(main['macro_interval_pp'], tag)}|{diff}|{interval(auc['interval'], tag)}|")
    out += ['', '## 长度与时间敏感性', '']
    for k, label in (('other', '剔除 9 窗'), ('unseen_exact', '精确时间未见'),
                     ('unseen_coarse', '粗时间未见'), ('off', '去时间'), ('minimal', '仅四列且去时间')):
        note = held['comparison'][k]['multi'] if k in s.MODES else held['comparison']['coarse'][k]
        status = None if note is None else note['signal']
        out.append('- '+label+'时，'+{None: '同结构支持不足', True: '两项均高于 N4 和 N6',
                                   False: '两项未同时高于 N4 和 N6'}[status]+'。')
    out += ['', '各分层仅用于解释，不能替代主表。', '',
            '|表 / 范围|条数|八类齐|同结构层|跨类对|ΔAUC 对 N4 / N6|Δ百分点 对 N4 / N6|',
            '|---|---:|---|---:|---:|---|---|']
    for m, tables in held['tables'].items():
        for name, data in tables.items():
            if data is None:
                out.append(f'|{m} / {name}|0|—|—|—|—|—|')
                continue
            note = held['comparison'][m][name]
            support = data['auc']['structure']
            diff = [' / '.join(number(note[k][f]) for k in PRIMARY) for f in ('auc', 'macro_pp')]
            full = '是' if data['all_classes_present'] else '否'
            out.append(f"|{m} / {name}|{data['n']}|{full}|{support['strata']}|{support['pairs']}|"
                       f"{diff[0]}|{diff[1]}|")
    out += ['', '|多窗模式|C 不同模式数|A 已见条数|B 已见条数|均未见条数|',
            '|---|---:|---:|---:|---:|']
    for key, z in held['overlap']['multi'].items():
        out.append(f"|{key}|{z['distinct_C']}|{z['A']}|{z['B']}|{z['unseen']}|")
    out += ['', '|多窗表|共同宽度|N4 秩|N5 秩|N6 秩|', '|---|---:|---:|---:|---:|']
    for m, tech in summary['diagnostics']['multi'].items():
        d = tech['designs']
        out.append(f"|{m}|{d['N4']['width']}|{d['N4']['rank']}|{d['N5']['rank']}|{d['N6']['rank']}|")
    out += ['', '单窗独立拟合，零窗只统计。缺类 F1 记零。破折号表示无可比支持或区间不可算。',
            '区间固定供体与读出。若仅精确时间、已见模式或 9 窗有改善，仍需考虑记忆与长度集中。'
            '同结构去时间后 Packet 输入恒定，差异也可能来自结构特定的 Flow 变换。',
            '等宽不保证相同有效秩。分通道预期误差、同时间键排序及完整配对统计见 summary.json。'
            '未启动正式训练，无正式改判、验证或测试读取。']
    return '\n'.join(out)+'\n'
