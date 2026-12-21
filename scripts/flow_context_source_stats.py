"""Recount P-stage scores and errors on fixed C rows. No learned decision rule."""
from collections import defaultdict

import numpy as np
import torch

from dpti_replay import LABELS, check
from flow_structure_stats import auc_wins, binding, confusion, coverage, f1, metrics, pair
from xgnid import flow_context_source as p

DRAWS = 1000
GROUPS = tuple(p.COLS)


def rotation(rows):
    return p.shape_rotation([r['sample_id'] for r in rows], [r['group_id'] for r in rows],
                            [r['scope']['key'][0] if r['windows'] else None for r in rows])


def validate(rows):
    ids = [r['sample_id'] for r in rows]
    groups = [r['group_id'] for r in rows]
    n = torch.tensor([r['windows'] for r in rows])
    folds = torch.tensor([p.s.b.fold(g) for g in groups])
    check((folds == 4).all(), 'Non-C record')
    length = p.s.partners(ids, groups, n, folds)
    shape = rotation(rows)
    names = {m+'/'+k for m in p.TIMES for k in GROUPS}
    for r, a, b in zip(rows, length.tolist(), shape.tolist()):
        check(r['donor'] == (ids[a] if a >= 0 else None)
              and r['shape_donor'] == (ids[b] if b >= 0 else None)
              and r['label'] in range(8), 'Donor or label drift')
        if a < 0:
            check(r['scope'] is None and r['out'] is None, 'Zero-window output')
            continue
        check(set(r['out']) == names, 'Missing source or exposure')
        for name, (pred, gap, mse, change) in r['out'].items():
            w = 4 if name.startswith('exact/') else 3
            check(len(pred) == len(gap) == 8 and len(mse) == 4 and len(change) == 2
                  and all((v is None) == (b < 0) for v in (pred[-1], gap[-1], mse[-1], change[-1])),
                  'Bad missing-data mask')
            stop = 8 if b >= 0 else 7
            check(all(type(v) is int and v in range(8) for v in pred[:stop])
                  and all(z == z and abs(z) < float('inf') for z in gap[:stop])
                  and all((k != 1 or z >= 0) and (k != 3 or z <= 0)
                          for k, z in zip(pred[:stop], gap[:stop]))
                  and all(len(c) == w and all(0 <= x < float('inf') for x in c)
                          for c in mse[:stop-4])
                  and all(type(v) is bool for v in change[:stop-6]), 'Malformed scores or errors')
        for g in GROUPS:
            direct, off = r['out']['exact/'+g], r['out']['off/'+g]
            check(all(direct[k][:2] == off[k][:2] for k in (0, 1)), 'Packet time leaked to raw readouts')
            if g == 'P0':
                check(all(direct[k][0] == direct[k][1] for k in (0, 1)), 'Base readouts disagree')
    return length.numpy(), shape.numpy()


def conditional(rows, y, scores):
    keys = defaultdict(list)
    for i in np.flatnonzero((y == 1) | (y == 3)):
        keys[rows[i]['scope']['key'][0]].append(i)
    sizes, auc = [], []
    for indices in keys.values():
        z = np.asarray(indices)
        w, r = z[y[z] == 1], z[y[z] == 3]
        if len(w) and len(r):
            sizes.append(len(w)*len(r))
            auc.append(auc_wins(scores[w], scores[r])/sizes[-1])
    return np.asarray(auc).reshape(-1, scores.shape[1]), sizes


def separation(rows, y, scores, names):
    a, sizes = conditional(rows, y, scores)
    if not sizes:
        return dict(strata=0, pairs=0, balanced=None, weighted=None)
    return dict(strata=len(a), pairs=sum(sizes), balanced=dict(zip(names, a.mean(0).tolist())),
                weighted=dict(zip(names, np.average(a, weights=sizes, axis=0).tolist())))


def errors(mse, n, change):
    result = {}
    for k, channel in enumerate(p.CHANNELS[:mse.shape[2]]):
        result[channel] = {}
        for mode, weights in [('per_flow', None), ('per_edge', n)]:
            values = np.average(mse[:, :, k], axis=0, weights=weights)
            result[channel][mode] = dict(zip(p.ERRORS, values.tolist()))
            result[channel][mode]['relative_mse_reduction'] = (
                float(1-values[1]/values[0]) if values[0] > 0 else None)
    return dict(mse=result, changed_mu=dict(zip(p.ERRORS[2:], change.sum(0).tolist())),
                changed_fraction=dict(zip(p.ERRORS[2:], change.mean(0).tolist())))


def compare(y, new, old, measures, i, j):
    return dict(**pair(y, new, old), delta_pp=100*(measures[i]['macro']-measures[j]['macro']),
                target={LABELS[k]: pair(y[y == k], new[y == k], old[y == k]) for k in (1, 3)})


def table(rows, name, matched=False):
    if not rows:
        return None
    w = 8 if matched else 7
    names = p.ARMS[:w]
    y = np.array([r['label'] for r in rows])
    n = np.array([r['windows'] for r in rows])
    values = [r['out'][name] for r in rows]
    scores = np.array([v[1][:w] for v in values])
    pred = np.array([v[0][:w] for v in values]).T
    mse = np.array([v[2][:w-4] for v in values])
    changed = np.array([v[3][:w-6] for v in values])
    codes = np.array([r['scope']['key'][0] for r in rows])
    mixed = np.intersect1d(codes[y == 1], codes[y == 3])
    eligible = np.isin(codes, mixed) & ((y == 1) | (y == 3))
    wr = dict(rows=int(eligible.sum()), changed_mu=dict(zip(
        p.ERRORS[2:], changed[eligible].sum(0).tolist())))
    cm = confusion(y, pred)
    measures = {k: metrics(c) for k, c in zip(names, cm)}
    pairs = {}
    contrasts = [(4, 3), (4, 5), (4, 6), (3, 2)] if not matched else [(4, 6), (4, 7)]
    for a, b in contrasts:
        pairs[names[a]+'-'+names[b]] = compare(y, pred[a], pred[b], measures, names[a], names[b])
    return dict(n=len(y), support=cm[0].sum(1).tolist(), metrics=measures, mixed_web_recon=wr,
                auc=separation(rows, y, scores, names), paired=pairs, **errors(mse, n, changed))


def boot(rows, y, pred, auc):
    """Common draws for all seven N3 probes. C group counts and structure counts differ."""
    def interval(values):
        if len(values) == 0:
            return None
        x = np.stack(values)
        return dict(zip(GROUPS, np.quantile(x-x[:, :1], [.025, .975], axis=0).T.tolist()))
    rng = np.random.default_rng(42)
    structure = []
    if len(auc) > 1:
        for _ in range(DRAWS):
            structure.append(auc[rng.integers(len(auc), size=len(auc))].mean(0))
    groups, ix = np.unique([r['group_id'] for r in rows], return_inverse=True)
    rng = np.random.default_rng(42)
    bins = 8*y+pred
    scores = []
    for _ in range(DRAWS):
        draw = rng.integers(len(groups), size=len(groups))
        weights = np.bincount(draw, minlength=len(groups))[ix.reshape(-1)].astype(float)
        cm = np.stack([np.bincount(z, weights=weights, minlength=64) for z in bins])
        scores.append(100*f1(cm.reshape(-1, 8, 8)).mean(1))
    return dict(seed=42, draws=DRAWS, receiver_groups=len(groups), strata=len(auc),
                auc=interval(structure), macro_pp=interval(scores))


def contrasts(rows, mode, tables, primary):
    if not rows:
        return None
    y = np.array([r['label'] for r in rows])
    pred = np.array([[r['out'][mode+'/'+g][0][2] for r in rows] for g in GROUPS])
    margins = np.array([[r['out'][mode+'/'+g][1][2] for g in GROUPS] for r in rows])
    auc, _ = conditional(rows, y, margins)
    measures = {g: tables[g]['metrics']['N3'] for g in GROUPS}
    gaps = {}
    for i, group in enumerate(GROUPS):
        item = compare(y, pred[i], pred[0], measures, group, 'P0')
        item['delta_auc'] = float((auc[:, i]-auc[:, 0]).mean()) if len(auc) else None
        gaps[group] = item
    return dict(vs_P0=gaps, intervals=boot(rows, y, pred, auc) if primary else None)


def collision_total(bins):
    if not bins:
        return None
    cells = np.array([v['cells'] for v in bins])
    counts = cells.sum(0)
    check((cells >= 0).all() and np.array_equal(cells.sum(1), [v['web']*v['recon'] for v in bins]),
          'Pair cells inconsistent')
    result = dict(strata=len(bins), pairs=int(counts.sum()), cells=counts.tolist())
    for bit, key in ((4, 'raw'), (2, 'mu'), (1, 'score')):
        subset = cells[:, (np.arange(8) & bit) > 0].sum(1)
        result[key] = dict(tied=int(subset.sum()), weighted=float(subset.sum()/counts.sum()),
                           balanced=float((subset/cells.sum(1)).mean()))
    return result


def signal(full, common):
    if not common or not full['auc']['pairs'] or not common['auc']['pairs']:
        return None
    def beats(t, k):
        return (t['auc']['balanced']['N5'] > t['auc']['balanced'][k]
                and t['metrics']['N5']['macro'] > t['metrics'][k]['macro'])
    return bool(all(beats(full, a) for a in ('N4', 'N6')) and
                all(beats(common, a) for a in ('Len', 'Shape')) and
                min(common['changed_mu'].values()) > 0)


def summarize(rows, collisions):
    dl, ds = validate(rows)
    y = np.array([r['label'] for r in rows])
    n = np.array([r['windows'] for r in rows])
    slices = dict(multi=n >= 2, single=n == 1, nine=n == 9, other=(n >= 2) & (n != 9))
    for k, field in [('mixed_B', None), ('unseen_exact', 1), ('unseen_coarse', 2)]:
        slices[k] = np.array([r['windows'] >= 2 and (r['scope']['mixed_B'] if field is None
                              else r['scope']['seen'][field] == 0) for r in rows])
    results = {}
    for part, take in slices.items():
        full = [rows[i] for i in np.flatnonzero(take)]
        selected = np.flatnonzero(take & (ds >= 0))
        common = [rows[i] for i in selected]
        same = sum(rows[i]['scope']['key'][0] == rows[dl[i]]['scope']['key'][0] for i in selected)
        section = dict(n=len(full), matched=len(common), uncovered=len(full)-len(common),
                       len_same_shape=same, same_donor=int((ds[selected] == dl[selected]).sum()))
        for mode in p.TIMES:
            tables, matched, flags, ties = {}, {}, {}, {}
            for g in GROUPS:
                name = mode+'/'+g
                tables[g] = table(full, name)
                matched[g] = table(common, name, True)
                flags[g] = signal(tables[g], matched[g])
                if part in ('multi', 'single', 'nine', 'other'):
                    cells = collisions['single' if part == 'single' else 'multi'][name]
                    bins = [v for v in cells.values() if part in ('multi', 'single') or
                            ((part == 'nine') == (v['n'] == 9))]
                    ties[g] = collision_total(bins)
                    if full:
                        check((ties[g] or {'pairs': 0})['pairs'] == tables[g]['auc']['pairs'],
                              'Pair support drift')
            section[mode] = dict(full=tables, common=matched, ties=ties, paired_signal=flags,
                                 N3=contrasts(full, mode, tables, part == 'multi' and mode == 'exact'))
        results[part] = section
    return dict(n=len(rows), ids=binding(rows), coverage=coverage(y, n), slices=results)


def report(summary):
    parts = summary['held']['slices']
    def show(x):
        return '—' if x is None else f'{x:.5f}'
    def auc(t, arm):
        return show(t['auc']['balanced'][arm] if t and t['auc']['pairs'] else None)
    m = parts['multi']
    replay = [v for block in summary['replay'].values() for v in block.values()]
    lines = ['# P0–P6 条件信息来源与跨粒度可辨识性', '',
             '仅为重复使用的训练区 C 诊断。没有正式训练或验证、测试读取。',
             f"历史判决核对 {sum(t['predictions'] for t in replay)} 项，分差最大绝对误差 "
             f"{max(t['max_abs_error'] for t in replay):.4g}，容差 {p.TOL:g}。",
             f"多窗 {m['n']} 条，同结构置换可用 {m['matched']} 条。两种置换取到同一供体 "
             f"{m['same_donor']} 条，不能视为两次独立重复。", '',
             'P1–P5 在 P0 上分别加协议、时长、到达间隔、滚动统计、包大小变化与过期标记。P6 使用全部列。', '',
             '## 多窗精确时间与 P0 的对比', '',
             '|组|增量组单用 AUC|Flow AUC|N3 AUC|差值|结构重采区间|N3 Macro-F1 %|净正确|',
             '|---|---:|---:|---:|---:|---|---:|---:|']
    block = parts['multi']['exact']
    for g, t in block['full'].items():
        d = block['N3']['vs_P0'][g]
        ci = block['N3']['intervals']['auc']
        bounds = ' 至 '.join(map(show, ci[g])) if ci else '—'
        lines.append(f"|{g}|{auc(t,'Block')}|{auc(t,'Flow')}|{auc(t,'N3')}|{show(d['delta_auc'])}|"
                     f"{bounds}|{100*t['metrics']['N3']['macro']:.4f}|{d['net']:+d}|")
    lines += ['', 'AUC 为同结构等权，缺支持用破折号。Block 在 P0 取基座，在 P6 取全部新增列。',
              '', '|组|跨类对|原列相同|预期相同|N3 打平|方向|载荷差|绝对差|间隔|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g, t in block['full'].items():
        z = block['ties'][g]
        err = '|'.join(show(v['per_flow']['relative_mse_reduction']) for v in t['mse'].values())
        counts = '|'.join(str(z[a]['tied']) for a in ('raw', 'mu', 'score')) if z else '—|—|—'
        lines.append(f"|{g}|{t['auc']['pairs']}|{counts}|{err}|")
    lines += ['', '最后四列是相对 A 同长均值的逐流 MSE 降幅，负数表示误差增加。', '',
              '## 同结构分类与时间对照', '',
              '每格为同结构等权 AUC 与八类 Macro-F1 百分数。off 只移除 Packet 间隔，Flow 列保持不变。', '',
              '|范围|组|混合结构|跨类对|N3 Flow 与预期|N4 可加|N5 本流|N6 独立拟合错配|',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for part in ('multi', 'nine', 'other', 'single'):
        for mode in p.TIMES:
            for g, t in parts[part][mode]['full'].items():
                if t:
                    vals = '|'.join(auc(t, a)+' / '+show(100*t['metrics'][a]['macro'])
                                    for a in ('N3', 'N4', 'N5', 'N6'))
                    lines.append(f"|{part} {mode}|{g}|{t['auc']['strata']}|{t['auc']['pairs']}|{vals}|")
    lines += ['',
              '## 配对检查', '', '固定 N5 读出，在相同可配行上比较。单元格为等权 AUC 与八类 Macro-F1 百分数。',
              '', '|范围|组|可配 / 总数|N5 本流|Len 等长|Shape 同结构|Shape 改变预期数|配对线索|',
              '|---|---|---:|---:|---:|---:|---:|---|']
    for part, section in parts.items():
        for mode in p.TIMES:
            for g, t in section[mode]['common'].items():
                if not t:
                    lines.append(f'|{part} {mode}|{g}|0 / {section["n"]}|—|—|—|—|无支持|')
                    continue
                vals = '|'.join(auc(t, a)+' / '+show(100*t['metrics'][a]['macro'])
                                for a in ('N5', 'Len', 'Shape'))
                note = {True: '候选', False: '不足', None: '无支持'}[section[mode]['paired_signal'][g]]
                lines.append(f"|{part} {mode}|{g}|{section['matched']} / {section['n']}|{vals}|"
                             f"{t['changed_mu']['shape_donor']}|{note}|")
    lines += ['', '配对线索还要求全体 N5 同时高于 N4 和 N6。缺类 F1 按零计算。副表不替代多窗主表。',
              '同结构只固定窗口数、有向端点码与逐边载荷变化。去时间或非 9 窗反转时需限制解释。',
              'Flow 来源判别力、行为预测误差和配对作用分别判读。输入宽度不同，不能按增量分摊贡献。',
              '参考实现按文件、首见时间与 IP 组取最近 350 行，包含当前流。历史成员、同时间次序、'
              '跨划分重叠和可用时刻无法从训练图证明。P4 与 P6 仅供来源诊断。',
              '分臂秩、混淆矩阵、配对修复与退步、按边误差、预期变化和来源审计见 summary.json。']
    return '\n'.join(lines)+'\n'
