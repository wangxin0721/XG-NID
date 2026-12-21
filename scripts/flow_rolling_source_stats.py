"""Recount the R tables from the train-internal C export, independent of any graph files."""
from collections import defaultdict

import numpy as np

from dpti_replay import LABELS, check
from flow_structure_stats import auc_wins, binding, confusion, coverage, f1, metrics, pair
from xgnid import flow_rolling_source as r

DRAWS = 1000
MATCHES = ('length', 'structure', 'coarse', 'exact', 'file', 'coarse_file')
ORDER = [g+'/'+a for g in r.GROUPS for a in r.ARMS]
FLOW = [ORDER.index(g+'/Flow') for g in r.GROUPS]
PAIRS = [(r.GROUPS.index(a), r.GROUPS.index(b)) for a, b in r.CONTRASTS]
DIFF = [a+'-'+b for a, b in r.CONTRASTS]


def slices(rows, files=True):
    n = np.array([v['windows'] for v in rows])
    masks = dict(multi=n >= 2, single=n == 1, nine=n == 9, other=(n >= 2) & (n != 9))
    for i, name in [(1, 'unseen_exact'), (2, 'unseen_coarse')]:
        masks[name] = np.array([v['windows'] >= 2 and not v['scope']['seen'][i] for v in rows])
    if files:
        source = np.array([v['file'] for v in rows])
        for j in (0, 1):
            masks['file'+str(j)] = (n >= 2) & (source == j)
    return {k: [rows[i] for i in np.flatnonzero(mask)] for k, mask in masks.items()}


def groups(rows, mode):
    """Partition into legal Cartesian products, then return to the original structural units."""
    check(mode in MATCHES, 'Unknown pairing condition')
    bins = defaultdict(lambda: defaultdict(lambda: [[], []]))
    for i, row in enumerate(rows):
        if row['label'] not in (1, 3):
            continue
        k = row['scope']['key']
        base = row['windows'] if mode == 'length' else k[0]
        time = k[2] if mode in ('coarse', 'coarse_file') else k[1] if mode == 'exact' else None
        shard = row['file'] if mode in ('file', 'coarse_file') else None
        bins[base][time, shard][int(row['label'] == 3)].append(i)
    return [v for b in bins.values() if (v := [(a, z) for a, z in b.values() if a and z])]


def support(bins):
    sizes = [sum(len(a)*len(b) for a, b in block) for block in bins]
    web = [sum(len(a) for a, _ in block) for block in bins]
    recon = [sum(len(b) for _, b in block) for block in bins]
    return dict(units=len(bins), cells=sum(map(len, bins)), web=sum(web), recon=sum(recon),
                pairs=sum(sizes), largest=max(sizes, default=0),
                close_to_singleton=sum(min(a, b) == 1 for a, b in zip(web, recon)))


def scope_counts(rows, files):
    out = {}
    for key, subset in slices(rows, files).items():
        modes = MATCHES if key in ('multi', 'single', 'other', 'nine') else ('structure',)
        out[key] = dict(n=len(subset), matches={m: support(groups(subset, m)) for m in modes
                                               if files or 'file' not in m})
    return out


def rank(rows, margins, mode):
    bins = groups(rows, mode)
    info = support(bins)
    if not bins:
        return dict(**info, balanced=None, weighted=None, same_rows=None), None
    per, sizes, relaxed = [], [], []
    for block in bins:
        weights = sum(len(a)*len(b) for a, b in block)
        wins = sum(auc_wins(margins[a], margins[b]) for a, b in block)
        per.append(wins/weights)
        sizes.append(weights)
        # Pool the exact same receivers inside this original structure. Disallow row re-entry.
        web = [i for a, _ in block for i in a]
        recon = [i for _, b in block for i in b]
        relaxed.append(auc_wins(margins[web], margins[recon])/(len(web)*len(recon)))
    matrix = np.stack(per)
    def table(v):
        return dict(zip(ORDER, v.tolist()))
    return dict(**info, balanced=table(matrix.mean(0)), weighted=table(np.average(matrix, 0, sizes)),
                same_rows=table(np.mean(relaxed, 0))), matrix


def deltas(arr):
    return np.stack([arr[..., a]-arr[..., b] for a, b in PAIRS], -1)


def intervals(rows, y, pred, matrix):
    def bounds(v):
        return dict(zip(DIFF, np.quantile(deltas(v), [.025, .975], axis=0).T.tolist()))
    auc = None
    if matrix is not None and len(matrix) > 1:
        rng = np.random.default_rng(42)
        draws = rng.integers(len(matrix), size=(DRAWS, len(matrix)))
        auc = bounds(matrix[:, FLOW][draws].mean(1))
    rng = np.random.default_rng(42)
    identities, inv = np.unique([u['group_id'] for u in rows], return_inverse=True)
    codes = 8*y+pred[FLOW]
    means = []
    for _ in range(DRAWS):
        sample = rng.integers(len(identities), size=len(identities))
        w = np.bincount(sample, minlength=len(identities))[inv.reshape(-1)]
        cm = np.array([np.bincount(k, weights=w, minlength=64) for k in codes]).reshape(-1, 8, 8)
        means.append(f1(cm).mean(1)*100)
    return dict(macro_pp=bounds(np.stack(means)), auc=auc, receiver_groups=len(identities),
                seed=42, draws=DRAWS)


def validate(rows):
    check(len({v['sample_id'] for v in rows}) == len(rows), 'Duplicate sample')
    for v in rows:
        check(r.s.b.fold(v['group_id']) == 4 and v['label'] in range(8) and v['file'] in (0, 1)
              and v['windows'] in range(20) and len(v['overlap']) == len(r.GROUPS)
              and all(k in range(4) for k in v['overlap']), 'Invalid C record')
        if not v['windows']:
            check(v['scope'] is None and v['out'] is None, 'Zero-window output')
            continue
        check(set(v['out']) == set(r.GROUPS), 'Missing source readout')
        for g, (pred, margins) in v['out'].items():
            check(len(pred) == len(margins) == len(r.ARMS) and np.isfinite(margins).all()
                  and all(type(k) is int and k in range(8) and (k != 1 or z >= 0) and (k != 3 or z <= 0)
                          for k, z in zip(pred, margins)), 'Bad predictions')
            if g == 'R0':
                check(pred[0] == pred[1] and margins[0] == margins[1], 'R0 equality failed')


def subset(rows, part):
    if not rows:
        return dict(n=0, reason='No train C support')
    y = np.array([v['label'] for v in rows])
    def stack(j):
        return np.array([[x for g in r.GROUPS for x in v['out'][g][j]] for v in rows])
    pred, margins = stack(0).T, stack(1)
    cm = confusion(y, pred)
    measures = {k: metrics(t) for k, t in zip(ORDER, cm)}
    match = {}
    modes = MATCHES if part in ('multi', 'single', 'other', 'nine') else ('structure',)
    for mode in modes:
        match[mode], matrix = rank(rows, margins, mode)
        if mode == 'structure':
            base = matrix
    paired = {}
    for a, b in r.CONTRASTS:
        for arm in r.ARMS:
            ia, ib = a+'/'+arm, b+'/'+arm
            new, old = pred[ORDER.index(ia)], pred[ORDER.index(ib)]
            t = match['structure']['balanced']
            paired[a+'-'+b+'/'+arm] = dict(**pair(y, new, old),
                delta_pp=100*(measures[ia]['macro']-measures[ib]['macro']),
                delta_auc=t[ia]-t[ib] if t else None,
                target={LABELS[k]: pair(y[y == k], new[y == k], old[y == k]) for k in (1, 3)})
    seen = np.array([v['overlap'] for v in rows])
    overlap = {g: np.bincount(seen[:, j], minlength=4).tolist() for j, g in enumerate(r.GROUPS)}
    return dict(n=len(rows), support=np.bincount(y, minlength=8).tolist(), metrics=measures,
                match=match, paired=paired, overlap=overlap,
                intervals=intervals(rows, y, pred, base) if part == 'multi' else None)


def summarize(rows):
    validate(rows)
    n = np.array([v['windows'] for v in rows])
    y = np.array([v['label'] for v in rows])
    return dict(n=len(rows), ids=binding(rows), coverage=coverage(y, n),
                slices={k: subset(v, k) for k, v in slices(rows).items()})


def report(summary):
    results = summary['held']['slices']
    main = results['multi']
    def fmt(x):
        return '—' if x is None else f'{x:.5f}'
    def get(t, name, arm, key='balanced'):
        return fmt(t[key][name+'/'+arm] if t[key] else None)
    rows = ['# R0–R6 滚动信息来源预检', '',
            '训练内部 C 区重复使用。没有正式训练、改判或验证与测试样本读取。— 表示缺少支持。',
            'R0 为基座。R1–R5 各自加入协议请求、TCP 标志、端口、平均时长、报文数。R6 合入除平均时长外的滚动列。',
            'P4 是上次含全部滚动列的参照。Block 仅用增量列，R0 取基座。Flow 为合并原列。各组都含长度。',
            '两种 N3 仅增加由 Flow 估算的行为。off 移除 Packet 间隔目标，Flow 保持原样。', '',
            '## 多窗同结构 WebBased 与 Recon', '',
            '|组|Block AUC|Flow 等权|Flow 按对|N3 精确|N3 去间隔|Flow 八类 Macro-F1 %|',
            '|---|---:|---:|---:|---:|---:|---:|']
    t = main['match']['structure']
    for g in r.GROUPS:
        row = [get(t, g, 'Block'), get(t, g, 'Flow'), get(t, g, 'Flow', 'weighted'),
               get(t, g, 'N3_exact'), get(t, g, 'N3_off'), fmt(main['metrics'][g+'/Flow']['macro']*100)]
        rows.append('|'+g+'|'+'|'.join(row)+'|')
    rows += ['', '|Flow 差值|等权 AUC 差|结构重采区间|Macro-F1 差（百分点）|接收组重采区间|修复|退步|净正确|',
             '|---|---:|---|---:|---|---:|---:|---:|']
    def interval(k, pair):
        q = main['intervals'][k]
        return ' 至 '.join(map(fmt, q[pair])) if q else '—'
    for key in DIFF:
        d = main['paired'][key+'/Flow']
        rows.append(f"|{key}|{fmt(d['delta_auc'])}|{interval('auc',key)}|{fmt(d['delta_pp'])}|"
                    f"{interval('macro_pp',key)}|{d['repairs']}|{d['regressions']}|{d['net']:+d}|")
    rows += ['', '## 9 窗集中与计权方式', '',
             '等权列先在结构内平均，再对结构取平均。按对列让每个合法跨类对占相同权重。同一流可出现在多个对中。',
             '', '|子集|组|结构数|对数|最大单结构对数|Flow 等权|Flow 按对|N3 精确等权|N3 精确按对|N3 去间隔等权|N3 去间隔按对|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for part in ('multi', 'nine', 'other', 'single'):
        if not results[part]['n']:
            continue
        t = results[part]['match']['structure']
        for g in r.GROUPS:
            scores = '|'.join(get(t, g, arm, stat) for arm in ('Flow', 'N3_exact', 'N3_off')
                              for stat in ('balanced', 'weighted'))
            rows.append(f"|{part}|{g}|{t['units']}|{t['pairs']}|{t['largest']}|{scores}|")
    rows += ['', '## 同长度与逐步收紧匹配条件', '',
             '各列为 Flow 等权 AUC。length 按长度等权，其他行按原结构等权。末列仅在相同入围流内解除附加匹配。',
             '', '|子集|条件|单位数|Web / Recon|对数|R0|R1|R2|R3|R4|R5|R6|P4|R6 解除附加匹配|',
             '|---|---|---:|---:|---:|'+'---:|'*9]
    for part, info in results.items():
        for mode, t in info.get('match', {}).items():
            scores = '|'.join(get(t, g, 'Flow') for g in r.GROUPS)
            rows.append(f"|{part}|{mode}|{t['units']}|{t['web']} / {t['recon']}|{t['pairs']}|"
                        f"{scores}|{get(t,'R6','Flow','same_rows')}|")
    rows += ['', '## 多窗 C 同窗数的原始列完全重复情况', '',
             '每组只比较该组新增块，R0 取基座。重复指原列取值完全一致，不能据此认定共享滚动历史。', '',
             '|组|仅见于 A|仅见于 B|两区都见过|均未见|至少一区重复率 %|',
             '|---|---:|---:|---:|---:|---:|']
    for g, (new, a, b, both) in main['overlap'].items():
        rows.append(f"|{g}|{a}|{b}|{both}|{new}|{100*(a+b+both)/main['n']:.3f}|")
    sources = summary['provenance']
    rows += ['', '## 来源审查与边界', '',
             f"全训练集两个历史文件名前缀下的图数分别为 {sources['file_counts'][0]} 和 {sources['file_counts'][1]}。",
             f"按参考公式检查当前流贡献下界，低于下界的单元数为 {summary['rolling']['violations']}。",
             '各组支持、设计秩、混淆与配对统计详见 summary.json。',
             '同旧文件仅控制处理后的文件来源。图中缺少可核实的采集批次、滚动成员与可用时间。',
             '参考窗口含当前流。去掉平均时长仍保留排序和活动密度信息。无法据此证明跨流消息、排除泄漏或自动晋级。']
    return '\n'.join(rows)+'\n'
