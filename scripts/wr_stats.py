"""W1-W6 recount from redacted rows. No graph or estimator required."""
import numpy as np

from xgnid import wr_bidirectional as w
from within_structure_stats import contrast, avg

require, EPS = w.require, w.EPS
NAMES = tuple(a+'_'+k for a in w.ARMS for k in w.MODES)
CONTROL = ('D', 'P', 'LxP')
DIFF = [('E_'+m, a+'_'+m) for m in w.MODES for a in CONTROL] + [
    (a+'_pair', a+'_'+m) for a in w.ARMS for m in ('base', 'single', 'flip')]


def expanded(rows, view):
    obs = np.array([bool(r['filled']) for r in rows])
    out = {}
    for a in w.ARMS:
        z = np.array([r[view]['base'][a] for r in rows])
        d = np.array([r[view]['delta'][a] for r in rows])
        require(z.shape == (len(rows), 8) and d.shape == (len(rows), 3)
                and np.isfinite(z).all() and np.isfinite(d).all()
                and not d[~obs].any(), 'W invalid score')
        if out:
            require(np.array_equal(out['P_base'][~obs], z[~obs]), 'No-content mismatch')
        out[a+'_base'] = z
        for j, m in enumerate(w.MODES[1:]):
            q = z.copy()
            q[:, 1] += d[:, j]
            q[:, 3] -= d[:, j]
            out[a+'_'+m] = q
    return out


def paired_change(p, q, y):
    hit, old = p == y, q == y
    return dict(repairs=int((hit & ~old).sum()), regressions=int((old & ~hit).sum()),
                wrong_switch=int((~hit & ~old & (p != q)).sum()), net=int(hit.sum()-old.sum()))


def classify(scores, y, mask):
    if not mask.any():
        return None
    actual = y[mask]
    pred, measures, changes = {}, {}, {}
    for key, raw in scores.items():
        z = raw[mask]
        p = pred[key] = z.argmax(1)
        cm = np.bincount(actual*8+p, minlength=64).reshape(8, 8)
        f = 2*np.diag(cm)/np.maximum(1, cm.sum(0)+cm.sum(1))
        measures[key] = dict(correct=int(cm.trace()), macro=avg(f), f1=f.tolist(),
                             loss=avg(np.sum((z-np.eye(8)[actual])**2, axis=1)),
                             wr=int(cm[1,3]), rw=int(cm[3,1]), confusion=cm.tolist())
    for a, b in DIFF:
        rec = paired_change(pred[a], pred[b], actual)
        rec.update(pp=100*(measures[a]['macro']-measures[b]['macro']),
                   loss_gain=measures[b]['loss']-measures[a]['loss'])
        changes[a+'-'+b] = rec
    return dict(n=len(actual), scores=measures, changes=changes)


def sensitivity(units, values):
    r = contrast(values)
    ordered = sorted(range(len(units)), key=lambda k:(-units[k]['pairs'], units[k]['s']))
    r['without_three'] = avg([values[k] for k in ordered[3:]]) if len(units) >= 5 else None
    return r


def order(x):
    return float(((x > EPS) + .5*(np.abs(x) <= EPS)).mean())


def expected_other(rows, mask, margins):
    """Uniform same-S, different-group replacement. Classes never filter donors."""
    alt = np.full_like(margins, np.nan)
    for ix in w.v.groups(rows, mask).values():
        if len(ix) < 2:
            continue
        total = margins[ix].sum(0)
        by = {}
        for i in ix:
            by.setdefault(rows[i]['group_id'], []).append(i)
        for ids in by.values():
            if len(ids) < len(ix):
                alt[ids] = (total - margins[ids].sum(0))/(len(ix)-len(ids))
    return alt


def rank(rows, view, scope, scores, y, mask, classes):
    a, b = classes
    names = list(scores) if classes == w.WR else [k+'_base' for k in w.ARMS]
    d = np.stack([scores[k][:, a]-scores[k][:, b] for k in names], axis=1)
    other = expected_other(rows, mask, d)
    cells = w.pairs(rows, y, mask, classes)
    endpoints = np.zeros(len(rows), dtype=bool)
    units, foreign = [], []
    max_error = 0.
    for s, (i, j) in cells.items():
        ix, freq = np.unique(np.r_[i, j], return_counts=True)
        endpoints[ix] = True
        rec = dict(s=list(s), pairs=len(i), n=len(ix), reuse_max=int(freq.max()),
                   reuse_hist={str(k):int((freq==k).sum()) for k in np.unique(freq)},
                   left=len(np.unique(i)), right=len(np.unique(j)), metrics={})
        diff = d[i]-d[j]
        foreign_rows = [rows[k][view]['foreign'].get(scope) for k in ix] if classes == w.WR else []
        require(not any(foreign_rows) or all(foreign_rows), 'W asymmetric donor set')
        if any(foreign_rows):
            n = foreign_rows[0]['n']
            require(n > 0 and all(t['n']==n for t in foreign_rows), 'Different X donors')
            shifts = np.array([t['shift'] for t in foreign_rows])
            require(shifts.shape == (len(ix), len(w.MODES)) and np.isfinite(shifts).all(), 'X shifts')
            change = shifts[np.searchsorted(ix, i)] - shifts[np.searchsorted(ix, j)]
            swap = dict(s=list(s), pairs=len(i), donors=n, n=len(ix), modes={})
            for h, mode in enumerate(w.MODES):
                actual = diff[:, names.index('E_'+mode)]
                alt = actual+change[:, h]
                swap['modes'][mode] = dict(true=order(actual), foreign=order(alt),
                    advantage=order(actual)-order(alt), margin_gain=avg(actual-alt),
                    over={k:order(actual)-order(diff[:, names.index(k+'_'+mode)]) for k in CONTROL})
            foreign.append(swap)
        for k, name in enumerate(names):
            z = scores[name]
            # Verify the identity by summing the two actual squared-loss changes.
            def loss(ids, c):
                return ((z[ids]-np.eye(8)[c])**2).sum(1)
            swapped = (loss(j, a)-loss(i, a)+loss(i, b)-loss(j, b))*.5
            max_error = max(max_error, float(abs(swapped-diff[:, k]).max()))
            null = other[i, k]-other[j, k]
            require(np.isfinite(null).all(), 'Missing matched donor')
            rec['metrics'][name] = dict(order=order(diff[:, k]), margin=avg(diff[:, k]),
                                         null_margin=avg(null), gain=avg(diff[:, k]-null))
        units.append(rec)
    require(max_error < 1e-9, 'W reciprocal identity')
    n = sum(t['pairs'] for t in units)
    sizes = sorted((t['pairs'] for t in units), reverse=True)
    res = dict(groups=len(units), pairs=n, endpoints=int(endpoints.sum()),
               eligible=int((mask & np.isin(y, classes)).sum()),
               largest=sizes[0]/n if n else None, top3=sum(sizes[:3])/n if n else None,
               identity_max=max_error, units=units, averages={}, contrasts={})
    for key in names:
        res['averages'][key] = {k:avg([u['metrics'][key][k] for u in units])
                                for k in ('order','margin','null_margin','gain')}
    for left, right in DIFF:
        if left in names and right in names:
            res['contrasts'][left+'-'+right] = {
                k:sensitivity(units, [u['metrics'][left][k]-u['metrics'][right][k] for u in units])
                for k in ('order','margin')}
    if classes == w.WR:
        stats = {}
        for m in w.MODES:
            terms = [t['modes'][m] for t in foreign]
            stats[m] = dict(order=sensitivity(foreign,[t['advantage'] for t in terms]),
                            margin=sensitivity(foreign,[t['margin_gain'] for t in terms]),
                            over={k:avg([t['over'][k] for t in terms]) for k in CONTROL})
        res['x_swap'] = dict(groups=len(foreign), units=foreign, contrasts=stats)
    return res, endpoints


def panel(rows, view, scope, raw, y, allowed):
    wr, paired = rank(rows, view, scope, raw, y, allowed, w.WR)
    bs, _ = rank(rows, view, scope, raw, y, allowed, w.BS)
    # Full-panel classification includes unavailable P, with the shared fallback.
    full = np.ones(len(y), bool) if scope == 'all' else allowed
    return dict(wr=wr, bs=bs, endpoints=classify(raw, y, paired),
                all_wr=classify(raw, y, full & np.isin(y, w.WR)),
                content=classify(raw, y, allowed), full=classify(raw, y, full))


def recount(rows, inner=False):
    y = np.array([r['label'] for r in rows], dtype=np.int64)
    require(((0 <= y) & (y < 8)).all(), 'Class out of bounds')
    groups = w.masks(rows, inner)
    out = {}
    for view in (('inner',) if inner else ('main', 'isolated')):
        raw = expanded(rows, view)
        for scope, allow in groups.items():
            name = view if scope == 'all' else view+'_'+scope
            out[name] = panel(rows, view, scope, raw, y, allow)
    return out


def decisions(panels, specs):
    critical = ('isolated', 'inner')
    def rank_delta(q, right, mode='base'):
        return q['wr']['contrasts']['E_'+mode+'-'+right]['order']
    def stable():
        if any(q['wr']['groups'] < 2 for q in panels.values()):
            return None
        for key, q in panels.items():
            r = rank_delta(q, 'D_base')
            if r['mean'] <= EPS:
                return False
            if key in critical:
                if r['without_three'] is None:
                    return None
                if min(r['ci'][0], r['min_delete'], r['without_three'],
                       rank_delta(q,'P_base')['mean'], rank_delta(q,'LxP_base')['mean']) <= EPS:
                    return False
        return True
    def correspondence(mode):
        groups = [panels[k]['wr']['x_swap'] for k in (*critical, 'isolated_template')]
        if any(t['groups'] < 2 for t in groups):
            return None
        for t in groups:
            r = t['contrasts'][mode]
            if min(r['order']['mean'], r['margin']['mean'], r['margin']['ci'][0],
                   *r['over'].values()) <= EPS:
                return False
        return True
    def converts(controls):
        if any(panels[k]['wr']['groups'] < 2 for k in critical):
            return None
        for k in critical:
            q = panels[k]
            for right in controls:
                a = q['full']['changes']['E_pair-'+right]
                if min(rank_delta(q, right, 'pair')['mean'], a['net'], a['pp'], a['loss_gain']) <= EPS:
                    return False
        return True
    enough = all(t['supported'] for t in specs)
    return dict(stable_rank=stable(), correspondence_base=correspondence('base'),
                correspondence_pair=correspondence('pair') if enough else None,
                pair_transfer=converts(['E_base', 'E_single', 'E_flip']) if enough else None,
                pair_beats_controls=converts([k+'_pair' for k in CONTROL]) if enough else None,
                fit_support=enough, automatic_training=False, novelty_established=False)


def report(s):
    p = s['results']
    def fmt(x):
        return '—' if x is None else f'{x:.6f}'
    def decide(x):
        return '未辨识' if x is None else ('支持线索' if x else '未支持')
    lines = ['# W0–W6 同结构跨类别双向反事实判别预检','',
        'V 已复现。C 为反复探索的训练内部留出，inner 为 B 按结构及组隔离的折外复核。'
        '所有分数来自闭式探针。正式模型更新、正式判决变更、验证和测试读取均为 0。','',
        '## W1–W2 WebBased／Recon 结构等权正序率','',
        '|面板|结构|对数|端点|P|D|布局交互|E|E−D 描述区间|去前三组差|可换 X 组|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    for key, q in p.items():
        r = q['wr']
        diff = r['contrasts']['E_base-D_base']['order']
        ci = diff['ci']
        row = [key, r['groups'], r['pairs'], r['endpoints'],
               *(fmt(r['averages'][a+'_base']['order']) for a in w.ARMS),
               ', '.join(map(fmt,ci)) if ci else '—',fmt(diff['without_three']),r['x_swap']['groups']]
        lines.append('|'+'|'.join(map(str,row))+'|')
    lines += ['', '## W3–W5 监督、对应关系与八分类','',
        '组内互换 P 只检验内容。额外 X 用布局相同且不同来源的条件因子均值替代，保留原主效应。'
        '无支持保留缺失。Δ 为 E pair 相对 E base，全体包括共用 DFL 回退的无内容流。','',
        '|面板|E base 正序|single|flip|pair|真实减替代 X 正序差（pair）|全体 F1 %（pair）|Δ pp|修/退|端点净正确|W→R/R→W（pair）|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|']
    for key in ('main','isolated','inner'):
        q = p[key]
        r = q['wr']
        a = q['full']['changes']['E_pair-E_base']
        b = q['full']['scores']['E_pair']
        ends = q['endpoints']
        row = [key, *(fmt(r['averages']['E_'+m]['order']) for m in ('base','single','flip','pair')),
               fmt(r['x_swap']['contrasts']['pair']['order']['mean']),fmt(100*b['macro']),fmt(a['pp']),
               str(a['repairs'])+'/'+str(a['regressions']),
               ends['changes']['E_pair-E_base']['net'] if ends else '—',str(b['wr'])+'/'+str(b['rw'])]
        lines.append('|'+'|'.join(map(str,row))+'|')
    lines += ['', '## 两种互换的含义','',
        '同结构组的 Flow 一致。第一项比较真实载荷与随机同结构载荷，第二项固定载荷只替换交互中的 Flow 因子。'
        '两项都用真实分差减替代期望分差，第二项只在有异 X 供体的组上计算。','',
        '|面板|监督|同 S 换 P 分差增量|可换 X 组数|同布局换 X 分差增量|X 分差描述区间|',
        '|---|---|---:|---:|---:|---|']
    for key, q in p.items():
        r = q['wr']
        for mode in ('base','pair'):
            swap = r['x_swap']
            margin = swap['contrasts'][mode]['margin']
            ci = margin['ci']
            row = [key, mode, fmt(r['averages']['E_'+mode]['gain']), swap['groups'],
                   fmt(margin['mean']), ', '.join(map(fmt,ci)) if ci else '—']
            lines.append('|'+'|'.join(map(str,row))+'|')
    lines += ['', '## W6 分项结论','']
    for key,title in [('stable_rank','跨结构排序稳定性'),('correspondence_base','真实 X 对应贡献（base）'),
                      ('correspondence_pair','真实 X 对应贡献（pair）'),('pair_transfer','双向监督转为八分类收益'),
                      ('pair_beats_controls','同监督下超越特征对照')]:
        lines.append('- '+title+'　'+decide(s['decision'][key]))
    lines += ['', '全部分层、Benign／Spoofing 对照、结构影响、类别混淆和读出宽度见 summary.json。'
              '折外结果共享拟合样本，区间仅作描述。无外部泛化、因果或首创结论。不启动训练。']
    return '\n'.join(lines)+'\n'
