"""T0–T6 paired descriptive statistics from C outcomes only. No access to graphs or weights."""
from collections import Counter, defaultdict
import hashlib
import itertools

import numpy as np

from dpti_replay import LABELS, check
from flow_first_edge_stats import metrics
from flow_mean_stats import pair
from xgnid.short_payload import ARMS

DRAWS = 128
BOOT = 1000
PRIMARY = (0, 2)
GROUPS = {'Benign-Spoofing': PRIMARY, 'WebBased-Recon': (1, 3)}
FILTERS = ('all', 'sequence', 'packets', 'histogram', 'strict', 'template', 'file0', 'file1')
EXPECTED = (5126, 63, 32, 20, 11, 10877, -2, 17, 398)


def include(v, name):
    if not any(v['present']):
        return False
    if name == 'all':
        return True
    if name.startswith('file'):
        return v['file'] == int(name[-1])
    if name in FILTERS[1:4]:
        return not v['seen'][FILTERS.index(name)-1]
    check(name in ('strict', 'template'), 'Unknown filter')
    return not (any(v['seen']) or v['shared_prefix'] or v['shared_hist']
                or (name == 'template' and v['template_seen']))


def group(rows, field):
    result = defaultdict(list)
    for v in rows:
        k = v['keys']
        code = (k['layout'], k['content']) if field == 'same_P' else k[field]
        result[code].append(v)
    return result


def changes(y, a, b, target):
    x, z = target
    return dict(**pair(y, a, b),
                by_class={LABELS[k]: pair(y[y == k], a[y == k], b[y == k]) for k in target},
                directions_before_after=[[int(((y == t) & (pred == u)).sum()) for pred in (b, a)]
                                         for t, u in ((x,z),(z,x))])


def auc(score, y, target):
    """Vectorized over permutations, with a bound on temporary memory."""
    a, b = target
    left, right = score[:, y == a], score[:, y == b]
    total = np.zeros(len(score))
    for start in range(0, left.shape[1], 16):
        gap = left[:, start:start+16, None]-right[:, None, :]
        total += (gap > 1e-12).sum((1, 2)) + .5*(np.abs(gap) <= 1e-12).sum((1, 2))
    return total/(left.shape[1]*right.shape[1])


def original(rows):
    """Unmodified S: include empty matched rows in the 31 check. Both labels only for reporting."""
    result = {}
    for name, single in [('single', True), ('multi', False)]:
        vs = [v for v in rows if v['windows'] and (v['windows'] == 1) == single and v['exchange']]
        y = np.array([x['label'] for x in vs])
        pred = np.array([x['out']['clean']['pred'] for x in vs], dtype=int)
        z = changes(y, pred[:, 2], pred[:, 3], PRIMARY)
        blocks = group([v for v in vs if any(v['present'])], 'joint')
        pairs = {}
        for a, b in itertools.combinations(range(8), 2):
            target = (a,b)
            mixed = [[v for v in block if v['label'] in target] for block in blocks.values()
                     if {a,b} <= {v['label'] for v in block}]
            sub = [v for block in mixed for v in block]
            entry = dict(units=len(mixed), n=len(sub),
                         pairs=sum(sum(v['label']==a for v in o)*sum(v['label']==b for v in o) for o in mixed),
                         outcome=None)
            if sub:
                labels = np.array([v['label'] for v in sub])
                values = np.array([v['out']['clean']['pred'] for v in sub])
                entry['outcome'] = changes(labels, values[:,2], values[:,3], target)
            pairs[LABELS[a]+'-'+LABELS[b]] = entry
        result[name] = dict(matched=z, all_pairs=pairs)
    a, b = (result[k]['matched'] for k in ('single','multi'))
    core = result['single']['all_pairs']['Benign-Spoofing']
    observed = (a['n'], a['repairs'], a['regressions'], a['by_class']['Benign']['net'],
                a['by_class']['Spoofing']['net'], b['n'], b['net'], core['units'], core['n'])
    check(observed == EXPECTED, f'T0 counts {observed} differ from locked {EXPECTED}')
    return result


def rotate(rows, tag, key):
    """Random block rotations, with no label argument in the assignment logic."""
    groups = defaultdict(list)
    for j, v in enumerate(rows):
        groups[v['group_id']].append(j)
    step = max(map(len, groups.values()))
    if 2*step > len(rows):
        return None
    seed = int(hashlib.sha256(f'42|{tag}|{key}'.encode()).hexdigest()[:16], 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    blocks = [sorted(groups[g], key=lambda j: rows[j]['sample_id']) for g in sorted(groups)]
    n = len(rows)
    if step == 1:
        indices = np.array(blocks).ravel()
        order = indices[np.argsort(rng.random((DRAWS,n)), axis=1, kind='stable')]
    else:
        order = np.array([[i for k in rng.permutation(len(blocks)) for i in rng.permutation(blocks[k])]
                          for _ in range(DRAWS)])
    change = rng.integers(step, n-step+1, size=(DRAWS,1))
    ix = np.arange(DRAWS)[:,None]
    assigned = np.empty_like(order)
    assigned[ix,order] = order[ix,(np.arange(n)+change)%n]
    ids = np.unique([v['group_id'] for v in rows], return_inverse=True)[1].reshape(-1)
    check((np.sort(assigned,axis=1)==np.arange(n)).all() and (ids[assigned]!=ids).all(), 'Illegal rotation')
    return assigned


def bands(a):
    return np.quantile(a, [.025, .5, .975]).tolist()


def paired_interval(delta, ids):
    indices = np.unique(ids, return_inverse=True)[1].reshape(-1)
    groups = np.bincount(indices, weights=delta)
    g = len(groups)
    if g < 2:
        return None
    rng = np.random.Generator(np.random.PCG64(42))
    return bands(groups[rng.integers(g,size=(BOOT,g))].sum(1))


def classify(group_rows, donor, i, arm):
    """One receiving flow. Only the specified part changes, never refit."""
    v = group_rows[i]
    if arm == 'S2':
        return np.array([group_rows[j]['scores'][arm] for j in donor]), np.array([
            group_rows[j]['keys']['content'] != v['keys']['content'] for j in donor])
    options = v['alternatives']
    scores, flags = [], []
    for j in donor:
        unit = group_rows[j]['x']
        if unit == v['x']:
            scores.append(v['scores'][arm])
            flags.append(False)
        else:
            entry = options[str(unit)]
            scores.append(entry[arm])
            flags.append(entry['changes'][0 if arm == 'extra' else 2])
    return np.array(scores), np.array(flags)


def conditioned(blocks, target, arm, comparisons):
    """Restrict the estimand to mixed strata, never remove unchanged interventions."""
    a, b = target
    truth, transferred, observed, effects, keys, resamples = [], [], [], [], [], []
    effective = varying_x = varying_u = varying_p = 0
    effective_rows = effective_pairs = 0
    profile = []
    for block, assigned in blocks:
        which = [i for i, v in enumerate(block) if v['label'] in target]
        if len({block[i]['label'] for i in which}) != 2:
            continue
        subset = [block[i] for i in which]
        y = np.array([x['label'] for x in subset])
        truth.append(y)
        keys.extend(v['group_id'] for v in subset)
        scores = {k: np.array([v['scores'][k] for v in subset]) for k in (arm, *comparisons)}
        changes_by_flow = [classify(block, assigned[:,i], i, arm) for i in which]
        alt = np.stack([x[0] for x in changes_by_flow], axis=1)
        moved = np.stack([x[1] for x in changes_by_flow], axis=1)
        q = len({v['keys']['content'] for v in subset}) > 1
        levels = {v['x'] for v in subset}
        x = len(levels) > 1
        # Check true within-target variation, independently of unrelated donor classes.
        u = arm != 'S2' and x and any(v['alternatives'][str(w)]['changes'][1]
            for v in subset for w in levels if w != v['x'])
        varying_p += int(q)
        varying_x += int(x)
        varying_u += int(u)
        relevant = q if arm == 'S2' else x if arm == 'extra' else x and q and u
        size = int((y == a).sum()*(y == b).sum())
        active = bool(relevant and moved.any())
        effective += int(active)
        effective_rows += len(y)*int(active)
        effective_pairs += size*int(active)
        profile.append(dict(n=len(y), pairs=size, donor_pool=len(block), effective=active,
                            different_X=x, different_P=q, different_u=u if arm!='S2' else None,
                            mean_changed=float(moved.sum(1).mean())))
        scores['swap'] = alt
        ranks = {k: auc((s[...,a]-s[...,b]).reshape(-1,len(y)),y,target) for k,s in scores.items()}
        observed.append({k: s.argmax(-1) for k,s in scores.items() if k!='swap'})
        transferred.append(alt.argmax(-1))
        effects.append((size, ranks, moved.sum(1)))
        resamples.append(assigned[:,which])
    base = dict(units=len(truth), n=len(keys), pairs=sum(t[0] for t in effects),
                varying_x=varying_x, varying_u=varying_u if arm!='S2' else None,
                varying_P=varying_p, effective=effective, rows_in_effective_units=effective_rows,
                pairs_in_effective_units=effective_pairs, profile=profile)
    if not truth:
        return dict(**base, stable=None, comparisons={}, swap=None)
    y = np.concatenate(truth)
    sizes = [x[0] for x in effects]
    labels = {k:np.concatenate([x[k] for x in observed]) for k in observed[0]}
    unit_auc = {k:np.stack([x[1][k] for x in effects]) for k in effects[0][1]}
    own = labels[arm]
    histogram = {k:dict(balanced=float(v.mean()), weighted=float(np.average(v.mean(1),weights=sizes)))
                 for k,v in unit_auc.items()}
    comps = {}
    for name in comparisons:
        comps[name] = dict(**changes(y, own, labels[name], target),
            delta_auc=float((unit_auc[arm]-unit_auc[name]).mean()))
    received = np.concatenate(transferred, axis=1)
    flips = (own==y).astype(int)-(received==y).astype(int)
    delta = flips.mean(0)
    nets = flips.sum(1)
    auc_d = (unit_auc[arm]-unit_auc['swap']).mean(0)
    changed = np.stack([t[2] for t in effects]).sum(0)
    totals = np.add.reduceat(delta,np.cumsum([0]+[len(x) for x in truth[:-1]]))
    for item,amount in zip(profile,totals):
        item['mean_net'] = float(amount)
        item['leave_one_out'] = float(delta.sum()-amount) if len(profile)>1 else None
    low = float(delta.sum()-totals.max()) if len(totals)>1 else None
    interval = paired_interval(delta,keys)
    distinct = len(np.unique(np.concatenate(resamples,axis=1),axis=0))
    swap = dict(net=float(nets.mean()), delta_auc=float(auc_d.mean()), positive=int((nets>0).sum()),
                repairs=float((flips==1).sum(1).mean()), regressions=float((flips==-1).sum(1).mean()),
                distinct=distinct, min_leave_one_out=low, receiver_bootstrap=interval,
                mean_changed=float(changed.mean()), net_quantiles=bands(nets), auc_quantiles=bands(auc_d),
                draws_net=nets.tolist(), draws_auc=auc_d.tolist(), draws_changed=changed.tolist(),
                by_class={LABELS[k]:dict(n=int((y==k).sum()), net=float(delta[y==k].sum()),
                   toward_other_before_after=[float((received[:,y==k]==other).sum(1).mean()),
                                              int((own[y==k]==other).sum())])
                          for k,other in ((a,b),(b,a))})
    supported = effective >= 2 and distinct >= 2 and interval is not None
    controls = all(c['net']>0 and c['delta_auc']>0 for c in comps.values())
    positive = bool(controls and swap['net']>0 and swap['delta_auc']>0)
    robust = positive and swap['positive']>DRAWS/2 and low is not None and low>0 and interval is not None and interval[0]>0
    return dict(**base, support=[int((y==k).sum()) for k in target], auc=histogram,
                comparisons=comps, swap=swap, positive=positive if supported else None,
                stable=bool(robust) if supported else None)


def panel(rows, tag, field, screen):
    pool = [v for v in rows if include(v, screen)]
    eligible = [v for v in pool if field=='joint' or v['ref']>=2]
    blocks = []
    for k, block in group(eligible,field).items():
        d = rotate(block,tag,k)
        if d is not None:
            blocks.append((block,d))
    matched = sum(len(v) for v,_ in blocks)
    counts = dict(pool=len(pool), eligible=len(eligible), matched=matched,
                  unmatched=len(eligible)-matched, missing_reference=len(pool)-len(eligible),
                  units=len(blocks))
    arms = {'S2':['S1']} if field=='joint' else {'extra':['layout_payload']}
    if field=='layout':
        arms['interaction'] = ['additive', 'layout_payload', 'extra']
    tests = {name:{arm:conditioned(blocks,pair_id,arm,controls) for arm,controls in arms.items()}
             for name,pair_id in GROUPS.items()}
    return dict(counts=counts, tests=tests)


def decide(panels):
    def get(field,arm,screen='all',metric='stable'):
        t = panels['single'][field][screen]['tests']['Benign-Spoofing'][arm]
        return t.get(metric)
    def combine(xs):
        return None if None in xs else all(xs)
    clean = ['all','strict','template']
    payload = [get('joint','S2',f) for f in clean]
    extra = [get('layout','extra'), get('same_P','extra',metric='positive')]
    interaction = [get('layout','interaction')]+[
        get('layout','interaction',f,'positive') for f in clean[1:]]
    return dict(payload=combine(payload), context=combine(extra), interaction=combine(interaction),
                checks=dict(payload=payload,context=extra,interaction=interaction),
                automatic_promotion=False, formal_training=False)


def summarize(rows):
    history = original(rows)
    panels = {}
    accuracy = {}
    for name,single in [('single', True),('multi',False)]:
        sub = [v for v in rows if v['windows'] and (v['windows']==1)==single]
        y = np.array([v['label'] for v in sub])
        accuracy[name] = {}
        for arm in ('S1','S2',*ARMS):
            scores = np.array([v['scores'][arm] for v in sub])
            check(scores.shape == (len(sub),8) and np.isfinite(scores).all(), 'Bad C scores')
            cm = np.bincount(8*y+scores.argmax(1), minlength=64).reshape(8,8)
            accuracy[name][arm] = metrics(cm)
        panels[name] = {}
        for field in ('joint','layout','same_P'):
            filters = FILTERS if field=='joint' else ('all','strict','template') if field=='layout' else ('all',)
            panels[name][field] = {f: panel(sub,name+'|'+field+'|'+f,field,f) for f in filters}
    return dict(history=history, panels=panels, accuracy=accuracy, decision=decide(panels))


def report(summary):
    d = summary['results']
    def fmt(x):
        return '—' if x is None else f'{x:.5f}'
    def state(x):
        return {True:'有探索线索', False:'未满足', None:'支持不足'}[x]
    a,b,c = (state(d['decision'][k]) for k in ('payload','context','interaction'))
    lines = ['# T0–T6　短流载荷与额外上下文（训练集内部预检）','',
             f'单窗 Benign / Spoofing 的载荷互补判定为{a}，额外 Flow 判定为{b}，交互判定为{c}。',
             'A 仅估计无标签预期，B 求闭式岭读出，C 为重复使用的探索子集。无正式训练、验证或测试读取。','',
             '## T0–T2　原交换与目标流', '',
             '|窗口|原可配流|修复|退步|净正确|目标共同层|目标流|目标净正确|',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for part,z in d['history'].items():
        v = z['matched']
        m = z['all_pairs']['Benign-Spoofing']
        change = m['outcome']['net'] if m['outcome'] else '—'
        lines.append(f"|{part}|{v['n']}|{v['repairs']}|{v['regressions']}|{v['net']}|{m['units']}|{m['n']}|{change}|")
    lines += ['', '## T3–T6　无标签交换后的主比较', '',
        '主对象为 Benign / Spoofing。joint 交换实际载荷，layout 固定布局交换上下文，same_P 同时固定载荷直方图。'
        '控制列依次比较 S1、仅布局和载荷、独立平方项。净数为当前组相对同权错置的平均八分类净正确。'
        '区间按接收组重采，读出与供体固定。无匹配记缺失。','',
        '|窗口|匹配|筛选|组|共同层/有效层|目标流|对数|对控制净数|对控制 AUC 差|平均净数|净数区间|正向次数|平均 AUC 差|去一层最小净数|稳定性|',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|']
    for part,items in d['panels'].items():
        for key,sub in items.items():
            for filt,panel_data in sub.items():
                for arm,z in panel_data['tests']['Benign-Spoofing'].items():
                    w = z['swap'] or {}
                    j = next(iter(z['comparisons'].values()),{})
                    ci = w.get('receiver_bootstrap')
                    band = fmt(ci[0])+' 至 '+fmt(ci[2]) if ci else '—'
                    lines.append(f"|{part}|{key}|{filt}|{arm}|{z['units']}/{z['effective']}|{z['n']}|{z['pairs']}|"
                                 f"{j.get('net','—')}|{fmt(j.get('delta_auc'))}|{fmt(w.get('net'))}|{band}|"
                                 f"{w.get('positive','—')}|{fmt(w.get('delta_auc'))}|{fmt(w.get('min_leave_one_out'))}|"
                                 f"{state(z['stable'])}|")
    lines += ['', '## 单窗分析中实际可比较的范围', '',
              '下表固定 Benign 与 Spoofing。先在全类别建立供体池，后取两类共现层。'
              '有效层内样本数只描述支持，主表保留所有共同层。','',
              '|分层|组|筛选|候选池|缺参考|无法配对|有 X 差异的层|有效层内流|平均有效交换流|不同置换数|',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for field, panels in d['panels']['single'].items():
        for name, item in panels.items():
            cnt = item['counts']
            for arm,v in item['tests']['Benign-Spoofing'].items():
                swap = v['swap'] or {}
                lines.append(f"|{field}|{arm}|{name}|{cnt['pool']}|{cnt['missing_reference']}|{cnt['unmatched']}|"
                             f"{v['varying_x']}|{v['rows_in_effective_units']}|{fmt(swap.get('mean_changed'))}|"
                             f"{swap.get('distinct','—')}|")
    lines += ['', '## 判读边界', '',
              'extra 的严格控制还要求同布局同方向直方图的接收流有可用差异。其余去重子集表现须另看。'
              '独立非线性对照不能省略，交换导致的预测变化本身不代表分类收益。',
              'T1 的全部 28 对、WebBased / Recon 对照、逐次净数、有效变化、两向混淆及覆盖见 summary.json。',
              '单窗为一条有效边。模板仅指短前缀高四位，旧文件族不能替代独立采集。缺乏不同的流上下文时无法鉴别交互。',
              '同 P 控制只固定方向直方图。交换不是因果干预，128 次交换不是 128 份独立数据。不得推断 Ordered 提分或泛化。']
    return '\n'.join(lines)+'\n'
