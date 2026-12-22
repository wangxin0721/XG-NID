"""Recount V from redacted C scores. No feature vectors or B labels required."""
from itertools import combinations

import numpy as np
import torch

from xgnid.within_structure import HEADS, DIRECT, EPS, groups, require, structure, shard, u

BOOT = 1000


def avg(a):
    return float(np.mean(a)) if len(a) else None


def auc(pos, neg):
    """Half credit for ties, without expanding every positive/negative pair."""
    a = np.sort(neg)
    lo = np.searchsorted(a, pos-EPS, side='left')
    hi = np.searchsorted(a, pos+EPS, side='right')
    return float((lo+hi).sum()/(2*len(pos)*len(a)))


def contrast(deltas):
    a = np.asarray(deltas, dtype=float)
    if len(a) < 2:
        return dict(groups=len(a), mean=avg(a), ci=None, min_delete=None, max_abs_share=None)
    rng = np.random.default_rng(42)
    rep = a[rng.integers(len(a), size=(BOOT, len(a)))].mean(1)
    return dict(groups=len(a), mean=avg(a), ci=np.quantile(rep, [.025,.975]).tolist(),
                min_delete=float((a.sum()-a.max())/(len(a)-1)),
                max_abs_share=float(abs(a).max()/abs(a).sum()) if np.any(a) else None,
                positive=int((a>EPS).sum()), negative=int((a< -EPS).sum()))


def classification(y, predictions, mask):
    if not mask.any():
        return None
    actual = y[mask]
    scores = {k:v[mask] for k,v in predictions.items()}
    pred = {k:z.argmax(1) for k,z in scores.items()}
    out = {}
    for k,p in pred.items():
        matrix = np.bincount(8*actual+p, minlength=64).reshape(8,8)
        f = 2*np.diag(matrix)/np.maximum(matrix.sum(0)+matrix.sum(1),1)
        loss = ((scores[k]-np.eye(8)[actual])**2).sum(1)
        out[k] = dict(n=len(actual), correct=int(matrix.trace()), confusion=matrix.tolist(),
                      macro=avg(f), f1=f.tolist(), loss=avg(loss))
    for k in ('D','LxP'):
        a, b = pred['E']==actual, pred[k]==actual
        out['E-'+k] = dict(repairs=int((a&~b).sum()), regressions=int((b&~a).sum()),
                           wrong_switch=int((~b&~a&(pred['E']!=pred[k])).sum()),
                           net=int(a.sum()-b.sum()), pp=100*(out['E']['macro']-out[k]['macro']),
                           loss_gain=out[k]['loss']-out['E']['loss'])
    return out


def reciprocal(ix, y, gid, content, scores):
    """Half of the total swapped minus true loss for each unordered pair."""
    labels = y[ix]
    count = 0
    sums = {arm:np.zeros(2) for arm in scores}
    for a,b in combinations(np.unique(labels),2):
        ii, jj = ix[labels==a], ix[labels==b]
        for i in range(0,len(ii),64):
            left = ii[i:i+64,None]
            valid = (gid[left]!=gid[jj]) & (content[left]!=content[jj])
            count += int(valid.sum())
            for name,z in scores.items():
                value = ((z[left,a]-z[left,b])-(z[jj,a]-z[jj,b]))[valid]
                sums[name] += [value.sum(), (value>EPS).sum()+0.5*(abs(value)<=EPS).sum()]
    if count:
        return dict(pairs=count, **{k:(v/count).tolist() for k,v in sums.items()})
    return None


def value_parts(rows, y, scores, allow):
    joint = torch.from_numpy(scores['J'])
    layout = torch.from_numpy(scores['DFL'])
    labels = torch.from_numpy(y)
    a = (u.loss(layout,labels)-u.loss(joint,labels)).numpy()
    a[~allow] = np.nan
    keys = {k:[r[k] for r in rows] for k in 'dxyp'}
    m, change = u.matched_loss(joint,labels,[r['group_id'] for r in rows],keys,
                                allow,np.zeros(len(rows),dtype=int))
    return a,m,change


def dual_test(a, m, est, take):
    x, z, p = a[take],m[take],est[take]
    flag = p[:,0]>0
    out = {}
    for name, subset in [('add_only',flag),('both',flag&(p[:,1]>0)),('neither',~flag&(p[:,1]<=0))]:
        out[name] = dict(n=int(subset.sum()), a=avg(x[subset]), m=avg(z[subset]),
                         both_positive=avg(((x>EPS)&(z>EPS))[subset]),
                         negative_a=int((subset&(x< -EPS)).sum()),
                         negative_m=int((subset&(z< -EPS)).sum()))
    return out


def panel(rows, y, gid, content, scores, forecasts, values, selected, valid, details=False):
    a,m,diff = values
    available = selected & valid & np.isfinite(a)
    matched = available & np.isfinite(m)
    take = matched & diff
    direct = {k:scores[k] for k in DIRECT}
    res = dict(selected=int(selected.sum()), observed=int(available.sum()),
               matched=int(matched.sum()), unknown=int((available&~matched).sum()),
               identical=int((matched&~diff).sum()), effective=int(take.sum()),
               full=classification(y,direct,available), supported=classification(y,direct,take))
    if not take.any():
        return dict(res, signal=None, reciprocal=None, units=0)
    pools = groups(rows,take)
    # Scores for both outcomes share a design but never read each other.
    predictions = {k:v[:,1] for k,v in forecasts.items()}
    predictions['E_add'] = forecasts['E'][:,0]
    res.update(pos=int((m[take]>EPS).sum()), neg=int((m[take]<-EPS).sum()),
               cross_a_m=[[int((take & i & j).sum()) for j in (m>EPS,abs(m)<=EPS,m< -EPS)]
                          for i in (a>EPS,abs(a)<=EPS,a< -EPS)],
               dual={k:dual_test(a,m,forecasts[k],take) for k in ('D','E','LxP')},
               units=len(pools), largest=max(map(len,pools.values())),
               always_pos=avg(m[take&(abs(m)>EPS)]>0))
    per = []
    for key, members in pools.items():
        ix = np.asarray(members)
        v = m[ix]
        pos, neg = v>EPS, v< -EPS
        entry = dict(s=list(key), n=len(ix), pos=int(pos.sum()), neg=int(neg.sum()),
                     classes=int(len(np.unique(y[ix]))), auc={}, centered={},
                     reciprocal=reciprocal(ix,y,gid,content,direct))
        for name,p in predictions.items():
            z = p[ix]
            e = z-v
            entry['centered'][name] = float(np.var(e))
            if name in ('A','B'):
                require(np.ptp(z)<1e-9, 'Same structure, different structural forecast')
            if pos.any() and neg.any():
                entry['auc'][name] = auc(z[pos],z[neg])
        per.append(entry)
    mixed = [r for r in per if r['auc']]
    rec = [r['reciprocal'] for r in per if r['reciprocal']]
    res['mixed'] = len(mixed)
    res['mixed_rows'] = sum(z['n'] for z in mixed)
    res['mixed_classes'] = sum(z['classes']>1 for z in mixed)
    res['attribution'] = {}
    for name,p in predictions.items():
        sign = take & (abs(m)>EPS)
        res['attribution'][name] = dict(
            auc=avg([r['auc'][name] for r in mixed]),
            mse=avg((m[take]-p[take])**2),
            centered=avg([r['centered'][name] for r in per]),
            signs=avg(np.sign(m[sign])==np.sign(p[sign])),
            mean_positive=avg(m[take&(p>0)]), mean_other=avg(m[take&(p<=0)]))
    res['contrasts'] = {
        k:contrast([z['auc']['E']-z['auc'][k] for z in mixed])
        for k in ('C','D','LxP','E0','E_add')}
    res['centered_gain'] = contrast([z['centered']['D']-z['centered']['E'] for z in per])
    res['reciprocal'] = dict(units=len(rec), pairs=sum(r['pairs'] for r in rec),
        scores={k:dict(margin=avg([r[k][0] for r in rec]),order=avg([r[k][1] for r in rec]))
                for k in DIRECT},
        minus_D=contrast([r['E'][0]-r['D'][0] for r in rec]),
        minus_layout=contrast([r['E'][0]-r['LxP'][0] for r in rec]))
    met = res['attribution']
    res['signal'] = (bool(met['E']['auc'] > max(0.5,*(met[k]['auc'] for k in ('C','D','LxP')))+EPS
                          and res['centered_gain']['mean']>EPS) if len(mixed)>=2 else None)
    if details:
        res['units_detail'] = per
    return res


def load_view(rows, name):
    ready = np.array([r[name] is not None for r in rows])
    def collect(lens, width):
        arr = np.array([lens(r[name]) if r[name] is not None else [0.]*width for r in rows],
                       dtype=np.float64)
        require(arr.shape==(len(rows),width) and np.isfinite(arr).all(), 'Invalid V export')
        return arr
    scores = {k:collect(lambda view:view[k],8) for k in ('J','DFL')}
    scores.update({k:collect(lambda view:view['direct'][k],8) for k in DIRECT})
    predictions = {k:collect(lambda view:view['forecasts'][k],2) for k in HEADS}
    return scores,predictions,ready


def decision(panels):
    main = panels['all']
    if main['signal'] is None:
        return dict(identifiable=None, interaction=None, robust=None, classification=None,
                    reason='Insufficient mixed groups', automatic_training=False)
    cmp = main['contrasts']
    h = cmp['D']
    critical = ('strict','template','isolated','isolated_template','no_9_19','without_prior_unit')
    robust = None
    if all(panels[name]['signal'] is not None for name in critical):
        robust = bool(main['signal'] and all(panels[name]['signal'] for name in critical)
                      and h['min_delete']>EPS and h['ci'][0]>EPS)
    rec = main['reciprocal']
    acc = None
    if rec['units']>=2:
        acc = all(main['supported']['E-'+k]['loss_gain']>EPS
                  and main['supported']['E-'+k]['pp']>0
                  and rec[stat]['mean']>EPS for k,stat in [('D','minus_D'),('LxP','minus_layout')])
    dual = main['dual']['E']
    one,two = dual['add_only'],dual['both']
    both = None
    if 0<two['n']<one['n']:
        both = bool(two['a']>0 and two['m']>0 and two['both_positive']>one['both_positive'])
    return dict(identifiable=main['attribution']['E']['auc']>0.5+EPS, interaction=main['signal'],
                matched_beats_add=cmp['E_add']['mean']>EPS, within_beats_plain=cmp['E0']['mean']>EPS,
                dual_selection_enrichment=both, robust=robust, classification=acc,
                same_layout_support=panels['varying_flow']['mixed']>=2
                if panels['varying_flow']['units'] else False,
                same_layout_interaction=panels['varying_flow']['signal'],
                automatic_training=False)


def summarize(rows):
    require(len(rows)==len({r['sample_id'] for r in rows})>0, 'V duplicate IDs')
    need = {'main','isolated','known','shard','u6','sample_id','group_id','label','windows','scope',
            'd','x','y','p','seen','shared_hist','shared_prefix','template_seen','file','present'}
    require(all(set(r)==need and shard(r)==r['shard'] and 0<=r['label']<8 and
                r['windows'] in range(20) and u.b.fold(r['group_id'])==4 for r in rows), 'C provenance')
    y = np.array([r['label'] for r in rows], dtype=np.int64)
    w = np.array([r['windows'] for r in rows])
    present = np.array([r['present'] for r in rows])
    obs = present.any(1)
    gid = np.unique([r['group_id'] for r in rows], return_inverse=True)[1].reshape(-1)
    content = np.array([r['p'] for r in rows])
    strict = obs & np.array([not(any(r['seen']) or r['shared_hist'] or r['shared_prefix']) for r in rows])
    tpl = strict & np.array([not r['template_seen'] for r in rows])
    scores,f,valid = load_view(rows,'main')
    require(valid.all(), 'Incomplete primary V rows')
    main = value_parts(rows,y,scores,obs)
    a,m,changed = main
    include = np.isfinite(m)
    prev = np.array([r['u6'] for r in rows])
    gain = (prev[:,1]-m)**2-(prev[:,2]-m)**2
    by = groups(rows,include)
    require(bool(by),'No U6 matched rows')
    influential = max(by, key=lambda k:float(gain[by[k]].sum()))
    removed = by[influential]
    keep = np.ones(len(y),bool)
    keep[removed] = False
    # Only count layout matches across distinct Flow contexts with usable donors.
    varying = np.zeros(len(rows),bool)
    layout = {}
    for i in np.flatnonzero(changed):
        layout.setdefault((rows[i]['d'],rows[i]['y']),[]).append(i)
    for ix in layout.values():
        if len({rows[i]['x'] for i in ix})>1:
            varying[ix] = True
    scopes = dict(all=w>=0, strict=strict, template=tpl, no_9_19=~np.isin(w,(9,19)),
                  zero=w==0, single=w==1, multi=w>=2, single_BS=(w==1)&obs&np.isin(y,(0,2)),
                  without_prior_unit=keep, varying_flow=varying,
                  new_structure=np.array([not r['known'] for r in rows]),
                  file0=np.array([r['file']==0 for r in rows]), file1=np.array([r['file']==1 for r in rows]))
    panels = {}
    for tag,mask in scopes.items():
        values = value_parts(rows,y,scores,mask) if tag in ('strict','template') else main
        panels[tag] = panel(rows,y,gid,content,scores,f,values,mask,valid,tag=='all')
    alt,p,valid = load_view(rows,'isolated')
    for tag,mask in [('isolated',obs),('isolated_template',tpl)]:
        vals = value_parts(rows,y,alt,mask & valid)
        panels[tag] = panel(rows,y,gid,content,alt,p,vals,mask,valid)
    baseline = dict(matched=int(include.sum()), effective=int(changed.sum()), units=len(by),
                    positive=int((m>EPS).sum()), negative=int((m< -EPS).sum()),
                    mse=((prev[include]-m[include,None])**2).mean(0).tolist(),
                    influential=list(influential), size=len(removed), gain=float(gain[removed].sum()),
                    classes=np.bincount(y[removed],minlength=8).tolist(),
                    isolated_unavailable=int((~valid).sum()))
    return dict(u6=baseline, panels=panels, decision=decision(panels), novelty_established=False)


def fmt(x):
    return '—' if x is None else f'{x:.6f}'


def report(summary):
    r = summary['results']
    b = r['u6']
    main = r['panels']['all']
    def verdict(z):
        return '有线索' if z is True else '未通过' if z is False else '未辨识'
    lines = ['# V0–V6 同结构流的双参照监督预检','',
             '训练集内部 C 多次用于探索。全部是闭式诊断，正式训练、Ordered 更新、验证及测试读取均为 0。',
             f"U6 复现 {b['matched']} 条匹配、{b['effective']} 条内容可变化、{b['units']} 个结构组。"
             f"原 U6 最高影响组 {b['size']} 条。隔离复算缺少支持 {b['isolated_unavailable']} 条。",'',
             '## V1–V4 同结构判别','',
             'a 为加入载荷后的损失下降，m 为异组同结构替代损失减本流损失。无供体和仅相同内容分别列出。'
             '正负以 1e-12 为容差。计数顺序为正、零、负。',
             f"按 a 分行、m 分列的交叉表为 {main['cross_a_m']}。",'',
             '|预测器|组均 AUC|组内 MSE|总体 MSE|非零符号命中率|',
             '|---|---:|---:|---:|---:|']
    for k,item in main['attribution'].items():
        lines.append('|'+k+'|'+'|'.join(fmt(item[t]) for t in ('auc','centered','mse','signs'))+'|')
    lines += ['', 'A 结构，B 加 Flow 和包长，C 布局与载荷，D 等宽加性，E 额外 Flow 与载荷交互，'
              'LxP 布局交互，E0 去组内项，E_add 用 a 预测给 m 排序。','',
              '|E 预测条件|行数|实际 a|实际 m|两者都正比例|','|---|---:|---:|---:|---:|']
    for k,v in main['dual']['E'].items():
        lines.append(f"|{k}|{v['n']}|{fmt(v['a'])}|{fmt(v['m'])}|{fmt(v['both_positive'])}|")
    h = main['contrasts']['D']
    lines += ['', '## V5 结构敏感性','',
              '|条件|有内容|缺供体|仅同内容|可变化|正负混合组|E AUC|E−D|组内 MSE 改善|交互|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for k,v in r['panels'].items():
        ex = v.get('attribution',{}).get('E',{}).get('auc')
        gain = v.get('contrasts',{}).get('D',{}).get('mean')
        loss = v.get('centered_gain',{}).get('mean')
        lines.append(f"|{k}|{v['observed']}|{v['unknown']}|{v['identical']}|{v['effective']}|"
                     f"{v.get('mixed',0)}|{fmt(ex)}|{fmt(gain)}|{fmt(loss)}|{verdict(v['signal'])}|")
    lines += ['',f"E−D 结构重采描述区间 {h['ci']}，逐组删除最差差值 {fmt(h['min_delete'])}，"
              f"最大绝对贡献占比 {fmt(h['max_abs_share'])}。",'','## 直接八分类与双向交换','',
              '|读出|所有有载荷 Macro-F1|可变子集 Macro-F1|双向差|正序率|',
              '|---|---:|---:|---:|---:|']
    for k in DIRECT:
        d = main['reciprocal']['scores'][k]
        lines.append(f"|{k}|{main['full'][k]['macro']:.6%}|{main['supported'][k]['macro']:.6%}|"
                     f"{fmt(d['margin'])}|{fmt(d['order'])}|")
    pair = main['supported']['E-D']
    varying = r['panels']['varying_flow']
    lines += ['',f"可变子集 E 对 D 修复 {pair['repairs']}，退步 {pair['regressions']}，净正确 {pair['net']:+d}，"
              f"Macro-F1 差 {pair['pp']:+.6f} 个百分点。双向检验有 {main['reciprocal']['units']} 个有效组。",
              f"主排序的 {main['mixed']} 个正负混合组中，{main['mixed_classes']} 个组同时有不同真实类别。"
              "单一真类组也可能呈现价值差异，无法单独证明类别分离。",
              f"同布局且有不同 Flow、各自有不同载荷供体的支持仅 {varying['effective']} 条，"
              f"{varying['units']} 个结构。请结合支持量解读，不能据此推断普遍的 Flow 独立作用。",
              '', '## V6 结论边界','']
    labels = dict(identifiable='E 能否在组内区分正负贡献',interaction='E 超越加性、布局和内容对照',
                  matched_beats_add='用 m 监督比仅用 a 更适合给 m 排序',
                  within_beats_plain='加入组内损失改善排序',dual_selection_enrichment='双正条件提高双收益比例',
                  robust='结构敏感性和去重检查',classification='可变子集直接分类与互换同时改善',
                  same_layout_support='相同布局下至少两个可排序结构组',
                  same_layout_interaction='同布局可变 Flow 子集交互')
    for k,flag in r['decision'].items():
        if k in labels:
            lines.append(f'- {labels[k]}　{verdict(flag)}')
    lines += ['', '各项分开判读。无结构支持时不能排除布局作用。去重仅覆盖所定义的指纹与模板。'
              '监督预测、分类读出和真实模型学习是三个不同问题。未证明泛化或首创，禁止据此自动训练。','']
    return '\n'.join(lines)
