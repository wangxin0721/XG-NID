"""Recount C predictions and training-only coverage from the published decisions."""
import numpy as np
import torch

from dpti_replay import check, LABELS
from flow_edge_diagnostics import binding, confusion, f1
from flow_mean_stats import pair
from xgnid import flow_permutation as k

DRAWS = 1000
MODES = tuple(k.j.WIDTH)
PAIRS = [('K1',a) for a in k.DECISIONS if a!='K1'] + [('K8','K2'), ('K2','K0')]
RECON = LABELS.index('Recon')
WEB = LABELS.index('WebBased')


def coverage(labels, windows, packets, complete, matched, peaks, reference=False):
    """All short, incomplete and unpaired flows remain in the denominator."""
    y,n,p,c,m,h = map(np.asarray, (labels,windows,packets,complete,matched,peaks))
    check(len(y)==len(n)==len(p)==len(c)==len(m)==len(h) and h.shape==(len(n),3)
          and (p>=1).all() and (p<=20).all() and (n>=0).all() and (n<p).all()
          and np.array_equal(c,n==p-1), 'Retained packets or continuity')
    eligible = c & (n>=2)
    check(not (m & ~eligible).any() and not (reference and m.any()), 'Unexpected matched rows')
    active = h > k.edge.ACTIVE

    def describe(mask):
        count = int(mask.sum())
        def num(condition):
            return int((condition & mask).sum())
        result = dict(total=count, incomplete=num(~c), zero=num(c & (n==0)), one=num(c & (n==1)),
                      two=num(c & (n==2)), at_least_three=num(c & (n>=3)), eligible=num(eligible),
                      timing=num(c & (n>=3)), eligible_rate=num(eligible)/count if count else None,
                      any_active=num(eligible & active.any(1)),
                      active_channels=dict(zip(k.b.CHANNELS,active[mask].sum(0).tolist())),
                      windows_0_to_19=np.bincount(n[mask],minlength=20).tolist(),
                      packets_1_to_20=np.bincount(p[mask],minlength=21)[1:].tolist())
        check(result['incomplete']+result['zero']+result['one']+result['eligible']==count,
              'Exclusion accounting')
        if reference:
            result.update(matched=None, unpaired=None, matched_rate=None)
        else:
            result.update(matched=num(m), unpaired=num(eligible & ~m),
                          matched_rate=num(m)/count if count else None)
        return result
    return {'all':describe(y>=0), **{label:describe(y==i) for i,label in enumerate(LABELS)}}


def coverage_splits(inputs, n, packets, complete, peaks):
    _,_,y,folds,mapping,_,_,_,valid = inputs
    check(torch.isfinite(peaks).all() and (peaks>=0).all() and not peaks[~valid].any(), 'Activity mask')
    y = torch.as_tensor(y)
    output = {}
    for tag,take in [('train',folds>=0),('A',folds<3),('B',folds==3),('C',folds==4)]:
        output[tag] = coverage(y[take],n[take],packets[take],complete[take],mapping[take]>=0,
                               peaks[take],reference=tag=='A')
    # A has no pairing task. Do not describe A as pairing failures.
    for tag,counts in output['train'].items():
        counts.update(matched=None, unpaired=None, matched_rate=None)
        for metric in ('total','incomplete','zero','one','two','eligible','any_active','timing'):
            check(counts[metric]==sum(output[z][tag][metric] for z in 'ABC'), 'Coverage split drift')
    return output


def validate(rows):
    ids = [r['sample_id'] for r in rows]
    groups = [r['group_id'] for r in rows]
    check(len(ids)==len(set(ids))>0 and all(ids) and all(groups), 'Invalid C IDs')
    folds = torch.tensor([k.b.fold(g) for g in groups])
    check((folds==4).all(), 'Non-C group')
    n = torch.tensor([r['windows'] for r in rows])
    p = torch.tensor([r['packets'] for r in rows])
    c = torch.tensor([r['complete'] for r in rows],dtype=torch.bool)
    donor = k.b.donors(ids,groups,torch.where(c,n,0),folds)
    h = []
    for r,d in zip(rows,donor.tolist()):
        check(r['label'] in range(8) and r['donor']==(ids[d] if d>=0 else None)
              and len(r['peak'])==3, 'C identity, length or donor drift')
        for value,limit in zip(r['peak'],(2,2,3)):
            check((value is not None)==(r['complete'] and r['windows']>=limit)
                  and (value is None or (np.isfinite(value) and value>=0)), 'Invalid masked peak')
        h.append([v if v is not None else 0. for v in r['peak']])
        if d < 0:
            check(r['pred'] is None and r['gap'] is None, 'Unpaired decision')
            continue
        check(set(r['pred'])==set(MODES) and set(r['gap'])==set(k.SWAPS), 'Output schema')
        for z in r['pred'].values():
            check(set(z)==set(k.DECISIONS) and all(type(v) is int and 0<=v<8 for v in z.values()),
                  'Missing prediction or out of range class')
        for arm,diff in r['gap'].items():
            check(np.isfinite(diff) and diff>=0, 'Invalid readout difference')
            if diff==0:
                check(all(z['K1']==z['fixed.'+arm] for z in r['pred'].values()), 'Identical input drift')
    return coverage([r['label'] for r in rows],n,p,c,donor>=0,h)


def describe(y,p):
    cms = confusion(y,p)
    scores = f1(cms)
    macro = scores.mean(1)
    metrics, paired = {}, {}
    for i,arm in enumerate(k.DECISIONS):
        cm = cms[i]
        hits = np.diag(cm)
        metrics[arm] = dict(macro=float(macro[i]), correct=int(hits.sum()),
            precision=(hits/np.maximum(1,cm.sum(0))).tolist(),
            recall=(hits/np.maximum(1,cm.sum(1))).tolist(), f1=scores[i].tolist(),
            confusion=cm.tolist(), web_recon=[int(cm[WEB,RECON]),int(cm[RECON,WEB])],
            benign_spoofing=[int(cm[0,2]),int(cm[2,0])])
    for a,b in PAIRS:
        i,j = k.DECISIONS.index(a), k.DECISIONS.index(b)
        paired[a+'-'+b] = dict(**pair(y,p[i],p[j]),delta_pp=100*float(macro[i]-macro[j]),
                               by_class={name:pair(y[y==t],p[i,y==t],p[j,y==t])
                                         for t,name in enumerate(LABELS)})
    support = cms[0].sum(1).tolist()
    return dict(n=len(y),support=support,all_classes_present=all(support),metrics=metrics,paired=paired)


def intervals(sample,y,pred):
    groups, ix = np.unique([r['group_id'] for r in sample],return_inverse=True)
    rng = np.random.default_rng(42)
    bins = (pred+8*y).reshape(-1,len(y))
    draws = np.empty((DRAWS,len(MODES),len(k.DECISIONS)))
    for i in range(DRAWS):
        pick = rng.integers(len(groups),size=len(groups))
        weights = np.bincount(pick,minlength=len(groups))[ix.reshape(-1)].astype(float)
        cm = np.stack([np.bincount(x,weights=weights,minlength=64) for x in bins]).reshape(-1,8,8)
        draws[i] = f1(cm).mean(1).reshape(len(MODES),-1)
    by_mode = {}
    for t,mode in enumerate(MODES):
        by_mode[mode] = {a+'-'+b:np.quantile(
            100*(draws[:,t,k.DECISIONS.index(a)]-draws[:,t,k.DECISIONS.index(b)]),[.025,.975]).tolist()
                         for a,b in PAIRS}
    return dict(groups=len(groups),draws=DRAWS,seed=42,paired_pp=by_mode)


def summarize(rows):
    counts = validate(rows)
    sample = [v for v in rows if v['pred'] is not None]
    check(sample,'No matched training rows')
    y = np.array([v['label'] for v in sample])
    n = np.array([v['windows'] for v in sample])
    pred = np.array([[[v['pred'][m][a] for v in sample] for a in k.DECISIONS] for m in MODES])
    masks = {'all':n>=2, '2-3':n<=3, '4-7':(n>=4)&(n<=7), '8-18':(n>=8)&(n<=18), '19':n==19}
    tables,decision = {},{}
    for t,mode in enumerate(MODES):
        tables[mode] = {name:describe(y[mask],pred[t][:,mask]) if mask.any() else dict(n=0)
                        for name,mask in masks.items()}
        compared = tables[mode]['all']['paired']
        def positive(arm):
            return compared['K1-'+arm]['delta_pp']>0
        failed = [arm for arm in k.CONTROLS if not positive(arm)]
        decision[mode] = dict(not_ahead_of=failed, above_all_controls=not failed,
            above_flat=positive('K7'), signed_advantage=compared['K8-K2']['delta_pp']>0,
            magnitude_advantage=all(positive(a) for a in ('K8','K9','K10')))
    decision['consistent_over_controls'] = all(decision[m]['above_all_controls'] for m in MODES)
    response = {}
    for swap in k.SWAPS:
        gaps = np.array([r['gap'][swap] for r in sample])
        response[swap] = dict(moved=int((gaps>k.edge.ACTIVE).sum()),identical=int((gaps==0).sum()),
              fixed_changed={m:int((p[1]!=p[k.DECISIONS.index('fixed.'+swap)]).sum())
                             for m,p in zip(MODES,pred)})
    return dict(held_rows=len(rows),matched=len(sample),split_ids=binding(rows),coverage=counts,
                tables=tables,intervals=intervals(sample,y,pred),decision=decision,response=response,
                repeated_training_holdout=True,model_updates=0,validation_reads=0,test_reads=0,
                automatic_training=False)

NAMES = dict(zip(k.ARMS, ('原始 J0','排列 J1','原始去重','流内均值','A 区位置均值','平方',
             '错配参照','平坦排列参照','J1 仅符号','J1 符号＋普通幅度','J1 符号＋错配幅度')))


def report(summary):
    h = summary['held']
    decision = h['decision']
    if decision['consistent_over_controls']:
        result = '两种口径下 K1 对六项对照的点估计均为正，支持继续检查组成参照。'
    elif decision['no_mu']['above_all_controls']:
        result = '主表六项点估计均为正，复核表没有同时保持，仍需保留意见。'
    else:
        result = '主表中 K1 未超过 ' + '、'.join(decision['no_mu']['not_ahead_of']) + '，相应替代解释仍未排除。'
    lines = ['# 第五阶段 · J1 排列参照的独立性与 Recon 覆盖','',result,
        '只用训练集。A 估计参照，B 拟合闭式岭探针，C 统计。两表公共区都含 Flow 和全局报文统计。'
        '复核表还直接提供本流 μ。C 曾用于多轮探索，表中分数不代表 Ordered 分类性能。',
        '', '## 覆盖核对','',
        '|Recon|总数|不完整|零窗|一窗|两窗|至少三窗|可用|可用率|有逐边偏差|缺配|配对|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,d in summary['coverage'].items():
        v = d['Recon']
        cells = [v[x] for x in ('total','incomplete','zero','one','two','at_least_three','eligible')]
        cells.extend([f"{100*(v['eligible_rate'] or 0):.2f}%",v['any_active'],v['unpaired'],v['matched']])
        lines.append('|'+key+'|'+'|'.join('—' if x is None else str(x) for x in cells)+'|')
    rec = h['coverage']['Recon']
    lines += ['',f"训练内 C 的 Recon 有 {rec['zero']+rec['one']} 条完整短流无法形成非平凡排列参照。"
              f"有 {rec['matched']} 条可比较，未覆盖 {rec['total']-rec['matched']} 条。"
              '零窗无边，一窗固定首包后只剩一种次序。A 不配对，训练总计不合并配对率。'
              '仅核对图中保留的报文，无法由此确定原始抓包长度。', '',
              '|C 类别|总数|零窗|一窗|可比|可比率|节奏可用|',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name,v in h['coverage'].items():
        lines.append(f"|{name}|{v['total']}|{v['zero']}|{v['one']}|{v['matched']}|"
                     f"{100*(v['matched_rate'] or 0):.2f}%|{v['timing']}|")
    for mode,title in zip(MODES,('主表','复核表')):
        table = h['tables'][mode]['all']
        comp = table['paired']
        ci = h['intervals']['paired_pp'][mode]
        diag = summary['structure']['diagnostics'][mode]
        lines += ['',f'## {title} {mode}', '',
                  f"历史 J0 和 J1 各复现 {table['n']} 条。K0 压缩重复列并补偿岭惩罚后，"
                  f"最大分数误差 {diag['compact_score_error']:.3g}。B 公共区秩 {diag['shared_rank']}。",
                  '', '|组|含义|局部秩/增秩|Macro-F1 %|Recon 召回 %|Web→Recon|Recon→Web|',
                  '|---|---|---:|---:|---:|---:|---:|']
        for arm,v in table['metrics'].items():
            r = diag['local'].get(arm)
            rank = f"{r['rank']}/{r['incremental']}" if r else '—'
            lines.append(f"|{arm}|{NAMES.get(arm,'固定 K1 读出')}|{rank}|{100*v['macro']:.6f}|"
                         f"{100*v['recall'][RECON]:.3f}|{v['web_recon'][0]}|{v['web_recon'][1]}|")
        lines += ['', '|比较|百分点|配对区间|修复|退步|错到错|净增|Recon 净增|',
                  '|---|---:|---|---:|---:|---:|---:|---:|']
        for name,v in comp.items():
            lo,hi = ci[name]
            lines.append(f"|{name}|{v['delta_pp']:+.6f}|[{lo:+.6f}, {hi:+.6f}]|{v['repairs']}|"
                         f"{v['regressions']}|{v['wrong_switch']}|{v['net']:+d}|{v['by_class']['Recon']['net']:+d}|")
        uncertain = [a for a,(lo,hi) in ci.items() if lo<=0<=hi]
        lines += ['', '区间含零的比较有 '+('、'.join(uncertain) or '无')+'。',
                  '固定回放沿用 K1 的标准化和系数，仅检查读出依赖。K8−K2 检查符号路径，'
                  'K1−K8、K1−K9、K1−K10 检查幅度，K1−K7 检查逐位置参照。',
                  '', '|窗数|流数|八类齐全|'+'|'.join('K1−'+x for x in k.CONTROLS)+'|',
                  '|---|---:|---|'+'---:|'*len(k.CONTROLS)]
        for n,d in h['tables'][mode].items():
            if d['n']:
                diff = '|'.join(f"{d['paired']['K1-'+x]['delta_pp']:+.5f}" for x in k.CONTROLS)
                lines.append(f"|{n}|{d['n']}|{d['all_classes_present']}|{diff}|")
    lines += ['', '## 解释边界','',
              'K0 的 15 对列重复，3 个均值也能由公共区恢复。K5 的二值换向平方后不变。'
              '增秩为拼接后的秩减公共区秩，等宽不保证有效信息量相同。错配可能造成分布偏移。',
              '区间按 C 接收组配对重采样 1,000 次，固定训练拟合及供体。缺类切片按八类平均，缺类计零。'
              '逐类 P/R/F1、混淆、全部窗口直方图和替换响应见 summary.json。',
              '该预检只检验有限替代解释，不能证明真实顺序的因果作用、双分支互补或泛化。'
              '未运行 Ordered，正式训练更新、验证读取、测试读取均为 0。']
    return '\n'.join(lines)+'\n'
